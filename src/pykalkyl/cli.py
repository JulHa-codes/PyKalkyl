"""Headless PyKalkyl commands."""

import argparse
import json
import sys
import traceback
from math import isfinite
from pathlib import Path


def _parser():
    parser = argparse.ArgumentParser(prog="pykalkyl", description="Numerical computing with PyKalkyl")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Execute a Python script")
    run.add_argument("file", type=Path)
    run.add_argument("--cwd", type=Path, help="Set the active directory for the script")
    convert = commands.add_parser("import-m", help="Translate an .m script into editable Python")
    convert.add_argument("file", type=Path)
    convert.add_argument("-o", "--output", type=Path, help="Write to a new file instead of standard output")
    model = commands.add_parser("model", help="Validate, simulate, or generate C11 from an XML block model")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    validate = model_commands.add_parser(
        "validate", help="Validate a model and report its ports, states and signal widths",
    )
    simulate = model_commands.add_parser(
        "simulate", help="Simulate over the configured time (JSON or CSV), or run one step per JSON input row",
    )
    simulate.add_argument("--inputs", type=Path,
                          help="Read input rows from this JSON file (version 1: one step per row; "
                               "version 2: one row per time step)")
    simulate.add_argument("--stop-time", type=float, help="Override the configured stop time")
    simulate.add_argument("--csv", action="store_true",
                          help="Write the time series as CSV instead of JSON (vector signals as columns name(1), ...)")
    simulate.add_argument("--no-files", action="store_true",
                          help="Do not write the files of FileSink blocks (written by default, relative to the "
                               "current directory)")
    codegen = model_commands.add_parser("codegen", help="Generate C11 source, a Python module or an FMU")
    codegen.add_argument("--language", choices=("c", "python", "fmu"), default="c",
                         help="c (default), python (standard library only) or fmu (FMI 2.0 Co-Simulation, needs -o)")
    convert = model_commands.add_parser("convert", help="Convert a model to XML version 2")
    blocks = model_commands.add_parser("blocks", help="List the block library by category with descriptions")
    blocks.add_argument("--json", action="store_true", help="Write the library as JSON (with port rules)")
    blocks.add_argument("--category", help="Only list blocks of this category (case-insensitive)")
    for command in (validate, simulate, codegen, convert):
        command.add_argument("file", type=Path, metavar="MODEL.xml")
    for command in (simulate, codegen, convert):
        command.add_argument("-o", "--output", type=Path, help="Write to a new file instead of standard output")
    commands.add_parser("repl", help="Open an interactive workspace")
    commands.add_parser("about", help="Show the license and third-party notices")
    help_command = commands.add_parser("help", help="Search the function handbook")
    help_command.add_argument("query", nargs="?", default="")
    commands.add_parser("mcp", help="Serve numerical and model tools over MCP stdio")
    worker = commands.add_parser("worker", help="Run the desktop worker")
    worker.add_argument("--port", required=True, type=int)
    return parser


def _write_output(text, path):
    if path is None:
        sys.stdout.write(text)
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)


def _import_m_script(arguments):
    from .mscript import MScriptImportError, translate

    try:
        source = arguments.file.read_text(encoding="utf-8-sig")
        python = translate(source, str(arguments.file))
        _write_output(python, arguments.output)
    except UnicodeError as error:
        print(f"{arguments.file}: cannot translate UTF-8 text: {error}", file=sys.stderr)
        return 1
    except (MScriptImportError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def _reject_json_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def _simulate_model(plan, path):
    from .model import ModelError, Simulator

    try:
        rows = json.loads(path.read_text(encoding="utf-8"), parse_int=float,
                          parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as error:
        raise ModelError(f"{path}: invalid input JSON: {error}") from error
    if not isinstance(rows, list):
        raise ModelError(f"{path}: expected a JSON array of input rows")

    simulator = Simulator(plan)
    outputs = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, list):
            raise ModelError(f"{path}: row {index}: expected an array")
        try:
            values = simulator.step(row)
        except ModelError as error:
            raise ModelError(f"{path}: row {index}: {error}") from error
        if not all(map(isfinite, values)):
            raise ModelError(f"{path}: row {index}: model produced a non-finite output")
        outputs.append(values)
    return json.dumps(outputs, allow_nan=False) + "\n"


def _read_rows(path):
    from .model import ModelError

    try:
        rows = json.loads(path.read_text(encoding="utf-8"), parse_int=float,
                          parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as error:
        raise ModelError(f"{path}: invalid input JSON: {error}") from error
    if not isinstance(rows, list) or not all(isinstance(row, list) for row in rows):
        raise ModelError(f"{path}: expected a JSON array of input rows")
    for index, row in enumerate(rows, start=1):
        if not all(type(value) is float for value in row):
            raise ModelError(f"{path}: row {index}: inputs must be real numbers")
    return rows


def _model_series(arguments, text):
    from . import model_api
    from .model import ModelError

    inputs = None
    if arguments.inputs is not None:
        import numpy

        inputs = numpy.array(_read_rows(arguments.inputs), dtype=float)
    try:
        result = model_api.simulate_xml(text, stop_time=arguments.stop_time, inputs=inputs)
        if not arguments.no_files:
            for path in model_api.write_result_files(result):
                print(f"Wrote {path}", file=sys.stderr)
        if arguments.csv:
            return model_api.result_csv(result)
        return json.dumps(model_api.result_json(result), allow_nan=False) + "\n"
    except (ValueError, ArithmeticError) as error:
        raise ModelError(f"{arguments.file}: {error}") from error


def _model_library(arguments):
    from .model_api import library_entries

    entries = library_entries()
    if arguments.category is not None:
        wanted = arguments.category.casefold()
        entries = [entry for entry in entries if entry["category"].casefold() == wanted]
        if not entries:
            print(f"No blocks in category {arguments.category!r}", file=sys.stderr)
            return 1
    if arguments.json:
        print(json.dumps({"blocks": entries}))
        return 0
    categories = {}
    for entry in entries:
        categories.setdefault(entry["category"], []).append(entry)
    for index, (category, members) in enumerate(categories.items()):
        if index:
            print()
        print(f"{category}:")
        for entry in members:
            ports = "/".join(str(count) if count >= 0 else "n" for count in (entry["inputs"], entry["outputs"]))
            print(f"  {entry['type']:<22} {ports:<5} {entry['description']}".rstrip())
            params = ", ".join(f"{param['name']}={param['default']}" for param in entry["params"])
            if params:
                print(f"  {'':<22} {'':<5} {params}")
    return 0


def _model_v2(arguments, text):
    from . import model_api
    from .model import ModelError

    try:
        if arguments.model_command == "validate":
            print(json.dumps(model_api.summary_v2(text)))
            return
        if arguments.model_command == "codegen" and getattr(arguments, "language", "c") == "fmu":
            from .model_fmu import export_fmu

            if arguments.output is None:
                raise ModelError("FMU export needs an output file (-o model.fmu)")
            if arguments.output.exists():
                raise ModelError(f"{arguments.output} already exists")
            model = model_api.parse_model(text)
            report = export_fmu(model_api._engine().compile_model(model), arguments.output,
                                model_name=model.name or arguments.file.stem)
            print(json.dumps(report))
            return
        if arguments.model_command == "codegen" and getattr(arguments, "language", "c") == "python":
            from .model_py import generate_python

            source = generate_python(model_api._engine().compile_model(model_api.parse_model(text)))
        elif arguments.model_command == "codegen":
            source = model_api.generate_c_xml(text)
        elif arguments.model_command == "convert":
            source = model_api.model_to_xml(model_api.parse_model(text))
        else:
            source = None
    except (ValueError, ArithmeticError) as error:
        raise ModelError(f"{arguments.file}: {error}") from error
    _write_output(_model_series(arguments, text) if source is None else source, arguments.output)


def _model(arguments):
    if arguments.model_command == "blocks":
        return _model_library(arguments)

    from .model import ModelError, compile_model, load_model
    from .model_xml import MODEL_VERSION

    try:
        text = arguments.file.read_bytes()
        from .model_api import xml_version

        if (xml_version(text) == "2" or arguments.model_command == "convert"
                or (arguments.model_command == "simulate" and arguments.inputs is None)):
            _model_v2(arguments, text)
            return 0
        if arguments.model_command == "simulate" and (arguments.csv or arguments.stop_time is not None):
            raise ModelError(f"{arguments.file}: --csv and --stop-time need a time-series simulation; "
                             "omit --inputs or use a version 2 model")
        model = load_model(arguments.file)
        try:
            plan = compile_model(model)
        except ModelError as error:
            raise ModelError(f"{arguments.file}: {error}") from error

        if arguments.model_command == "validate":
            info = {
                "version": MODEL_VERSION,
                "inputs": [plan.blocks[index].id for index in plan.inputs],
                "outputs": [plan.blocks[index].id for index in plan.outputs],
                "states": [plan.blocks[index].id for index in plan.delays],
            }
            print(json.dumps(info))
        elif arguments.model_command == "simulate":
            _write_output(_simulate_model(plan, arguments.inputs), arguments.output)
        else:
            from .model_c import generate_c

            _write_output(generate_c(plan), arguments.output)
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def _repl(session):
    incomplete = False
    interactive = sys.stdin.isatty()
    while True:
        try:
            source = input(("... " if incomplete else ">>> ") if interactive else "")
            incomplete = session.console(source)
        except EOFError:
            if incomplete:
                try:
                    if session.console(""):
                        print("Incomplete console input", file=sys.stderr)
                        return 1
                except Exception:
                    traceback.print_exc()
                    return 1
            return 0
        except KeyboardInterrupt:
            session.reset_console()
            incomplete = False
            print("\nKeyboardInterrupt", file=sys.stderr)
        except Exception:
            traceback.print_exc()
            incomplete = False


def about_text():
    """Version and license notices with the location of the bundled third-party license texts."""
    from importlib import metadata

    try:
        version = metadata.version("pykalkyl")
    except metadata.PackageNotFoundError:
        version = "development"
    # Headless package: <base>/python/bin/python3 with <base>/THIRD-PARTY-NOTICES.md and <base>/Third-Party.
    base = Path(sys.prefix).parent
    notices = base / "THIRD-PARTY-NOTICES.md"
    location = (f"Third-party notices: {notices}" if notices.is_file()
                else "Third-party notices: THIRD-PARTY-NOTICES.md in the PyKalkyl distribution or source tree")
    if (base / "Third-Party").is_dir():
        location += f"\nLicense texts: {base / 'Third-Party'}"
    return (f"PyKalkyl {version}\nLicensed under the BSD 3-Clause License.\n\n"
            "Bundles CPython (PSF License 2.0) with OpenSSL (Apache License 2.0) and further libraries, plus NumPy, "
            "SciPy, SymPy, mpmath, Matplotlib, Pillow and their dependencies under their own licenses.\n"
            f"{location}")


def main(argv=None):
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "worker":
            from .worker import serve

            return serve(arguments.port)

        if arguments.command == "about":
            print(about_text())
            return 0

        if arguments.command == "import-m":
            return _import_m_script(arguments)

        if arguments.command == "model":
            return _model(arguments)

        if arguments.command == "mcp":
            from .mcp import serve

            return serve()

        from . import catalog
        from .session import Session, format_help

        if arguments.command == "run":
            filename = arguments.file.resolve()
            Session(arguments.cwd).run(filename)
        elif arguments.command == "repl":
            return _repl(Session())
        elif arguments.command == "help":
            print(format_help(catalog.help_entries(arguments.query, Session())))
    except KeyboardInterrupt:
        return 130
    except Exception:
        traceback.print_exc()
        return 1
    return 0
