"""NDJSON worker for the desktop application."""

import json
import os
import queue
import socket
import sys
import threading
import traceback
from contextlib import nullcontext
from math import isfinite

from .mscript import MScriptFunctionError, MScriptImportError, translate


PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 32 * 1024 * 1024


def _strict_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def _strict_float(value):
    number = float(value)
    if not isfinite(number):
        return _strict_constant(value)
    return number


def _write(stream, frame):
    line = json.dumps(frame, ensure_ascii=True, allow_nan=False).encode("utf-8")
    stream.write(line + b"\n")
    stream.flush()


def _gui_call(function, *args):
    from .gui_builder import GuiScriptError

    try:
        return function(*args)
    except GuiScriptError as error:
        raise _GuiError(error) from None


class _GuiError(ValueError):
    """GUI builder error; `respond` adds the line as a diagnostic."""

    def __init__(self, error):
        super().__init__(error.args[0])
        self.line = error.line
        self.message = error.message


def _error_message(error):
    return f"{type(error).__name__}: {error}"


# Requests accepted while the debugger is active (paused, or running an app window).
DEBUG_METHODS = frozenset((
    "debug_resume", "debug_breakpoints", "snapshot", "console", "inspect", "peek", "edit", "help", "plot",
    "figure_info", "figure_edit", "close_figure", "datatip",
    "model_library", "model_validate", "model_codegen",
    "gui_library", "gui_generate", "gui_parse", "app_stop", "job_status", "job_stop",
))
# Requests accepted while a GUI builder app window is open (gui_host.AppHost).
APP_METHODS = DEBUG_METHODS | frozenset((
    "cd", "paths", "save", "translate_m_script", "model_workspace_links",
))
# Requests accepted while an optimizer run or a network training reports progress (jobs.py).
JOB_METHODS = frozenset((
    "job_status", "job_stop", "snapshot", "plot", "figure_info", "datatip", "help", "peek", "inspect",
    "optim_library", "nn_library",
))


class Worker:
    def __init__(self, session=None, wait_for_debugger=None, send_event=None):
        if session is None:
            from .session import Session

            session = Session()
        self.session = session
        self._wait_for_debugger = wait_for_debugger
        self._send_event = send_event
        self.debugger = None
        models = getattr(session, "models", None)
        if send_event is not None and models is not None and hasattr(models, "gui_open"):
            # open_model() in the console opens the desktop editor (MODELING.md M30, "8. Desktop").
            models.gui_open = self.model_open_event
        studios = getattr(session, "studios", None)
        if send_event is not None and studios is not None and hasattr(studios, "gui_open"):
            # open_optimizer() / open_network_lab() in the console open the desktop tool.
            studios.gui_open = self.studio_open_event
        self.methods = {method.__name__: method for method in (
            self.execute, self.console, self.snapshot, self.cd, self.paths,
            self.inspect, self.edit, self.save, self.load, self.help, self.plot,
            self.close_figure, self.translate_m_script, self.debug_start, self.debug_resume,
            self.figure_info, self.figure_edit, self.datatip, self.import_preview, self.import_code, self.peek,
            self.model_library, self.model_validate, self.model_simulate, self.model_codegen,
            self.model_export_fmu, self.model_workspace_links, self.model_fmu_info,
            self.gui_library, self.gui_generate, self.gui_parse, self.app_stop, self.debug_breakpoints,
            self.job_status, self.job_stop,
            self.optim_library, self.optim_check, self.optim_generate, self.optim_parse, self.optim_report,
            self.optim_profile,
            self.nn_library, self.nn_check, self.nn_generate, self.nn_parse, self.nn_report,
        )}
        self.app_host = None
        self.job_host = None

    def respond(self, request):
        if type(request) is not dict:
            raise ValueError("Request must be a JSON object")
        request_id = request.get("id")
        if type(request_id) is not int:
            raise ValueError("Request ID must be an integer")
        response = {"v": PROTOCOL_VERSION, "id": request_id}
        method = request.get("method")
        try:
            if type(request.get("v")) is not int or request["v"] != PROTOCOL_VERSION:
                raise ValueError("Unsupported worker protocol version")
            if type(method) is not str or method not in self.methods:
                raise ValueError(f"Unknown worker method: {method!r}")
            if self.job_running and method not in JOB_METHODS:
                raise ValueError("That operation is unavailable while a job is running")
            if self.app_running and method not in APP_METHODS:
                raise ValueError("That operation is unavailable while an app window is open")
            if self.debugger is not None and method not in DEBUG_METHODS:
                raise ValueError("That operation is unavailable while debugging")
            params = request.get("params", {})
            if type(params) is not dict:
                raise ValueError("Request params must be a JSON object")
            result = self.methods[method](**params)
            success = {**response, "ok": True, "result": result}
            if method == "translate_m_script" and len(json.dumps(success, ensure_ascii=True)) >= MAX_REQUEST_BYTES:
                raise ValueError("Translated script exceeds the worker response size limit")
            return success
        except (Exception, KeyboardInterrupt, SystemExit) as error:
            if method in ("execute", "console", "debug_start"):
                traceback.print_exception(type(error), error, error.__traceback__)
            if isinstance(error, _GuiError):
                return {**response, "ok": False, "error": str(error),
                        "diagnostic": {"line": error.line, "message": error.message}}
            if method == "translate_m_script" and isinstance(error, MScriptImportError):
                diagnostic = {"filename": error.filename, "line": error.line, "column": error.column,
                              "message": error.message}
                if isinstance(error, MScriptFunctionError):
                    diagnostic["functions"] = error.functions
                return {**response, "ok": False, "error": str(error), "diagnostic": diagnostic}
            return {**response, "ok": False, "error": _error_message(error)}

    def translate_m_script(self, source, filename):
        if not isinstance(source, str) or not isinstance(filename, str):
            raise TypeError(".m source and filename must be text")
        # The check for missing functions uses the commands of this session (also those of open studios).
        return {"source": translate(source, filename, available=self.session.functions.keys())}

    def execute(self, source, filename):
        self.session.execute(source, filename)
        return self.snapshot()

    def debug_start(self, source, filename, breakpoints, stop_on_entry=False):
        from .debugger import Debugger

        if self._wait_for_debugger is None:
            raise RuntimeError("No debugger transport is connected")
        if not isinstance(source, str) or not isinstance(filename, str) or type(stop_on_entry) is not bool:
            raise TypeError("Debugging requires a script, a filename, and a boolean stop-on-entry value")
        self.debugger = Debugger(self.session, filename, breakpoints, stop_on_entry, self._wait_for_debugger)
        try:
            stopped = self.debugger.run(source)
        finally:
            self.session.reset_console()
            self.debugger = None
        return {**self.snapshot(), "stopped": stopped}

    def debug_breakpoints(self, breakpoints):
        """Replace the breakpoint set while a debugged script keeps running (an app window)."""
        if self.debugger is None:
            raise ValueError("No script is being debugged")
        self.debugger.set_breakpoints(breakpoints)
        return {}

    @property
    def app_running(self):
        return self.app_host is not None and self.app_host.running

    def app_stop(self):
        """Close the app window opened by the running script."""
        if not self.app_running:
            raise ValueError("No app window is open")
        self.app_host.stop()
        return {}

    # Long-running jobs (jobs.py): optimizer runs and network training.

    @property
    def job_running(self):
        return self.job_host is not None and self.job_host.running

    def job_status(self):
        """Progress and decimated history of the running (or last) job."""
        if self.job_host is None:
            return {"running": False}
        return self.job_host.status()

    def job_stop(self):
        """Ask the running job to stop after its current step."""
        if not self.job_running:
            raise ValueError("No job is running")
        self.job_host.stop()
        return {}

    def studio_open_event(self, tool, path=None, spec=None):
        """Ask the desktop to open Optimizer Studio ("optimizer") or Network Lab ("network")."""
        if self._send_event is None:
            raise RuntimeError("No desktop is connected")
        from .studio_files import json_safe

        self._send_event({"v": PROTOCOL_VERSION, "event": "studio_open", "tool": str(tool),
                          "path": None if path is None else str(path), "spec": json_safe(spec)})

    def suspended_tracing(self):
        """Requests handled inside a running script are not traced by the debugger."""
        if self.debugger is None:
            return nullcontext()
        return self.debugger.suspended()

    # GUI builder (gui_builder.py).

    def gui_library(self):
        from . import gui_builder

        return gui_builder.library()

    def gui_generate(self, layout, source=None, renames=None):
        from . import gui_builder

        if source is not None and not isinstance(source, str):
            raise TypeError("The script source must be text")
        return _gui_call(gui_builder.generate, layout, source, renames)

    def gui_parse(self, source):
        from . import gui_builder

        if not isinstance(source, str):
            raise TypeError("The script source must be text")
        return _gui_call(gui_builder.parse, source)

    # Optimizer Studio (STUDIO.md)
    # Spec and script errors are answered with a `diagnostic` like the GUI builder's: {"line", "message"},
    # where a spec problem has line null and its message starts with the spec path ("parameters[1].lower: ...").

    def _optim_call(self, function, *args, **kwargs):
        from .optim_studio import StudioSpecError
        from .studio_files import StudioScriptError

        try:
            return function(*args, **kwargs)
        except StudioScriptError as error:
            raise _GuiError(error) from None
        except StudioSpecError as error:
            message = f"{error.path}: {error.message}" if error.path else error.message
            raise _GuiError(StudioScriptError(message)) from None

    def _optim_result(self, name):
        """The OptimResult stored in the workspace variable `name`."""
        from .optim_studio import OptimResult

        if not isinstance(name, str) or not name.isidentifier():
            raise TypeError("The result must be the name of a workspace variable")
        value = self.session.namespace.get(name)
        if value is None:
            raise KeyError(f"Workspace has no variable named {name!r}")
        if not isinstance(value, OptimResult):
            raise TypeError(f"Workspace variable {name!r} is not an optimizer result")
        return value

    def optim_library(self):
        """Solvers with their option schemas, the expression math names and the spec version."""
        from . import optim_studio

        return optim_studio.library()

    def optim_check(self, spec, directory=None):
        """Normalized spec, diagnostics, name classes, data shapes and a preview; never fails for user errors.

        Data variables come from the workspace, else from `<name>_data.npz` in `directory` (optional).
        """
        from . import optim_studio

        path = None
        try:
            if isinstance(directory, str) and directory and isinstance(spec, dict) and \
                    isinstance(spec.get("name"), str) and spec["name"].isidentifier():
                candidate = self.session._absolute(directory) / f"{spec['name']}_data.npz"
                path = candidate if candidate.is_file() else None
        except (OSError, ValueError):
            path = None
        return optim_studio.analyze(spec, self.session.namespace, path)

    def optim_generate(self, spec, directory, sources=None):
        """Write `<name>_problem.py`, `_run.py`, `_validate.py` (and `_data.npz`) into `directory`."""
        from . import optim_codegen

        if not isinstance(directory, str) or not directory.strip():
            raise TypeError("The directory must be a path")
        if sources is not None and (type(sources) is not dict
                                    or not all(isinstance(text, str) for text in sources.values())):
            raise TypeError("sources must map a role to the script text")
        folder = self.session._absolute(directory)
        return self._optim_call(optim_codegen.generate, spec, folder, sources, self.session.namespace)

    def optim_parse(self, source):
        """Specification and warnings of a definition script."""
        from . import optim_codegen

        if not isinstance(source, str):
            raise TypeError("The script source must be text")
        return self._optim_call(optim_codegen.parse, source)

    def optim_report(self, result, figures=None):
        """Optimizer report of a workspace result plus `figures` (ids) and the refreshed `snapshot`."""
        from . import optim_validate

        value = self._optim_result(result)
        if figures is None:
            figures = []
        if type(figures) is not list or not all(isinstance(name, str) for name in figures):
            raise TypeError("figures must be an array of figure names")
        report = self._optim_call(optim_validate.report, value, figures, plots=self.session.plots)
        return {**report, "snapshot": self.snapshot()}

    def optim_profile(self, result, parameter, points=21):
        """Objective profile along one free parameter; runs as a job (kind "profile", tag = spec name)."""
        from . import jobs, optim_validate

        value = self._optim_result(result)
        if not isinstance(parameter, str) or parameter not in value.problem.free_names:
            raise ValueError(f"{parameter!r} is not a free parameter of {result}")
        if isinstance(points, bool) or not isinstance(points, int) or not 3 <= points <= 501:
            raise ValueError("points must be an integer between 3 and 501")
        with jobs.begin("profile", f"Profile of {parameter} ({value.name})", total=points, tag=value.name) as job:
            profile = self._optim_call(optim_validate.profiles, value, parameter, points=points, job=job)
            job.summary = {"parameter": parameter, "status": profile["status"]}
        return profile

    # End of Optimizer Studio (STUDIO.md)

    # Network Lab (STUDIO.md)
    # Spec, graph and script errors are answered with a `diagnostic` like Optimizer Studio's: {"line", "message"},
    # where a spec problem has line null and its message starts with the spec path ("training.epochs: ...") or
    # names the layer ("Layer 'dense_1' (n2): ...").

    def _nn_call(self, function, *args, **kwargs):
        from .nn_graph import GraphError
        from .nn_train import TrainingError
        from .studio_files import StudioScriptError

        try:
            return function(*args, **kwargs)
        except StudioScriptError as error:
            raise _GuiError(error) from None
        except (TrainingError, GraphError) as error:
            raise _GuiError(StudioScriptError(str(error))) from None

    def _nn_network(self, name):
        """The trained network stored in the workspace variable `name`."""
        from .nn_graph import Network

        if not isinstance(name, str) or not name.isidentifier():
            raise TypeError("The network must be the name of a workspace variable")
        value = self.session.namespace.get(name)
        if value is None:
            raise KeyError(f"Workspace has no variable named {name!r}")
        if not isinstance(value, Network):
            raise TypeError(f"Workspace variable {name!r} is not a network")
        return value

    def nn_library(self):
        """Layer catalog, optimizers, schedules, activations, defaults and the spec version."""
        from . import nn_codegen

        return nn_codegen.library()

    def nn_check(self, spec, directory=None):
        """Normalized spec, layer shapes and parameters, diagnostics and data summary; never fails for user errors.

        Data variables come from the workspace, else from `<name>_data.npz` in `directory` (optional).
        """
        from . import nn_codegen

        path = None
        try:
            if isinstance(directory, str) and directory and isinstance(spec, dict) and \
                    isinstance(spec.get("name"), str) and spec["name"].isidentifier():
                candidate = self.session._absolute(directory) / f"{spec['name']}_data.npz"
                path = candidate if candidate.is_file() else None
        except (OSError, ValueError):
            path = None
        return nn_codegen.analyze(spec, self.session.namespace, path)

    def nn_generate(self, spec, directory, sources=None):
        """Write `<name>_net.py`, `_train.py`, `_validate.py` (and `_data.npz`) into `directory`."""
        from . import nn_codegen

        if not isinstance(directory, str) or not directory.strip():
            raise TypeError("The directory must be a path")
        if sources is not None and (type(sources) is not dict
                                    or not all(isinstance(text, str) for text in sources.values())):
            raise TypeError("sources must map a role to the script text")
        folder = self.session._absolute(directory)
        return self._nn_call(nn_codegen.generate, spec, folder, sources, self.session.namespace)

    def nn_parse(self, source):
        """Specification and warnings of a definition script."""
        from . import nn_codegen

        if not isinstance(source, str):
            raise TypeError("The script source must be text")
        return self._nn_call(nn_codegen.parse, source)

    def nn_report(self, net, figures=None):
        """Network report of a workspace network plus `figures` (ids) and the refreshed `snapshot`.

        A network fresh from training is evaluated on its own splits; a loaded one on its data from the
        workspace or `<name>_data.npz` in the current folder.
        """
        from . import nn_metrics
        from .nn_api import evaluation_dataset

        value = self._nn_network(net)
        if figures is None:
            figures = []
        if type(figures) is not list or not all(isinstance(name, str) for name in figures):
            raise TypeError("figures must be an array of figure names")

        def build():
            with self.session._execution():
                dataset = evaluation_dataset(value, None, self.session.namespace)
            return nn_metrics.report(value, dataset, getattr(value, "history", None), figures=figures,
                                     plots=self.session.plots)

        report = self._nn_call(build)
        return {**report, "snapshot": self.snapshot()}

    # End of Network Lab (STUDIO.md)

    def debug_resume(self, action, breakpoints):
        if self.debugger is None:
            raise ValueError("The debugger is not paused")
        self.debugger.resume(action, breakpoints)
        self.session.reset_console()  # an unfinished console statement belongs to the previous stop
        return {}

    def console(self, source):
        incomplete = self.session.console(source)
        return {**self.snapshot(), "incomplete": incomplete}

    def snapshot(self):
        return self.session.snapshot()

    def cd(self, path):
        self.session.cd(path)
        return self.snapshot()

    def paths(self, paths=None):
        if paths is not None:
            if type(paths) is not list or not all(type(path) is str for path in paths):
                raise ValueError("Paths must be an ordered array of directory strings")
            self.session.set_paths(paths)
        return self.snapshot()

    def peek(self, name):
        return self.session.peek(name)

    def inspect(self, name, row, column, rows, columns):
        return {"values": self.session.inspect(name, row, column, rows, columns)}

    def edit(self, name, row, column, value):
        self.session.edit(name, row, column, value)
        return self.snapshot()

    def save(self, path, names=None):
        if names is None:
            names = []
        if type(names) is not list or not all(type(name) is str for name in names):
            raise ValueError("Variable names must be an array of strings")
        return {"skipped": self.session.save(path, *names)}

    def load(self, path):
        self.session.load(path)
        return self.snapshot()

    def help(self, query=""):
        from . import catalog

        return {"entries": catalog.help_entries(query, self.session)}

    def plot(self, figure, width, xmin=None, xmax=None, height=None, views=None):
        return self.session.plots.preview(figure, width, xmin=xmin, xmax=xmax, height=height, views=views)

    def figure_info(self, figure):
        return self.session.plots.figure_info(figure)

    def figure_edit(self, figure, changes, panel=None, item=None):
        self.session.plots.edit_figure(figure, changes, panel=panel, item=item)
        return {**self.snapshot(), "info": self.session.plots.figure_info(figure)}

    def datatip(self, figure, panel, x, y, xscale, yscale, views=None):
        return self.session.plots.datatip(figure, panel, x, y, xscale, yscale, views=views)

    def _import_path(self, path):
        if not isinstance(path, str):
            raise TypeError("The import path must be text")
        return self.session._absolute(path)

    def import_preview(self, path, options=None):
        from . import data_import

        return data_import.preview(self._import_path(path), options)

    def import_code(self, path, options, output="table", name="data", kind="script", function="importfile"):
        from . import data_import

        source = data_import.import_code(self._import_path(path), options, output, name, kind,
                                         cwd=self.session.cwd, function=function)
        return {"source": source}

    def close_figure(self, figure):
        self.session.plots.close(figure)
        return self.snapshot()

    # Block diagram editor (MODELING.md, "Worker protocol additions").

    def model_library(self):
        """Block library for the editor; `port_rule` lets the editor compute variable port counts itself."""
        from .model_blocks import LIBRARY

        blocks = []
        for key, spec in LIBRARY.items():
            kind = str(getattr(spec, "type", key))
            entry = {
                "type": kind,
                "category": str(spec.category),
                "params": [{"name": str(name), "default": "" if default is None else str(default)}
                           for name, default in spec.params],
                "inputs": int(spec.inputs),
                "outputs": int(spec.outputs),
            }
            description = getattr(spec, "description", "")
            if description:
                entry["description"] = str(description)
            rule = _port_rule(kind)
            if rule is not _NO_RULE:
                entry["port_rule"] = rule  # null: ports not expressible as a rule (Chart: from the chart)
            blocks.append(entry)
        return {"blocks": blocks}

    def model_open_event(self, name, xml, path=None):
        """Send a `model_open` event so the desktop opens (or refreshes) the model editor."""
        if self._send_event is None:
            return False
        if not isinstance(name, str) or not isinstance(xml, str):
            raise TypeError("model_open needs a model name and XML text")
        self._send_event({"v": PROTOCOL_VERSION, "event": "model_open", "name": name, "xml": xml,
                          "path": None if path is None else str(path)})
        return True

    def model_validate(self, xml, draft=False):
        from .model import compile_model, parse_model

        text = _model_text(xml)
        if type(draft) is not bool:
            raise TypeError("draft must be a boolean")
        inputs, outputs = _model_ports(text)
        errors, states, signals = [], [], None
        try:
            if draft:
                _parse_draft(parse_model, text)
            else:
                text, _ = self._bind_model(text)
                model = parse_model(text.encode("utf-8"))
                plan = compile_model(model)
        except Exception as error:  # Any engine failure is reported, not raised.
            errors.append(_model_error(error))
        else:
            if not draft:
                try:
                    states = _model_states(model, text)
                except Exception as error:
                    errors.append(_model_error(error))
                signals = _model_signal_widths(plan)
                if signals is not None:
                    _add_signal_names(signals, plan)
        result = {"inputs": inputs, "outputs": outputs, "states": states, "errors": errors}
        if signals is not None:
            result["signals"] = signals
        return result

    def model_simulate(self, xml, stop_time=None):
        from .model import compile_model, parse_model, simulate

        text = _model_text(xml)
        if stop_time is not None:
            if isinstance(stop_time, bool) or not isinstance(stop_time, (int, float)) or not isfinite(stop_time):
                raise TypeError("The stop time must be a finite number")
            stop_time = float(stop_time)
        text, inputs = self._bind_model(text)
        plan = compile_model(parse_model(text.encode("utf-8")))
        options = {"inputs": inputs} if inputs is not None else {}
        result = simulate(plan, stop_time=stop_time, **options)  # FileSink files are not written by the editor
        payload = _simulation_payload(result)
        try:
            from .model_api import chart_states

            charts = chart_states(plan, result)
        except Exception:  # active states are optional (editor highlighting)
            charts = {}
        if charts:
            payload["charts"] = charts
        return payload

    def _bind_model(self, text):
        """Replace workspace references (parameters, VariableSource variables, external input) by their values."""
        from .model_workspace import bind_workspace

        cwd = getattr(self.session, "cwd", None)
        bound, inputs, _ = bind_workspace(text, getattr(self.session, "namespace", None),
                                          base=None if cwd is None else str(cwd))
        return bound, inputs

    def model_fmu_info(self, path):
        """Inputs, outputs and platforms of an FMU file (relative paths start in the session folder)."""
        from .model_fmu import fmu_info

        if not isinstance(path, str) or not path.strip():
            raise TypeError("The FMU needs a file path")
        return fmu_info(self.session._absolute(path.strip())).as_dict()

    def model_codegen(self, xml, language="c"):
        """Generated source of the model: language 'c' (C11) or 'python' (dependency-free module)."""
        from .model import compile_model, parse_model

        text, _ = self._bind_model(_model_text(xml))
        plan = compile_model(parse_model(text.encode("utf-8")))
        if language == "python":
            from .model_py import generate_python

            return {"source": generate_python(plan), "language": "python"}
        if language != "c":
            raise ValueError("language must be 'c' or 'python'")
        from .model_c import generate_c

        return {"source": generate_c(plan), "language": "c"}

    def model_export_fmu(self, xml, path, binary=True):
        """Write an FMI 2.0 Co-Simulation FMU of the model to path; reports whether a binary was included."""
        from .model import compile_model, parse_model
        from .model_fmu import export_fmu

        if not isinstance(path, str) or not path:
            raise TypeError("The FMU needs a file path")
        if type(binary) is not bool:
            raise TypeError("binary must be a boolean")
        text, _ = self._bind_model(_model_text(xml))
        model = parse_model(text.encode("utf-8"))
        report = export_fmu(compile_model(model), path, model_name=model.name or "model", binary=binary)
        return report

    def model_workspace_links(self, xml):
        """Workspace links of a model and whether each variable currently exists in the workspace."""
        from .model_workspace import lookup, workspace_links

        namespace = getattr(self.session, "namespace", {})
        links = workspace_links(_model_text(xml))
        for link in links:
            try:
                lookup(namespace, link["variable"])
                link["defined"] = True
            except ValueError:
                link["defined"] = False
        return {"links": links}


MODEL_SIGNAL_ROWS = 20_000


_NO_RULE = object()


def _port_rule(kind):
    """Serializable port rule from `model_api.port_rule`; None (sent as null) when it cannot be expressed,
    `_NO_RULE` (field omitted) when computing it failed."""
    try:
        from .model_api import port_rule

        return port_rule(kind)
    except Exception:  # A rule is an optimization for the editor; the library stays usable without it.
        return _NO_RULE


def _add_signal_names(signals, plan):
    """Add `names` (bus element names, list of {name, width}) to the `signals` entries of bus outputs."""
    try:
        from .model_api import signal_names

        names = {(entry["block"], entry["output"]): entry["names"] for entry in signal_names(plan)}
    except Exception:  # Older engines have no bus names; widths stay valid without them.
        return
    for entry in signals:
        leaves = names.get((entry["block"], entry["output"]))
        if leaves:
            entry["names"] = leaves


def _model_text(xml):
    if not isinstance(xml, str):
        raise TypeError("The model must be XML text")
    return xml


def _model_error(error):
    message = str(error)
    return message if message else type(error).__name__


def _parse_draft(parse_model, text):
    """Check an unfinished diagram: engine draft mode when available, else well-formed XML only."""
    import inspect

    try:
        accepts = "draft" in inspect.signature(parse_model).parameters
    except (TypeError, ValueError):
        accepts = False
    if accepts:
        return parse_model(text.encode("utf-8"), draft=True)
    from xml.etree import ElementTree

    root = ElementTree.fromstring(text.encode("utf-8"))
    if root.tag != "model":
        raise ValueError("The document is not a PyKalkyl model (missing <model> root)")
    return None


def _model_signal_widths(plan):
    """`signals` for model_validate: list of {block, output, width}, or None without engine support."""
    try:
        import importlib

        engine = importlib.import_module(f"{__package__}.model")
        function = getattr(engine, "signal_widths", None)
        if function is None:
            return None
        raw = function(plan)
    except Exception:
        return None
    blocks = getattr(plan, "blocks", ())

    def block_name(value):
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(blocks):
            return str(getattr(blocks[value], "id", value))
        return str(value)

    entries = []
    try:
        if isinstance(raw, dict):
            items = []
            for key, width in raw.items():
                if isinstance(key, tuple) and len(key) == 2:
                    items.append((key[0], key[1], width))
                elif isinstance(key, str) and ":" in key:
                    block, output = key.rsplit(":", 1)
                    items.append((block, output, width))
                else:
                    items.append((key, 1, width))
        else:
            items = []
            for item in raw or ():
                if isinstance(item, dict):
                    items.append((item.get("block"), item.get("output", 1), item.get("width", 1)))
                else:
                    block, output, width = item
                    items.append((block, output, width))
        for block, output, width in items:
            output, width = int(output), int(width)
            if output < 1 or width < 1:
                continue
            entries.append({"block": block_name(block), "output": output, "width": width})
    except (TypeError, ValueError):
        return None
    return entries


def _model_ports(text):
    """Top-level Input/Output IDs ordered by their port parameter, else declaration order."""
    from xml.etree import ElementTree

    try:
        root = ElementTree.fromstring(text.encode("utf-8"))
    except ElementTree.ParseError:
        return [], []
    blocks = root.find("blocks")
    if blocks is None:
        return [], []
    found = {"Input": [], "Output": []}
    for index, block in enumerate(blocks.findall("block")):
        kind = block.get("type")
        if kind not in found:
            continue
        port = index + 1_000_000
        for param in block.findall("param"):
            if param.get("name") == "port":
                try:
                    port = int(float(param.get("value", "")))
                except ValueError:
                    pass
        found[kind].append((port, index, block.get("id", "")))
    return ([identifier for *_, identifier in sorted(found["Input"])],
            [identifier for *_, identifier in sorted(found["Output"])])


def _model_states(model, text):
    """IDs of blocks holding state, taken from a single base-step simulation."""
    from xml.etree import ElementTree

    from .model import simulate

    root = ElementTree.fromstring(text.encode("utf-8"))
    config = root.find("config")
    if root.get("version", "1") == "1" or config is None:
        start, step = (0.0, 1.0) if root.get("version", "1") == "1" else (0.0, 0.01)
    else:
        start = float(config.get("start_time", "0"))
        step = float(config.get("fixed_step", "0.01"))
    result = simulate(model, stop_time=start + step)
    return sorted(str(name) for name in (getattr(result, "states", None) or {}))


def _finite_list(values):
    return [float(value) if isfinite(value) else None for value in values]


def _signal_columns(name, values, rows):
    """Columns of one signal: `name` for width 1, `name(1)`, `name(2)`, ... for vectors (rows x width)."""
    import numpy

    data = numpy.asarray(values, dtype=float)
    if data.ndim == 2 and data.shape[0] != rows and data.shape[1] == rows:
        data = data.T
    if data.ndim <= 1 or (data.ndim == 2 and data.shape[1] == 1):
        column = data.reshape(-1)
        return [(name, column)] if len(column) == rows else []
    if data.ndim != 2 or data.shape[0] != rows:
        return []
    return [(f"{name}({index + 1})", data[:, index]) for index in range(data.shape[1])]


def _simulation_payload(result):
    """`model_simulate` result: vector signals are split into columns `name(1)`, `name(2)`, ...

    `outputs` lists the output column names in port order, `logged` maps every logged signal to its columns,
    `widths` gives the width of every signal by its original name; `time` may be non-equidistant
    (variable-step solvers).
    """
    import numpy

    time = numpy.asarray(result.time, dtype=float).reshape(-1)
    rows = len(time)
    stride = max(1, -(-rows // MODEL_SIGNAL_ROWS))
    picks = numpy.arange(0, rows, stride)
    if rows and picks[-1] != rows - 1:  # always keep the final row
        picks = numpy.append(picks[:-1] if len(picks) >= MODEL_SIGNAL_ROWS else picks, rows - 1)
    signals, scopes, outputs, widths = {}, {}, [], {}

    def add(label, column):
        signals[label] = _finite_list(column[picks].tolist())

    for name, values in (result.outputs or {}).items():
        name = str(name)
        columns = _signal_columns(name, values, rows)
        if columns:
            widths[name] = len(columns)
        for label, column in columns:
            add(label, column)
            outputs.append(label)
    for name, values in (result.logged or {}).items():
        name = str(name)
        columns = _signal_columns(name, values, rows)
        if columns:
            widths.setdefault(name, len(columns))
        labels = []
        for label, column in columns:
            if label in signals:
                label = f"{label} (logged)"
            add(label, column)
            labels.append(label)
        scopes[name] = labels
    return {"time": _finite_list(time[picks].tolist()), "signals": signals, "outputs": outputs,
            "logged": scopes, "widths": widths, "rows": rows, "decimation": int(stride)}


def serve(port):
    token = os.environ.pop("PYKALKYL_TOKEN", None)
    if not token:
        raise ValueError("PYKALKYL_TOKEN is required to start the desktop worker")
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    with socket.create_connection(("127.0.0.1", port)) as connection, connection.makefile("rwb") as stream:
        _write(stream, {"v": PROTOCOL_VERSION, "token": token})
        requests = _RequestReader(stream)

        def process(line):
            if len(line) > MAX_REQUEST_BYTES or not line.endswith(b"\n"):
                raise ValueError("Worker request exceeds the size limit or is missing a newline")
            request = json.loads(line.decode("utf-8"), parse_constant=_strict_constant, parse_float=_strict_float)
            response = worker.respond(request)
            sys.stdout.flush()
            sys.stderr.flush()
            _write(stream, response)

        def handle_request():
            line = requests.get()
            if not line:
                return False
            process(line)
            return True

        def poll(timeout):
            """Handle at most one request within `timeout` seconds; False once the desktop disconnects."""
            line = requests.get(timeout)
            if line is _NO_REQUEST:
                return True
            if not line:
                return False
            with worker.suspended_tracing():
                process(line)
            return True

        def wait_for_debugger(location):
            sys.stdout.flush()
            sys.stderr.flush()
            _write(stream, {"v": PROTOCOL_VERSION, "event": "debug_paused", "location": location})
            while worker.debugger.command is None and handle_request():
                pass

        def send_event(frame):
            sys.stdout.flush()
            sys.stderr.flush()
            _write(stream, frame)

        worker = Worker(wait_for_debugger=wait_for_debugger, send_event=send_event)
        from . import gui_host

        worker.app_host = gui_host.AppHost(worker, poll, send_event)
        gui_host.install(worker.app_host)
        from . import jobs

        worker.job_host = jobs.JobHost(worker, poll, send_event)
        jobs.install(worker.job_host)
        try:
            while handle_request():
                pass
        finally:
            gui_host.install(None)
            jobs.install(None)
    return 0


_NO_REQUEST = object()


class _RequestReader:
    """Reads request lines on a thread so the main thread can wait with a timeout.

    The main thread must own Tk on macOS, so an open app window interleaves its
    events with requests (`gui_host.AppHost`). An empty bytes object marks the
    end of the connection.
    """

    def __init__(self, stream):
        self._stream = stream
        self._lines = queue.Queue()
        self._thread = threading.Thread(target=self._read, name="pykalkyl-requests", daemon=True)
        self._thread.start()

    def _read(self):
        try:
            while True:
                line = self._stream.readline(MAX_REQUEST_BYTES + 1)
                self._lines.put(line)
                if not line:
                    return
                if len(line) > MAX_REQUEST_BYTES or not line.endswith(b"\n"):
                    return  # the main thread rejects the oversized frame and stops
        except (OSError, ValueError):
            self._lines.put(b"")

    def get(self, timeout=None):
        try:
            if timeout is not None and timeout <= 0:
                return self._lines.get_nowait()
            return self._lines.get(timeout=timeout)
        except queue.Empty:
            return _NO_REQUEST
