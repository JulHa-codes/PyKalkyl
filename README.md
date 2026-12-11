# PyKalkyl

PyKalkyl is a desktop environment for scientific computing. Its editor,
console and workspace share one Python session. The same runtime also runs
without a display, from the command line or as an MCP server.

PyKalkyl is licensed under the BSD 3-Clause License (see [`LICENSE`](LICENSE)).

## Features

- **Editor, console and workspace** sharing one Python session, with a
  history, search paths, cell execution and a debugger.
- **More than 2,000 numerical commands** on top of NumPy, SciPy and SymPy:
  linear algebra, signal and image processing, statistics, control,
  optimization, finance, geometry, graphs, tables and symbolic math. Enter
  `help("sum")` for the signature and an example of a command.
- **Plots** with zoom, data tips, an inspector and export of the full data.
- **Block models** in XML: validation, fixed- and variable-step simulation,
  state charts, and export to C11, a Python module or an FMU.
- **GUI Builder** for windows that run as tkinter scripts.
- **Optimizer Studio** for curve fitting and constrained minimization, and
  **Network Lab** for training small neural networks. Both write runnable
  Python scripts.
- **Data exchange** with CSV and spreadsheet import, Level 5 MAT files and
  workspace files, plus an importer that turns a subset of `.m` scripts into
  editable Python.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/pykalkyl/` | Platform-independent Python core: numerical commands, session, worker, CLI, model engine and MCP server |
| `examples/` | Example scripts and block models |
| `macos/` | Native macOS app (Swift/AppKit), Xcode project and build scripts |
| `third-party/common/` | Notices and license texts of the Python packages, the same on every platform |
| `third-party/macos/` | Notices and license texts of the macOS runtime and of wheels with macOS-specific native libraries |
| `pyproject.toml`, `uv.lock` | Package metadata and the locked dependency set |

The Python core is shared by every platform. A platform adds a folder with its
app next to `macos/` and a folder with its notices next to
`third-party/macos/`.

## Run from source

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/) 0.13.6.

```sh
uv sync --locked
uv run pykalkyl run examples/signal.py
uv run pykalkyl repl
uv run pykalkyl help linsolve
```

Further commands:

| Command | Purpose |
| --- | --- |
| `pykalkyl run FILE [--cwd DIR]` | Run a Python script in a PyKalkyl session |
| `pykalkyl repl` | Open an interactive workspace |
| `pykalkyl help [TERM]` | Search the function handbook |
| `pykalkyl model validate\|simulate\|codegen\|convert\|blocks` | Work with XML block models |
| `pykalkyl import-m FILE [-o OUT]` | Translate an `.m` script into editable Python |
| `pykalkyl mcp` | Serve numerical and model tools over MCP (stdio) |
| `pykalkyl about` | Show the license and third-party notices |

Before it translates anything, the `.m` importer checks every function the
script calls. If PyKalkyl has no command of that name and the script does not
define it, or if the command exists but the importer cannot translate calls to
it yet, the import stops and lists each such function with its line numbers.

Run Python code only from sources you trust. Scripts run with your account's
file access.

## macOS app

The Swift sources of the macOS app are in `macos/Sources/PyKalkyl`. Signed and
notarized builds are published as a DMG on the repository's GitHub Releases
page; the app checks for updates with [Sparkle](https://sparkle-project.org)
and reads its feed from the `appcast.xml` asset of the latest release. The
Xcode project and the build scripts are not part of this repository.

## Third-party software

The source tree contains no third-party code. Distributions bundle the Python
runtime and the packages pinned in `uv.lock`; the directly distributed macOS
app also bundles Sparkle. Their notices and license texts
are in [`third-party/`](third-party/), grouped into `common` and one folder per
platform. [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) explains the
layout. The build copies the texts into every distribution and stops when an
installed package has no matching license text in the repository.

## License

BSD 3-Clause License. Copyright (c) 2026, Julian Hackh and the PyKalkyl
contributors.
