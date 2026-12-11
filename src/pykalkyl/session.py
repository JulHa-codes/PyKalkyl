"""Shared Python session for the desktop worker and command line."""

import __future__
import ast
import builtins
import codeop
import inspect
import os
import reprlib
import sys
from contextlib import contextmanager
from pathlib import Path

from . import catalog, data_import, mscript, workspace
from .model_api import ModelRegistry
from .plots import PlotStore
from .random_m25 import RandomStream, using_random_stream
from .studio_api import StudioRegistry
from .symbolic_m33 import OVERLOADS


FUTURE_FLAGS = sum(getattr(__future__, name).compiler_flag for name in __future__.all_feature_names)
_MISSING = object()


class _Namespace(dict):
    def __init__(self, session, name):
        super().__init__(__builtins__=builtins.__dict__, __name__=name)
        self.session = session

    def __missing__(self, name):
        if name in OVERLOADS:
            return OVERLOADS[name]
        if name in self.session.functions:
            return self.session.functions[name]
        if not name.startswith("__") and name not in builtins.__dict__:
            function = self.session.resolve_function(name)
            if function is not None:
                return function
        raise KeyError(name)


class Session:
    """Run scripts and commands in one persistent Python namespace."""

    def __init__(self, cwd=None):
        self.cwd = Path.cwd()
        if cwd is not None:
            self.cwd = self._directory(cwd)
        self.search_paths = []
        self.startup_path = frozenset(sys.path)
        self.plots = PlotStore()
        self._random_stream = RandomStream()
        self.commands = {function.__name__: function for function in (
            self.clear, self.cd, self.pwd, self.addpath, self.rmpath, self.path,
            self.genpath, self.which, self.save, self.load, self.savemat, self.loadmat, self.help,
            self.syms,
        )}
        self.commands.update(data_import.commands())
        self.models = ModelRegistry(self)
        self.commands.update(self.models.commands())
        self.studios = StudioRegistry(self)
        self.commands.update(self.studios.commands())
        self.functions = {
            **catalog.numeric_functions(), **self.plots.commands(), **self.commands,
            **mscript.runtime_functions(self.plots),
        }
        self.namespace = _Namespace(self, "__main__")
        self._loaded_functions = {}
        self._loading_functions = set()
        self._execution_depth = 0
        self.debug_frame = None  # set by the debugger while paused
        self._console_source = []
        self._compiler = codeop.CommandCompiler()

    def _absolute(self, path):
        path = Path(path).expanduser()
        if not path.is_absolute():
            path = self.cwd / path
        return path.resolve()

    def _directory(self, path):
        directory = self._absolute(path)
        if not directory.is_dir():
            raise NotADirectoryError(f"Directory does not exist: {directory}")
        return directory

    @contextmanager
    def _execution(self):
        previous = Path.cwd()
        directory = self.cwd
        os.chdir(self.cwd)
        self._execution_depth += 1
        try:
            with using_random_stream(self._random_stream):
                yield
        finally:
            self._execution_depth -= 1
            # A cd in the debug console also applies to the paused script.
            os.chdir(self.cwd if self._execution_depth and self.cwd != directory else previous)

    def execute(self, source, filename="<script>"):
        """Execute Python source and retain changes to the workspace."""
        code = compile(source, filename, "exec", dont_inherit=True)
        previous_file = self.namespace.get("__file__", _MISSING)
        self.namespace["__file__"] = filename
        try:
            with self._execution():
                exec(code, self.namespace)
        finally:
            if previous_file is _MISSING:
                self.namespace.pop("__file__", None)
            else:
                self.namespace["__file__"] = previous_file

    def run(self, filename):
        file = self._absolute(filename)
        self.execute(file.read_bytes(), str(file))

    def reset_console(self):
        self._console_source.clear()

    def _compile_console(self, source):
        try:
            return self._compiler(source, "<console>", "single")
        except SyntaxError:
            if "\n" not in source:
                raise
        return self._compile_paste(source)

    def _compile_paste(self, source):
        # Interactive compilation accepts one statement. Pasted text can contain
        # several, and each expression should still use the display hook.
        code = self._compiler(source, "<console>", "exec")
        if code is None:
            return None
        flags = code.co_flags & FUTURE_FLAGS
        body = compile(source, "<console>", "exec", flags | ast.PyCF_ONLY_AST, dont_inherit=True)
        return compile(ast.Interactive(body=body.body), "<console>", "single", flags, dont_inherit=True)

    def console(self, source):
        """Run a console submission. Return True if it needs another line."""
        if not isinstance(source, str):
            raise TypeError("Console source must be text")
        self._console_source.append(source)
        pending = "\n".join(self._console_source)
        try:
            code = self._compile_console(pending)
        except BaseException:
            self.reset_console()
            raise
        if code is None:
            return True
        self.reset_console()
        with self._execution():
            if self._scope() is self.namespace:
                exec(code, self.namespace)
            else:
                self._execute_in_frame(code)
        return False

    def _scope(self):
        """The variables in view: those of the paused frame while debugging, else the workspace."""
        return self.namespace if self.debug_frame is None else self.debug_frame.f_locals

    def _execute_in_frame(self, code):
        # One merged namespace lets comprehensions and lambdas typed at the prompt see the locals.
        base = self.debug_frame.f_globals
        scope = self._scope()
        merged = _Namespace(self, base.get("__name__", "__main__")) if isinstance(base, _Namespace) else {}
        merged.update(base)
        local_names = set(scope.keys())
        merged.update(scope.items())
        before = dict(merged)
        try:
            exec(code, merged)
        finally:
            for name, value in merged.items():
                if not name.startswith("__") and (name not in before or before[name] is not value):
                    scope[name] = value
            for name in (local_names & before.keys()) - merged.keys():
                self._remove(scope, name)

    @staticmethod
    def _remove(scope, name):
        try:
            scope.pop(name, None)
        except (TypeError, ValueError):
            raise ValueError(f"The local variable {name!r} of a function cannot be removed while debugging") from None

    def user_variables(self):
        return {name: value for name, value in self._scope().items()
                if isinstance(name, str) and name.isidentifier() and not name.startswith("__")}

    def snapshot(self):
        return {
            "cwd": str(self.cwd),
            "paths": [str(directory) for directory in self.search_paths],
            "variables": [workspace.variable_info(name, value)
                          for name, value in sorted(self.user_variables().items())
                          # Functions are not data; lambdas are kept as function handles.
                          if not inspect.isroutine(value) or value.__name__ == "<lambda>"],
            "figures": self.plots.list_figures(),
        }

    def inspect(self, name, row, column, rows, columns):
        return workspace.inspect_cells(self._variable(name), row, column, rows, columns)

    def peek(self, name):
        """Short description of a variable for the editor's mouse-over; never loads or calls anything."""
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("__"):
            return {"found": False}
        scope = self._scope()
        if name not in scope:
            scope = {} if self.debug_frame is None else self.debug_frame.f_globals
        if name not in scope:
            return {"found": False}
        value = scope[name]
        if inspect.ismodule(value) or inspect.isclass(value) or inspect.isroutine(value):
            return {"found": False}
        try:
            info = workspace.variable_info(name, value)
            text = _short_text(value)
        except Exception as error:  # a user-defined __repr__ may fail
            return {"found": True, "name": name, "type": type(value).__name__, "shape": [],
                    "text": f"<{type(error).__name__} while formatting>"}
        return {"found": True, "name": name, "type": info["type"], "shape": info["shape"], "text": text}

    def edit(self, name, row, column, value):
        self._scope()[name] = workspace.edit_cell(self._variable(name), row, column, value)

    def _variable(self, name):
        scope = self._scope()
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("__") or name not in scope:
            raise KeyError(f"Workspace has no variable named {name!r}")
        return scope[name]

    def clear(self, *names):
        """Remove the named workspace variables or clear the entire workspace.

        Example: clear('samples')
        """
        names = names or tuple(self.user_variables())
        for name in names:
            if not isinstance(name, str):
                raise TypeError("Variable names must be strings")
        for name in names:
            if not name.startswith("__"):
                self._remove(self._scope(), name)

    def pwd(self):
        """Return the active directory.

        Example: pwd()
        """
        return str(self.cwd)

    def cd(self, path):
        """Change the active directory.

        Example: cd('analysis')
        """
        directory = self._directory(path)
        if self._execution_depth:
            os.chdir(directory)
        self.cwd = directory

    def set_paths(self, paths):
        directories = [self._directory(directory) for directory in paths]
        self.search_paths = list(dict.fromkeys(directories))

    def addpath(self, *paths, first=False):
        """Add directories to the end of the search path. Use first=True to prepend.

        Example: addpath('helpers', first=True)
        """
        existing = self.search_paths
        self.set_paths([*paths, *existing] if first else [*existing, *paths])

    def rmpath(self, *paths):
        """Remove explicit directories from the search path.

        Example: rmpath('helpers')
        """
        removed = {self._absolute(path) for path in paths}
        self.search_paths = [directory for directory in self.search_paths if directory not in removed]

    def path(self, *paths):
        """List or replace the explicit directories in search order.

        Example: path('shared', 'utilities')
        """
        if paths:
            self.set_paths(paths)
        return [str(directory) for directory in self.search_paths]

    def genpath(self, path):
        """List a directory and its nested directories for explicit inclusion.

        Example: addpath(*genpath('helpers'))
        """
        paths = []
        for root, directories, _ in os.walk(self._directory(path)):
            directories.sort()
            paths.append(root)
        return paths

    def _find_source(self, name):
        if not name.isidentifier() or name.startswith("__"):
            return None
        for directory in (self.cwd, *self.search_paths):
            candidate = directory / f"{name}.py"
            if candidate.is_file():
                return candidate.resolve()
        return None

    def which(self, name):
        """Find the source of a wrapper, Python builtin or file-based function.

        Example: which('linsolve')
        """
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("__"):
            return None
        if name in self._scope() or name in self.namespace:
            return f"Workspace: {name}"
        if name in self.functions:
            return f"PyKalkyl wrapper: {name}"
        if name in builtins.__dict__:
            return f"Python builtin: {name}"
        source = self._find_source(name)
        return str(source) if source is not None else None

    def resolve_function(self, name):
        source = self._find_source(name)
        if source is None:
            return None
        stat = source.stat()
        revision = stat.st_mtime_ns, stat.st_size
        key = source, name
        cached = self._loaded_functions.get(key)
        if cached is not None and cached[0] == revision:
            return cached[1]
        if key in self._loading_functions:
            raise ImportError(f"Circular function load: {source}")
        self._loading_functions.add(key)
        try:
            scope = _Namespace(self, name)
            scope["__file__"] = str(source)
            code = compile(source.read_bytes(), str(source), "exec", dont_inherit=True)
            exec(code, scope)
            function = scope.get(name)
            if not callable(function):
                raise ImportError(f"{source} must define a callable named {name!r}")
            self._loaded_functions[key] = revision, function
            return function
        finally:
            self._loading_functions.remove(key)

    def syms(self, *names):
        """Create symbolic variables and store each in the workspace under its own name.

        Example: x, y = syms('x y')
        """
        from .symbolic_m33 import sym

        parts = [part for name in names for part in str(name).split()]
        if not parts or not all(part.isidentifier() for part in parts):
            raise ValueError("Supply valid variable names, for example syms('x y')")
        symbols = tuple(sym(part) for part in parts)
        for part, symbol in zip(parts, symbols):
            self._scope()[part] = symbol
        return symbols[0] if len(symbols) == 1 else symbols

    def save(self, path, *names):
        """Save all or selected variables to a .pkworkspace file.

        Example: save('analysis.pkworkspace', 'samples')
        """
        variables = self.user_variables()
        if names:
            variables = {name: variables[name] for name in names}
        return workspace.save_workspace(self._absolute(path), variables)

    def load(self, path):
        """Load and merge variables from a .pkworkspace file.

        Example: load('analysis.pkworkspace')
        """
        self._scope().update(workspace.load_workspace(self._absolute(path)))

    def savemat(self, path, *names):
        """Export all or selected dense numeric and logical variables to a Level 5 MAT file.

        Example: savemat('analysis.mat', 'samples')
        """
        from .matfiles import save_mat

        variables = self.user_variables()
        if names:
            variables = {name: self._variable(name) for name in names}
        save_mat(self._absolute(path), variables)

    def loadmat(self, path, *names):
        """Import all or selected dense numeric and logical variables from a Level 5 MAT file.

        Example: loadmat('analysis.mat', 'samples')
        """
        from .matfiles import load_mat

        self._scope().update(load_mat(self._absolute(path), names))

    def help(self, query=""):
        """Search the PyKalkyl function handbook.

        Example: help('linspace')
        """
        print(format_help(catalog.help_entries(query, self)))


def _short_text(value):
    """At most 20 lines describing a value, without formatting large containers in full."""
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.ndarray):
        text = numpy.array2string(value, threshold=60, edgeitems=3, max_line_width=90, separator=", ")
    elif isinstance(value, (str, bytes, int, list, tuple, dict, set, frozenset)):
        short = reprlib.Repr()
        short.maxstring = short.maxother = short.maxlong = 400
        short.maxlist = short.maxtuple = short.maxdict = short.maxset = short.maxfrozenset = 20
        text = short.repr(value)
    else:
        text = repr(value)
    lines = text[:2000].splitlines() or [""]
    if len(lines) > 20 or len(text) > 2000:
        lines = lines[:20] + ["…"]
    return "\n".join(lines).encode("utf-8", "backslashreplace").decode("utf-8")


def format_help(entries):
    if not entries:
        return "No matching PyKalkyl functions."
    return "\n\n".join(f"{entry['signature']}\n{entry['description']}\n  {entry['example']}" for entry in entries)
