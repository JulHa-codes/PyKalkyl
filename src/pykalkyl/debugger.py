"""Trace user source during a desktop debug session."""

import site
import sys
import sysconfig
from contextlib import contextmanager
from pathlib import Path

from .session import _Namespace


class DebugStopped(BaseException):
    """Unwind user code when the debugger stops the script."""


class Debugger:
    actions = ("step_in", "step_over", "continue", "stop")

    def __init__(self, session, filename, breakpoints, stop_on_entry, on_pause):
        self.session = session
        self.filename = filename
        self.on_pause = on_pause
        self.breakpoints = self._breakpoints(breakpoints)
        self.action = "step_in" if stop_on_entry else "continue"
        self.anchor = None
        self.command = None
        self.paused = False
        self._sources = {}
        self._native_depth = 0
        self._monitor_id = None
        self._monitored_code = None
        self._script_directory = Path(filename).resolve().parent if Path(filename).is_absolute() else session.cwd
        self._library_roots = {Path(__file__).resolve().parent}
        for location in ("stdlib", "platstdlib", "purelib", "platlib"):
            self._library_roots.add(Path(sysconfig.get_path(location)).resolve())
        user_site = site.getusersitepackages()
        if user_site:
            self._library_roots.add(Path(user_site).resolve())

    def _source_key(self, filename):
        if filename.startswith("<") and filename.endswith(">"):
            return filename
        return str(self.session._absolute(filename))

    def _breakpoints(self, breakpoints):
        result = {}
        if type(breakpoints) is not dict:
            raise ValueError("Breakpoints must be an object mapping filenames to line numbers")
        for filename, lines in breakpoints.items():
            if type(filename) is not str or type(lines) is not list or any(
                type(line) is not int or line < 1 for line in lines
            ):
                raise ValueError("Breakpoints must use positive, one-based line numbers")
            result.setdefault(self._source_key(filename), set()).update(lines)
        return result

    def resume(self, action, breakpoints):
        if not self.paused or self.command is not None:
            raise ValueError("The debugger is not paused")
        if action not in self.actions:
            raise ValueError(f"Unknown debugger action: {action!r}")
        self.command = action, self._breakpoints(breakpoints)

    def set_breakpoints(self, breakpoints):
        """Replace the breakpoints while the script runs (for example while an app window is open)."""
        self.breakpoints = self._breakpoints(breakpoints)

    @contextmanager
    def suspended(self):
        """Do not trace code run by requests handled while the script itself keeps running."""
        previous = sys.gettrace()
        sys.settrace(None)
        try:
            yield
        finally:
            sys.settrace(previous)

    def run(self, source):
        original_trace = sys.gettrace()
        original_profile = sys.getprofile()
        monitor = sys.monitoring
        events = monitor.events
        try:
            available = next((i for i in range(6) if monitor.get_tool(i) is None), None)
            if available is not None:
                monitor.use_tool_id(available, "PyKalkyl")
                self._monitor_id = available
                monitor.register_callback(available, events.CALL, self._call_type)
                monitor.register_callback(available, events.C_RETURN, self._return_type)
                monitor.register_callback(available, events.C_RAISE, self._return_type)
            sys.setprofile(self._profile)
            sys.settrace(self._trace)
            self.session.execute(source, self.filename)
        except DebugStopped:
            return True
        finally:
            sys.settrace(original_trace)
            sys.setprofile(original_profile)
            self._set_anchor(None)
            if self._monitor_id is not None:
                for event in (events.CALL, events.C_RETURN, events.C_RAISE):
                    monitor.register_callback(self._monitor_id, event, None)
                monitor.free_tool_id(self._monitor_id)
                self._monitor_id = None
        return False

    def _user_filename(self, frame):
        filename = frame.f_code.co_filename
        if filename not in self._sources:
            if filename.startswith("<") and filename.endswith(">"):
                self._sources[filename] = filename, None
            else:
                path = Path(filename).resolve()
                self._sources[filename] = str(path), path
        key, path = self._sources[filename]
        namespace = frame.f_globals
        if isinstance(namespace, _Namespace) and namespace.session is self.session:
            return key
        if path is not None and any(path.is_relative_to(root) for root in self._library_roots):
            return None
        if path is not None and path.suffix == ".py" and (
            key in self.breakpoints or path.is_relative_to(self.session.cwd)
            or any(path.is_relative_to(root) for root in self.session.search_paths)
            or path.is_relative_to(self._script_directory)
            # Folders the user appended to sys.path to import their own modules.
            or any(path.is_relative_to(Path(entry).resolve()) for entry in sys.path
                   if entry and entry not in self.session.startup_path)
        ):
            return key
        return None

    def _profile(self, frame, event, arg):
        # Native calls can invoke user callbacks without leaving a Python frame
        # between the call site and the callback (for example sorted(key=...)).
        if self.action != "step_in" or frame is not self.anchor:
            return
        if event == "c_call":
            self._native_depth += 1
        elif event in ("c_return", "c_exception") and self._native_depth:
            self._native_depth -= 1

    def _set_anchor(self, frame):
        self.anchor = frame
        self._native_depth = 0
        code = frame.f_code if frame is not None and self.action == "step_in" else None
        if self._monitor_id is None or code is self._monitored_code:
            return
        if self._monitored_code is not None:
            sys.monitoring.set_local_events(self._monitor_id, self._monitored_code, 0)
        if code is not None:
            sys.monitoring.set_local_events(self._monitor_id, code, sys.monitoring.events.CALL)
        self._monitored_code = code

    def _call_type(self, code, offset, function, first_argument):
        # The profile hook omits C type calls such as list(map(callback, data)).
        if (sys._getframe(1) is self.anchor and isinstance(function, type)
                and type.__getattribute__(function, "__module__") == "builtins"):
            self._native_depth += 1

    def _return_type(self, code, offset, function, first_argument):
        if (self._native_depth and sys._getframe(1) is self.anchor and isinstance(function, type)
                and type.__getattribute__(function, "__module__") == "builtins"):
            self._native_depth -= 1

    def _can_step(self, frame):
        if self.action == "continue":
            return False
        if self.anchor is None:
            return frame.f_code.co_filename == self.filename and frame.f_globals is self.session.namespace
        caller = self.anchor
        while caller is not None:
            if caller is frame:
                return True
            caller = caller.f_back
        if self.action != "step_in" or self._native_depth:
            return False
        caller = frame.f_back
        while caller is not None:
            if caller is self.anchor:
                return True
            # Import machinery may sit between a script and a user module.
            if self._user_filename(caller) is None and not caller.f_code.co_filename.startswith("<frozen importlib."):
                return False
            caller = caller.f_back
        return False

    def _trace(self, frame, event, arg):
        if event == "return" and frame is self.anchor and self.action != "continue":
            # Continue stepping in the caller, so that a further call on the same line can be entered.
            caller = frame.f_back
            if caller is not None and self._user_filename(caller) is not None:
                self._set_anchor(caller)
        if event not in ("call", "line"):
            return self._trace
        filename = self._user_filename(frame)
        if filename is None:
            return None
        line = frame.f_lineno
        if event == "line" and (line in self.breakpoints.get(filename, ()) or self._can_step(frame)):
            location = {"filename": filename, "line": line, "function": frame.f_code.co_name}
            self.command = None
            self.paused = True
            # The workspace and the console show the paused frame.
            self.session.debug_frame = frame
            try:
                self.on_pause(location)
                if self.command is None:
                    raise DebugStopped
                self.action, self.breakpoints = self.command
                if self.action == "stop":
                    raise DebugStopped
                self._set_anchor(frame if self.action != "continue" else None)
            finally:
                self.command = None
                self.paused = False
                self.session.debug_frame = None
        return self._trace
