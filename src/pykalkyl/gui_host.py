"""Run tkinter windows inside the desktop session.

Scripts from the GUI builder end with ``app.run()``, which calls `run_app`.
Outside the desktop worker this is plain ``mainloop()``. Inside the worker the
window shares the session: callbacks see the workspace, ``print`` reaches the
console, the console and workspace browser stay usable while the window is
open, and breakpoints in callbacks pause the debugger.
"""

import sys
import time

_host = None

# A workspace refresh is sent at most this often while callbacks run.
REFRESH_INTERVAL = 0.2
POLL_INTERVAL = 0.01


def install(host):
    """Register the worker's host (or None); used by the desktop worker only."""
    global _host
    _host = host


def current():
    return _host


def run_app(root):
    """Show `root` until it is closed."""
    host = _host
    if host is None:
        root.mainloop()
        return
    host.run(root)


class AppHost:
    """Interleaves Tk events with worker requests while an app window is open.

    `poll(timeout)` handles at most one pending worker request and returns
    False when the desktop has disconnected. `send_event(frame)` writes an
    event frame.
    """

    def __init__(self, worker, poll, send_event):
        self.worker = worker
        self._poll = poll
        self._send_event = send_event
        self.root = None
        self.calls = 0
        self._stop_requested = False

    @property
    def running(self):
        return self.root is not None

    def stop(self):
        """Close the running window (request `app_stop`)."""
        if self.root is None:
            raise ValueError("No app is running")
        self._stop_requested = True

    def _event(self, name, **fields):
        sys.stdout.flush()
        sys.stderr.flush()
        from .worker import PROTOCOL_VERSION

        self._send_event({"v": PROTOCOL_VERSION, "event": name, **fields})

    def run(self, root):
        import tkinter
        import _tkinter

        from .debugger import DebugStopped

        if self.root is not None:
            raise RuntimeError("Another app window is already running in this session")
        stopped = []
        original_report = root.report_callback_exception

        def report(exc, value, traceback):
            # A debugger stop inside a callback must end the app, not just print.
            if isinstance(value, DebugStopped):
                stopped.append(value)
                return
            original_report(exc, value, traceback)

        original_call = tkinter.CallWrapper.__call__
        host = self

        def counted(wrapper, *args):
            host.calls += 1
            return original_call(wrapper, *args)

        root.report_callback_exception = report
        tkinter.CallWrapper.__call__ = counted
        self.root = root
        self._stop_requested = False
        self.calls = 0
        _activation_policy(0)
        try:
            title = str(root.title())
        except tkinter.TclError:
            title = ""
        self._event("app_running", title=title)
        _settle(root)
        _bring_to_front(root)
        seen_calls = 0
        last_refresh = 0.0
        dirty = False
        try:
            while not self._stop_requested and not stopped:
                try:
                    if not root.winfo_exists():
                        break
                except tkinter.TclError:
                    break
                handled = 0
                while handled < 500 and root.tk.dooneevent(_tkinter.DONT_WAIT):
                    handled += 1
                if self.calls != seen_calls:
                    seen_calls = self.calls
                    dirty = True
                    sys.stdout.flush()
                    sys.stderr.flush()
                now = time.monotonic()
                if dirty and now - last_refresh >= REFRESH_INTERVAL:
                    dirty = False
                    last_refresh = now
                    self._event("workspace_changed")
                if not self._poll(0 if handled else POLL_INTERVAL):
                    break
        finally:
            tkinter.CallWrapper.__call__ = original_call
            self.root = None
            _settle(root)
            try:
                root.destroy()
            except tkinter.TclError:
                pass
            _activation_policy(1)
            self._event("app_closed")
        if stopped:
            raise stopped[0]


def _settle(root):
    # Tk 9 on macOS can crash when a later root is created after the first one
    # was destroyed before it finished processing its startup events.
    try:
        root.update_idletasks()
    except Exception:
        pass


def _bring_to_front(root):
    try:
        root.lift()
        root.attributes("-topmost", True)
        root.after(400, lambda: _safe(lambda: root.attributes("-topmost", False)))
        root.focus_force()
    except Exception:
        pass


def _safe(action):
    try:
        action()
    except Exception:
        pass


def _activation_policy(policy):
    """macOS: show the worker in the Dock while a window is open (0) and hide it afterwards (1)."""
    if sys.platform != "darwin":
        return
    try:
        import ctypes
        import ctypes.util

        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        send = objc.objc_msgSend
        send.restype = ctypes.c_void_p
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        app = send(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
        if not app:
            return
        set_policy = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(
            ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value)
        set_policy(app, objc.sel_registerName(b"setActivationPolicy:"), policy)
        if policy == 0:
            activate = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(
                ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value)
            activate(app, objc.sel_registerName(b"activateIgnoringOtherApps:"), True)
    except Exception:
        pass
