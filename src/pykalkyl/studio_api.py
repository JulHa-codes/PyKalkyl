"""Session commands that open the desktop tools Optimizer Studio and Network Lab (STUDIO.md).

`StudioRegistry` belongs to one session. The desktop worker sets its
`gui_open` hook; the commands then ask the desktop to open the tool with a
definition script or a specification. Without the desktop app the commands
check their argument and raise a RuntimeError.
"""

import os
from pathlib import Path

_TOOLS = {
    "optimizer": {"label": "Optimizer Studio", "suffix": "_problem.py", "tag": "optim",
                  "kind": "pykalkyl-optimizer"},
    "network": {"label": "Network Lab", "suffix": "_net.py", "tag": "net", "kind": "pykalkyl-network"},
}


class StudioRegistry:
    """Desktop tool commands of one session (`open_optimizer`, `open_network_lab`)."""

    def __init__(self, session=None):
        self._session = session
        # Set by the desktop worker: gui_open(tool, path=None, spec=None) opens the tool window.
        # Without a desktop it stays None and the commands raise a RuntimeError.
        self.gui_open = None

    def commands(self):
        functions = (self.open_optimizer, self.open_network_lab)
        return {function.__name__: function for function in functions}

    def _absolute(self, path):
        if self._session is not None:
            return self._session._absolute(path)
        return Path(path).expanduser().resolve()

    def _target(self, tool, file_or_spec):
        """(path, spec) for the desktop; checks files and specifications first."""
        from .studio_files import ScriptFormat

        info = _TOOLS[tool]
        if file_or_spec is None:
            return None, None
        if isinstance(file_or_spec, dict):
            kind = file_or_spec.get("kind")
            if kind not in (None, info["kind"]):
                raise ValueError(f"The specification belongs to {kind!r}, not to {info['label']}")
            return None, file_or_spec
        if not isinstance(file_or_spec, (str, os.PathLike)):
            raise TypeError(f"Pass the path of a {info['label']} script, a specification dict or nothing")
        text = os.fspath(file_or_spec)
        path = self._absolute(text)
        if not path.exists() and text.isidentifier():
            # A bare name such as "moons" stands for moons_net.py / moons_problem.py.
            candidate = self._absolute(text + info["suffix"])
            if candidate.is_file():
                path = candidate
        if not path.is_file():
            raise FileNotFoundError(f"No {info['label']} script at {path}")
        source = path.read_text(encoding="utf-8")
        if not ScriptFormat(info["tag"], info["kind"]).is_script(source):
            raise ValueError(f"{path.name} is not a {info['label']} definition script")
        return path, None

    def _open(self, tool, file_or_spec):
        path, spec = self._target(tool, file_or_spec)
        if self.gui_open is None:
            raise RuntimeError(f"{_TOOLS[tool]['label']} is a desktop tool and is only available in the PyKalkyl "
                               "desktop app")
        self.gui_open(tool, path=None if path is None else str(path), spec=spec)
        return None if path is None else str(path)

    def open_optimizer(self, file_or_spec=None):
        """Open Optimizer Studio in the desktop app: a new problem, a <name>_problem.py script or a spec dict.

        Relative paths start in the current folder; a bare problem name opens
        <name>_problem.py. Returns the script path (None for a new problem).

        Example: open_optimizer('decay_problem.py')
        """
        return self._open("optimizer", file_or_spec)

    def open_network_lab(self, file_or_spec=None):
        """Open Network Lab in the desktop app: a new network, a <name>_net.py script or a spec dict.

        Relative paths start in the current folder; a bare network name opens
        <name>_net.py. Returns the script path (None for a new network).

        Example: open_network_lab('moons_net.py')
        """
        return self._open("network", file_or_spec)
