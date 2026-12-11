"""Scripts that are documents: shared file format of Optimizer Studio and Network Lab.

A definition script holds three parts:

* a generated block between ``# >>> pykalkyl-<tag>:`` and ``# <<< pykalkyl-<tag>``
  that the tool replaces on every save,
* free user code around it, which the tool keeps,
* a commented JSON block at the end of the file between
  ``# >>> pykalkyl-<tag>-spec`` and ``# <<< pykalkyl-<tag>-spec`` with the tool's
  specification and a checksum of the generated block.

The tool reopens a script from the JSON block; a changed checksum means the
generated block was edited by hand and will be replaced.
"""

import hashlib
import json
import math
from pathlib import Path


class StudioScriptError(ValueError):
    """The script or the specification cannot be processed; the file stays unchanged."""

    def __init__(self, message, line=None, path=None):
        where = []
        if path:
            where.append(str(path))
        if line is not None:
            where.append(f"line {line}")
        super().__init__(f"{', '.join(where)}: {message}" if where else message)
        self.message = message
        self.line = line
        self.path = path


USER_MARKER = "# --- Your code below is kept when the tool saves this file again ---"


def json_safe(value):
    """Convert NumPy values to JSON types; non-finite numbers become None."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - NumPy is a hard dependency
        np = None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if np is not None:
        if isinstance(value, np.ndarray):
            return json_safe(value.tolist())
        if isinstance(value, np.generic):
            return json_safe(value.item())
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, complex):
        return json_safe([value.real, value.imag])
    return str(value)


def checksum(lines):
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


class ScriptFormat:
    """Markers and block handling for one tool (`tag` is e.g. "optim" or "net")."""

    def __init__(self, tag, kind, version=1):
        self.tag = tag
        self.kind = kind
        self.version = version
        self.begin = f"# >>> pykalkyl-{tag}: generated code, edits inside this block are replaced"
        self.end = f"# <<< pykalkyl-{tag}"
        self.spec_begin = f"# >>> pykalkyl-{tag}-spec: tool data, do not edit"
        self.spec_end = f"# <<< pykalkyl-{tag}-spec"
        self._begin_prefix = f"# >>> pykalkyl-{tag}:"
        self._spec_prefix = f"# >>> pykalkyl-{tag}-spec"

    # Recognition and parsing

    def is_script(self, source):
        return any(line.startswith(self._spec_prefix) for line in source.splitlines())

    def _find_spec(self, lines):
        starts = [index for index, line in enumerate(lines) if line.startswith(self._spec_prefix)]
        if not starts:
            raise StudioScriptError("The script has no tool data block")
        if len(starts) > 1:
            raise StudioScriptError("The script contains more than one tool data block", starts[1] + 1)
        start = starts[0]
        for end in range(start + 1, len(lines)):
            if lines[end].strip() == self.spec_end:
                return start, end
            if not lines[end].startswith("#"):
                break
        raise StudioScriptError("The tool data block is not closed", start + 1)

    def _find_region(self, lines):
        starts = [index for index, line in enumerate(lines) if line.strip().startswith(self._begin_prefix)]
        ends = [index for index, line in enumerate(lines) if line.strip() == self.end]
        if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
            line = (starts[1:] or ends[1:] or starts or ends or [None])[0]
            raise StudioScriptError("The generated block markers are missing or duplicated",
                                    None if line is None else line + 1)
        return starts[0], ends[0]

    def parse(self, source):
        """Return {spec, warnings} for a definition script."""
        if not isinstance(source, str):
            raise StudioScriptError("The script source must be text")
        lines = source.splitlines()
        start, end = self._find_spec(lines)
        body = "\n".join(line[2:] if line.startswith("# ") else line[1:] for line in lines[start + 1:end])
        try:
            data = json.loads(body)
        except json.JSONDecodeError as error:
            raise StudioScriptError(f"The tool data block is damaged: {error.msg}",
                                    start + 1 + error.lineno) from None
        if not isinstance(data, dict):
            raise StudioScriptError("The tool data block is damaged", start + 1)
        if data.get("kind") not in (None, self.kind):
            raise StudioScriptError(f"The tool data block belongs to {data.get('kind')!r}, not {self.kind!r}",
                                    start + 1)
        stored = data.pop("checksum", None)
        warnings = []
        try:
            region_start, region_end = self._find_region(lines)
        except StudioScriptError as error:
            warnings.append(error.args[0])
        else:
            if stored is not None and stored != checksum(lines[region_start + 1:region_end]):
                warnings.append("The generated block was edited by hand; the tool will replace these edits")
        return {"spec": data, "warnings": warnings}

    # Writing

    def _spec_lines(self, spec, digest):
        data = {"kind": self.kind, "version": self.version, **{k: v for k, v in spec.items()
                                                               if k not in ("kind", "version", "checksum")}}
        data["checksum"] = digest
        text = json.dumps(json_safe(data), indent=1, ensure_ascii=False)
        return [self.spec_begin] + [f"# {line}" for line in text.splitlines()] + [self.spec_end]

    def compose(self, header, region, spec, user=None):
        """New script: `header` lines, the generated `region`, user code, the data block."""
        user_lines = list(user) if user is not None else [USER_MARKER, ""]
        lines = list(header) + [self.begin] + list(region) + [self.end, ""] + user_lines + [""]
        lines += self._spec_lines(spec, checksum(list(region)))
        text = "\n".join(lines) + "\n"
        _compile(text)
        return text

    def update(self, source, header, region, spec):
        """Replace the generated block and the data block of `source`, keeping user code.

        Returns {source, warnings}. A script without markers gets a fresh layout.
        """
        if source is None or not source.strip() or not self.is_script(source):
            return {"source": self.compose(header, region, spec), "warnings": []}
        previous = self.parse(source)
        warnings = list(previous["warnings"])
        lines = source.splitlines()
        spec_start, spec_end = self._find_spec(lines)
        try:
            region_start, region_end = self._find_region(lines)
        except StudioScriptError:
            # Markers lost: keep the user's text and append a new generated block before the data.
            keep = lines[:spec_start]
            new_lines = keep + [self.begin] + list(region) + [self.end, ""]
            new_lines += self._spec_lines(spec, checksum(list(region))) + lines[spec_end + 1:]
        else:
            if not region_end < spec_start:
                raise StudioScriptError("The tool data block must follow the generated block", spec_start + 1)
            new_lines = (lines[:region_start + 1] + list(region) + lines[region_end:spec_start]
                         + self._spec_lines(spec, checksum(list(region))) + lines[spec_end + 1:])
        text = "\n".join(new_lines) + "\n"
        _compile(text)
        return {"source": text, "warnings": warnings}


def _compile(text):
    try:
        compile(text, "<studio>", "exec", dont_inherit=True)
    except SyntaxError as error:
        raise StudioScriptError(f"The generated script would not compile ({error.msg})", error.lineno) from None


# Data files next to the scripts

def save_arrays(path, mapping):
    """Write a dict of arrays to an .npz file (no pickled objects)."""
    import numpy as np

    arrays = {}
    for name, value in mapping.items():
        array = np.asarray(value)
        if array.dtype == object:
            try:
                array = array.astype(str)
            except (TypeError, ValueError):
                raise StudioScriptError(f"Variable {name!r} cannot be stored as a plain array") from None
        arrays[str(name)] = array
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)
    return str(path)


def load_arrays(path):
    """Read an .npz file written by `save_arrays` as a dict of arrays."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def sibling(script, suffix):
    """Path next to `script` that replaces its role suffix, e.g. decay_problem.py -> decay_data.npz."""
    script = Path(script)
    stem = script.stem
    for role in ("_problem", "_run", "_validate", "_net", "_train"):
        if stem.endswith(role):
            stem = stem[: -len(role)]
            break
    return script.with_name(f"{stem}{suffix}")
