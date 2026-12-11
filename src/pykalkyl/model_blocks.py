"""Block library of version 2 block diagrams: specifications, parameter grammar and port counts."""

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = ["LIBRARY", "BlockSpec", "ModelError", "WorkspaceRef", "make_spec", "parse_complex", "parse_matrix",
           "parse_scalar", "port_counts", "resolve_params", "workspace_reference"]


class ModelError(ValueError):
    """A model could not be parsed, validated, or compiled."""


# Parameter kinds. A tuple of strings instead of a kind lists the accepted text choices.
# NUMERIC accepts a scalar (resolved to float) or a non-empty vector/matrix literal (resolved to row tuples).
# EXPRESSION is free text (stripped, non-empty) checked by the block's validator (``BlockDef.validators``).
# COMPLEX_VECTOR (M31) is a VECTOR whose elements may be complex (``-1+2i``, ``3j``, ``i``; no spaces inside an
# element); it resolves to a tuple of float (real elements) and complex (non-zero imaginary part) values.
# VARIABLE is empty or the name of a workspace variable (``u`` or ``data.signal``), resolved by
# ``model_workspace`` before a run (VariableSource ``variable``).
NUMBER, VECTOR, MATRIX, COUNT, PORT, NAME, SIGNS, OPS, NUMERIC, EXPRESSION, COMPLEX_VECTOR, VARIABLE = (
    "number", "vector", "matrix", "count", "port", "name", "signs", "ops", "numeric", "expression", "complex_vector",
    "variable",
)

# Numeric parameter kinds whose text may name a workspace variable instead of a literal (``gain = K``).
REFERENCE_KINDS = (NUMBER, VECTOR, MATRIX, NUMERIC, COMPLEX_VECTOR)

# Default sample-time classes: constant, continuous, discrete (fixed_step) or inherited.
CONSTANT, CONTINUOUS, DISCRETE, INHERITED = "constant", "continuous", "discrete", "inherited"


@dataclass(frozen=True)
class BlockSpec:
    type: str
    category: str
    params: tuple[tuple[str, str], ...]
    inputs: int
    outputs: int
    param_types: tuple[str | tuple[str, ...], ...] = ()
    sample: str = INHERITED
    description: str = ""


def make_spec(kind, category, inputs, outputs, sample, description, *params) -> BlockSpec:
    """Build a BlockSpec; each param is ``(name, default_text, param_type)``."""
    return BlockSpec(kind, category, tuple((name, default) for name, default, _ in params), inputs, outputs,
                     tuple(param_type for _, _, param_type in params), sample, description)


# The library is filled by ``model_registry.register`` (core blocks in ``model_library_core``, further
# blocks in ``model_library_ext``); the registry is imported at the end of this module so that importing
# ``model_blocks`` alone always yields the complete library.
LIBRARY: dict[str, BlockSpec] = {}

# Variable port counts: block type -> f(resolved params) -> (inputs, outputs). Filled by the registry.
PORT_RULES: dict = {}

# EXPRESSION validators: (block type, param name) -> f(text) raising ValueError. Filled by the registry.
VALIDATORS: dict = {}

_WHITESPACE = " \t\n\r"
_DECIMAL = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_SCALAR = re.compile(rf"([+-]?)({_DECIMAL}|inf|Inf|eps|pi)")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_REFERENCE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


@dataclass(frozen=True)
class WorkspaceRef:
    """Placeholder for a numeric parameter that names a workspace variable (draft validation only)."""

    name: str


def workspace_reference(param_type, text) -> str | None:
    """Return the workspace variable named by a numeric parameter text (``K``, ``p.Kp``), else None.

    Literal constants such as ``pi``, ``inf`` and ``eps`` stay literals.
    """
    if param_type not in REFERENCE_KINDS or not isinstance(text, str):
        return None
    stripped = text.strip(_WHITESPACE)
    if not _REFERENCE.fullmatch(stripped):
        return None
    try:
        _parse(param_type, stripped)
    except ValueError:
        return stripped
    return None
_NAMED = {"inf": math.inf, "Inf": math.inf, "eps": 2.0 ** -52, "pi": math.pi}
_MAX_COUNT = 1000


def parse_scalar(text: str) -> float:
    """Parse a v1 decimal or one of inf, eps, pi with an optional sign."""
    match = _SCALAR.fullmatch(text.strip(_WHITESPACE))
    if not match:
        raise ValueError(f"expected a number, got {text!r}")
    sign, body = match.groups()
    value = _NAMED[body] if body in _NAMED else float(body)
    if body not in _NAMED and not math.isfinite(value):
        raise ValueError(f"number {text!r} overflows")
    return -value if sign == "-" else value


_COMPLEX = re.compile(rf"([+-]?(?:{_DECIMAL}|inf|Inf|eps|pi))?(?:([+-]?)((?:{_DECIMAL}|inf|Inf|eps|pi)?)[ij])?")


def parse_complex(text: str) -> float | complex:
    """Parse a real or complex scalar such as ``-1+2i``, ``2.5j``, ``-i`` (float when the imaginary part is 0)."""
    stripped = text.strip(_WHITESPACE)
    match = _COMPLEX.fullmatch(stripped)
    if not stripped or not match or (match.group(1) is None and not stripped.endswith(("i", "j"))):
        raise ValueError(f"expected a real or complex number, got {text!r}")
    real = parse_scalar(match.group(1)) if match.group(1) else 0.0
    if not stripped.endswith(("i", "j")):
        return real
    sign, magnitude = match.group(2), match.group(3)
    if match.group(1) and not sign:  # pure imaginary such as 2.5j (the regex takes 2.5 as the real part)
        if magnitude:
            raise ValueError(f"expected a real or complex number, got {text!r}")
        return complex(0.0, real) if real != 0 else 0.0
    imaginary = parse_scalar(magnitude) if magnitude else 1.0
    imaginary = -imaginary if sign == "-" else imaginary
    return complex(real, imaginary) if imaginary != 0 else real


def parse_matrix(text: str) -> tuple[tuple[float, ...], ...]:
    """Parse a scalar or matrix literal such as [1 2; 3 4] into rows."""
    text = text.strip(_WHITESPACE)
    if not (text.startswith("[") and text.endswith("]")):
        return ((parse_scalar(text),),)
    inner = text[1:-1].strip(_WHITESPACE)
    if not inner:
        return ()
    rows = []
    for row in inner.split(";"):
        row = row.strip(_WHITESPACE)
        elements = re.split(r"\s*,\s*|\s+", row) if row else [""]
        if "" in elements:
            raise ValueError(f"empty element in {text!r}")
        rows.append(tuple(parse_scalar(element) for element in elements))
    if len({len(row) for row in rows}) != 1:
        raise ValueError(f"rows of {text!r} differ in length")
    return tuple(rows)


def _parse(param_type, text: str):
    if not isinstance(text, str):
        raise ValueError("value must be text")
    stripped = text.strip(_WHITESPACE)
    if isinstance(param_type, tuple):
        if stripped not in param_type:
            raise ValueError(f"expected one of {', '.join(param_type)}, got {text!r}")
        return stripped
    if param_type == NUMBER:
        return parse_scalar(text)
    if param_type == MATRIX:
        return parse_matrix(text)
    if param_type == EXPRESSION:
        if not stripped:
            raise ValueError("expected a non-empty expression")
        return stripped
    if param_type == NUMERIC:
        rows = parse_matrix(text)
        if not rows:
            raise ValueError("expected a scalar, vector or matrix, got []")
        return rows[0][0] if len(rows) == 1 and len(rows[0]) == 1 else rows
    if param_type == COMPLEX_VECTOR:
        if not (stripped.startswith("[") and stripped.endswith("]")):
            return (parse_complex(stripped),)
        inner = stripped[1:-1].strip(_WHITESPACE)
        if not inner:
            return ()
        rows = [row.strip(_WHITESPACE) for row in inner.split(";")]
        if len(rows) > 1 and any(len(re.split(r"\s*,\s*|\s+", row)) > 1 for row in rows):
            raise ValueError(f"expected a vector, got a matrix {text!r}")
        elements = [element for row in rows for element in re.split(r"\s*,\s*|\s+", row)]
        if "" in elements:
            raise ValueError(f"empty element in {text!r}")
        return tuple(parse_complex(element) for element in elements)
    if param_type == VECTOR:
        rows = parse_matrix(text)
        if rows and len(rows) > 1 and len(rows[0]) > 1:
            raise ValueError(f"expected a vector, got a matrix {text!r}")
        return tuple(value for row in rows for value in row)
    if param_type in (COUNT, PORT):
        if param_type == PORT and not stripped:
            return None
        if not re.fullmatch(r"[0-9]+", stripped) or not 1 <= int(stripped) <= _MAX_COUNT:
            raise ValueError(f"expected an integer from 1 to {_MAX_COUNT}, got {text!r}")
        return int(stripped)
    if param_type == VARIABLE:
        if stripped and not _REFERENCE.fullmatch(stripped):
            raise ValueError(f"expected empty text or a workspace variable name, got {text!r}")
        return stripped
    if param_type == NAME:
        if not _IDENTIFIER.fullmatch(stripped):
            raise ValueError(f"expected an identifier, got {text!r}")
        return stripped
    allowed = "+-" if param_type == SIGNS else "*/"
    if not stripped or len(stripped) > _MAX_COUNT or any(char not in allowed for char in stripped):
        raise ValueError(f"expected a non-empty string of {' and '.join(allowed)}, got {text!r}")
    return stripped


def resolve_params(kind: str, params: Mapping[str, str] | Iterable[tuple[str, str]] = (),
                   block: str | None = None, references: bool = False) -> dict:
    """Return every parameter of a block type, parsed from text and completed with defaults.

    A numeric parameter may name a workspace variable (``gain = K``). With ``references`` (draft validation,
    editing) it resolves to a :class:`WorkspaceRef`; otherwise it is an error, because the value has to be
    bound from a workspace first (``model_workspace.bind_workspace``).
    """
    label = f"{kind} block {block!r}" if block is not None else f"{kind} block"
    spec = LIBRARY.get(kind)
    if spec is None:
        raise ModelError(f"Unknown block type {kind!r}" + (f" for block {block!r}" if block is not None else ""))
    items = list(params.items()) if isinstance(params, Mapping) else list(params)
    types = dict(zip((name for name, _ in spec.params), spec.param_types))
    given = {}
    for item in items:
        if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
            raise ModelError(f"{label}: parameters must be (name, text) pairs")
        name, text = item
        if name not in types:
            known = ", ".join(types) or "none"
            raise ModelError(f"{label}: unknown parameter {name!r} (known: {known})")
        if name in given:
            raise ModelError(f"{label}: duplicate parameter {name!r}")
        given[name] = text
    resolved = {}
    for name, default in spec.params:
        reference = workspace_reference(types[name], given.get(name, default))
        if reference is not None:
            if references:
                resolved[name] = WorkspaceRef(reference)
                continue
            raise ModelError(f"{label}: parameter {name!r} refers to the workspace variable {reference!r}; run the "
                             "model from a session or the desktop editor so its value can be bound")
        try:
            resolved[name] = _parse(types[name], given.get(name, default))
            check = VALIDATORS.get((kind, name)) if types[name] == EXPRESSION else None
            if check is not None:
                check(resolved[name])
        except ValueError as error:
            raise ModelError(f"{label}: invalid parameter {name!r}: {error}") from None
    return resolved


def port_counts(kind: str, params: Mapping | Iterable[tuple[str, str]] | None = None,
                system=None, chart=None) -> tuple[int, int]:
    """Resolve (inputs, outputs) of a block type; params may be text or already resolved values.

    A Submodel needs its inner ``system`` (an object with a ``blocks`` sequence) instead of params; an
    inner ``EnableInput`` and ``TriggerInput`` each add one input after the data inputs.
    """
    spec = LIBRARY.get(kind)
    if spec is None:
        raise ModelError(f"Unknown block type {kind!r}")
    if kind == "Submodel":
        blocks = getattr(system, "blocks", ())
        inputs = sum(block.kind in ("Input", "EnableInput", "TriggerInput") for block in blocks)
        return inputs, sum(block.kind == "Output" for block in blocks)
    if kind == "StateMachine":  # ports come from the chart's input/output data (M31 §2)
        from .model_chart import chart_ports
        return chart_ports(chart, params)
    rule = PORT_RULES.get(kind)
    if rule is None:
        return spec.inputs, spec.outputs
    values = dict(params.items() if isinstance(params, Mapping) else (params or ()))
    if not all(isinstance(value, str) for value in values.values()):
        resolved = {name: values.get(name, default) for name, default in spec.params}
        resolved = {name: _parse(t, v) if isinstance(v, str) else v
                    for (name, v), t in zip(resolved.items(), spec.param_types)}
    else:
        resolved = resolve_params(kind, values, references=True)
    if any(isinstance(value, WorkspaceRef) for value in resolved.values()):
        try:
            return tuple(rule(resolved))
        except (TypeError, ValueError, AttributeError):
            names = ", ".join(name for name, value in resolved.items() if isinstance(value, WorkspaceRef))
            raise ModelError(f"{kind} block: parameter {names} sets the number of ports and must be a literal "
                             "value, not a workspace variable") from None
    return tuple(rule(resolved))


from . import model_registry  # noqa: E402,F401  (fills LIBRARY and PORT_RULES)
