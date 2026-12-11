"""Categorical arrays with explicit categories and portable integer codes."""

from math import prod

import numpy as np

from .catalog import _integer
from .cells_m26 import CellArray, _character_text, cellstr
from .structures_m26 import _strings
from .text_chars_m26 import char_text


def _labels(value):
    names = tuple(_strings(value, "Category names"))
    if any(not item or item == "<undefined>" for item in names) or len(set(names)) != len(names):
        raise ValueError("Category names must be nonempty, unique, and defined")
    return names


def _model(codes, labels, ordinal, protected):
    codes = np.asarray(codes, dtype=np.intp)
    return {"type": "categorical", "shape": list(codes.shape), "codes": codes.ravel(),
            "categories": list(labels), "ordinal": ordinal, "protected": protected}


def _category_parts(value):
    if not iscategorical(value) or value.keys() != {"type", "shape", "codes", "categories", "ordinal", "protected"}:
        raise TypeError("Categorical array is required")
    shape, labels = value["shape"], _labels(value["categories"])
    if (not isinstance(shape, (list, tuple)) or len(shape) > 64
            or any(type(size) is not int or size < 0 for size in shape)):
        raise ValueError("Invalid categorical shape")
    raw = np.asarray(value["codes"])
    if (raw.ndim != 1 or prod(shape) != len(raw) or raw.size and
            (raw.dtype.kind not in "biu" or np.any(raw < 0) or np.any(raw > len(labels)))):
        raise ValueError("Category codes must be zero or within the category list")
    if not isinstance(value["ordinal"], bool) or not isinstance(value["protected"], bool):
        raise ValueError("Categorical flags must be logical scalars")
    return raw.astype(np.intp).reshape(shape), labels, value["ordinal"], value["protected"]


def _data(value):
    text = char_text(value)
    if text is not None:
        return np.asarray(text)
    if isinstance(value, CellArray):
        items = [item if isinstance(item, str) else _character_text(item) for item in value.flat]
        if any(not isinstance(item, str) for item in items):
            raise TypeError("Categorical input cells must contain character vectors")
        return np.asarray(items, dtype=str).reshape(value.shape)
    data = np.asarray(value)
    if data.dtype.kind in "biufUS":
        return data
    raise TypeError("Categorical values must be real numbers, logical values, or text")


def _present(data):
    if data.dtype.kind in "US":
        return (data != "") & (data != "<undefined>")
    return ~np.isnan(data) if data.dtype.kind == "f" else np.ones(data.shape, dtype=bool)


def _category_name(value):
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


def categorical(value=(), valueset=None, catnames=None, *, Ordinal=False, Protected=None):
    """Encode values using explicit or inferred categories and zero for undefined values.

    Example: categorical(['low', '', 'high'], ['low', 'high'], Ordinal=True)
    """
    if not isinstance(Ordinal, bool) or Protected is not None and not isinstance(Protected, bool):
        raise TypeError("Ordinal and Protected must be logical scalars")
    if iscategorical(value):
        code, old, ordinal, protected = _category_parts(value)
        if valueset is None and catnames is None:
            return _model(code, old, ordinal or Ordinal, protected if Protected is None else Protected)
        raise ValueError("Use setcats or renamecats to change an existing category")
    source = _data(value)
    known = np.unique(source[_present(source)]) if valueset is None else _data(valueset).ravel()
    if not all(_present(known)) or len(np.unique(known)) != known.size:
        raise ValueError("Valueset must contain distinct defined values")
    names = tuple(_category_name(item) for item in known) if catnames is None else _labels(catnames)
    names = _labels(names)
    if len(names) != len(known):
        raise ValueError("Each known value must have one category name")
    lookup = {item: i for i, item in enumerate(known, 1)}
    # Lookup keys retain their original numerical or text values.
    codes = np.fromiter((lookup.get(item, 0) for item in source.flat), np.intp, source.size).reshape(source.shape)
    return _model(codes, names, Ordinal, Ordinal if Protected is None else Protected)


def categories(value, *, OutputType="cellstr"):
    """List category names in stored order, as cells, strings, or categorical values.

    Example: categories(categorical(['large', 'small']), OutputType='string')
    """
    _, names, ordinal, protected = _category_parts(value)
    if OutputType in ("cellstr", "cell"):
        return cellstr(np.asarray(names, dtype=str).reshape(-1, 1))
    if OutputType == "string":
        return np.asarray(names, dtype=str).reshape(-1, 1)
    if OutputType == "categorical":
        return _model(np.arange(1, len(names) + 1)[:, None], names, ordinal, protected)
    raise ValueError("OutputType must be cellstr, string, or categorical")


def countcats(value, dim=None):
    """Count defined occurrences of each category along a one-based dimension.

    Example: countcats(categorical(['low', 'high', 'low', '']))
    """
    codes, labels, _, _ = _category_parts(value)
    if codes.ndim == 0:
        codes = codes.reshape(1, 1)
    # Treat the native one-dimensional Python form as a row vector.
    flat = codes.ndim == 1
    if flat:
        codes = codes[None, :]
    axis = next((j for j, size in enumerate(codes.shape) if size != 1), 0) if dim is None else _integer(dim, 1, "Dimension") - 1
    if axis >= codes.ndim:
        codes = codes.reshape((*codes.shape, *(1 for _ in range(axis + 1 - codes.ndim))))
    values = [np.count_nonzero(codes == i, axis=axis) for i in range(1, len(labels) + 1)]
    shape = list(codes.shape)
    shape[axis] = 0
    result = np.stack(values, axis=axis) if values else np.empty(shape, dtype=int)
    return result[0] if flat and result.ndim == 2 and result.shape[0] == 1 else result


def iscategorical(value):
    """Test whether a value has an explicit categorical representation.

    Example: iscategorical(categorical(['a', 'b']))
    """
    return isinstance(value, dict) and value.get("type") == "categorical"


def isordinal(value):
    """Test whether the category order is ordinal.

    Example: isordinal(categorical([1, 2], Ordinal=True))
    """
    return _category_parts(value)[2] if iscategorical(value) else False


def isundefined(value):
    """Locate elements with no assigned category.

    Example: isundefined(categorical(['a', '']))
    """
    codes = _category_parts(value)[0]
    return (codes == 0)[()]


def iscategory(value, catnames):
    """Test which text names occur in the category set.

    Example: iscategory(categorical(['up', 'down']), ['up', 'left'])
    """
    _, names, _, _ = _category_parts(value)
    return np.isin(_data(catnames), names)[()]


def _remap(value, new, replacements=None):
    codes, names, ordinal, protected = _category_parts(value)
    new = _labels(new)
    index = {name: i for i, name in enumerate(new, 1)}
    changes = {} if replacements is None else replacements
    lookup = [0, *(index.get(changes.get(name, name), 0) for name in names)]
    return _model(np.asarray(lookup)[codes], new, ordinal, protected)


def addcats(value, newcats, *, Before=None, After=None):
    """Insert unused categories at the end or around an existing category.

    Example: addcats(categorical(['small']), 'large', After='small')
    """
    names = _category_parts(value)[1]
    append = _labels(newcats)
    if set(append).intersection(names) or Before is not None and After is not None:
        raise ValueError("Use new names and only one insertion point")
    location = Before if Before is not None else After
    place = len(names) if location is None else names.index(location) + int(After is not None)
    return _remap(value, (*names[:place], *append, *names[place:]))


def removecats(value, oldcats=None):
    """Remove named or unused categories, marking removed elements undefined.

    Example: removecats(categorical(['red', 'green']), 'red')
    """
    codes, names, _, _ = _category_parts(value)
    removed = _labels(oldcats) if oldcats is not None else tuple(
        name for i, name in enumerate(names, 1) if not np.any(codes == i))
    if not set(removed).issubset(names):
        raise ValueError("Cannot remove an unknown category")
    return _remap(value, [name for name in names if name not in removed])


def renamecats(value, oldnames, newnames=None):
    """Rename all categories, or only named categories without changing their order.

    Example: renamecats(categorical(['red', 'blue']), 'red', 'scarlet')
    """
    names = _category_parts(value)[1]
    old, new = (names, _labels(oldnames)) if newnames is None else (_labels(oldnames), _labels(newnames))
    if len(old) != len(new) or not set(old).issubset(names):
        raise ValueError("Supply one new name for every selected category")
    replacements = dict(zip(old, new))
    return _remap(value, [replacements.get(name, name) for name in names], replacements)


def reordercats(value, neworder=None):
    """Reorder categories alphabetically or with a complete permutation of their names.

    Example: reordercats(categorical(['low', 'high']), ['low', 'high'])
    """
    names = _category_parts(value)[1]
    result = sorted(names) if neworder is None else _labels(neworder)
    if set(result) != set(names):
        raise ValueError("New order must contain every existing category")
    return _remap(value, result)


def mergecats(value, oldcats, newcat=None):
    """Combine two or more named categories into one category.

    Example: mergecats(categorical(['red', 'blue', 'gray']), ['red', 'blue'], 'color')
    """
    names = _category_parts(value)[1]
    old = _labels(oldcats)
    if len(old) < 2 or not set(old).issubset(names):
        raise ValueError("Choose at least two existing categories")
    new = (old[0],) if newcat is None else _labels(newcat)
    if len(new) != 1:
        raise ValueError("Supply exactly one merged category name")
    name, = new
    changes = {entry: name for entry in old}
    return _remap(value, list(dict.fromkeys(changes.get(entry, entry) for entry in names)), changes)


def setcats(value, newcats):
    """Set and order categories, with removed categories becoming undefined.

    Example: setcats(categorical(['a', 'b']), ['b', 'c'])
    """
    return _remap(value, _labels(newcats))
