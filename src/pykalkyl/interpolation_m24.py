"""Interpolation of sampled grids, scattered data and piecewise polynomials."""

import numpy as np

from .catalog import _integer, _working_array


def _numeric(x):
    array = np.asarray(x)
    if array.dtype.kind not in "biufc":
        raise TypeError("Numeric array is required")
    return array


def _coordinates(x):
    array = _numeric(x)
    if np.iscomplexobj(array):
        raise ValueError("Coordinates must be real")
    return array.astype(float, copy=False)


def _vector(x):
    array = _coordinates(x)
    if array.ndim > 2 or (array.ndim == 2 and 1 not in array.shape):
        raise ValueError("Coordinate vector is required")
    return array.ravel()


def _pp(breaks, coefficients):
    pieces = len(breaks) - 1
    dimension = coefficients.shape[2:]
    return {
        "form": "pp", "breaks": np.asarray(breaks),
        "coefs": np.moveaxis(coefficients, 0, -1).reshape(-1, coefficients.shape[0]),
        "pieces": pieces, "order": coefficients.shape[0], "dim": dimension or 1,
    }


def _polynomial(pp):
    from scipy.interpolate import PPoly

    if isinstance(pp, PPoly):
        return pp
    if not isinstance(pp, dict) or not {"form", "breaks", "coefs", "dim"} <= pp.keys() or pp["form"] != "pp":
        raise ValueError("Supply a piecewise polynomial built by mkpp, pchip, makima or spline")
    breaks = _vector(pp["breaks"])
    if len(breaks) < 2 or not np.isfinite(breaks).all() or np.any(np.diff(breaks) <= 0):
        raise ValueError("Breaks must be finite and strictly increasing")
    dim = pp["dim"]
    dimensions = tuple(_integer(d, 1, "Dimension") for d in np.atleast_1d(dim))
    if dimensions == (1,):
        dimensions = ()
    coefficients = np.atleast_2d(_numeric(pp["coefs"]))
    pieces = len(breaks) - 1
    if coefficients.ndim != 2 or coefficients.shape[1] == 0 or coefficients.shape[0] != pieces * np.prod(dimensions):
        raise ValueError("Coefficient row count must match pieces times output size")
    coefficients = coefficients.reshape(pieces, *dimensions, -1)
    return PPoly(np.moveaxis(coefficients, -1, 0), breaks)


def mkpp(breaks, coefs, d=1):
    """Build a piecewise polynomial from increasing breaks and descending local coefficients.

    For vector-valued polynomials supply d and group coefficient rows by interval.

    Example: mkpp([0, 1, 3], [[2, 1], [4, 3]])
    """
    pp = _polynomial({"form": "pp", "breaks": breaks, "coefs": coefs, "dim": d})
    return _pp(pp.x, pp.c)


def ppval(pp, xq):
    """Evaluate a piecewise polynomial, extending the first and last pieces.

    Example: ppval(mkpp([0, 1, 3], [[2, 1], [4, 3]]), [0.5, 2])
    """
    return _pp_evaluate(_polynomial(pp), xq)


def unmkpp(pp, *, nargout=5):
    """Return breaks, coefficient rows, piece count, order and value dimensions.

    Example: unmkpp(mkpp([0, 1, 3], [[2, 1], [4, 3]]))
    """
    poly = _polynomial(pp)
    outputs = tuple(_pp(poly.x, poly.c)[key] for key in ("breaks", "coefs", "pieces", "order", "dim"))
    count = _integer(nargout, 1, "Output count")
    if count > len(outputs):
        raise ValueError("unmkpp returns up to five outputs")
    return outputs[0] if count == 1 else outputs[:count]


def _pp_evaluate(poly, xq):
    xq = _coordinates(xq)
    values = poly(xq)
    if poly.c.ndim > 2:
        values = np.moveaxis(values, range(xq.ndim, values.ndim), range(values.ndim - xq.ndim))
    return values


def _piecewise(method, x, y, xq):
    from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator, PPoly

    x, y = _vector(x), _numeric(y)
    if y.ndim == 2 and 1 in y.shape and y.size == x.size:
        y = y.ravel()
    elif y.ndim > 1:
        y = np.moveaxis(y, -1, 0)
    edges = "not-a-knot"
    if method == "spline" and y.ndim and len(y) == len(x) + 2:
        edges = ((1, y[0]), (1, y[-1]))
        y = y[1:-1]
    if len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0) or not y.ndim or len(x) != len(y):
        raise ValueError("Supply two or more increasing sample points and matching values")
    if method == "spline":
        poly = CubicSpline(x, y, bc_type=edges)
    elif method == "pchip":
        poly = PchipInterpolator(x, y.real)
        if np.iscomplexobj(y):
            poly = PPoly(poly.c + 1j * PchipInterpolator(x, y.imag).c, x)
    elif len(x) == 2:
        poly = PPoly(np.stack(((y[1:] - y[:1]) / (x[1] - x[0]), y[:1])), x)
    else:
        poly = Akima1DInterpolator(x, y.real, method="makima", extrapolate=True)
        if np.iscomplexobj(y):
            imaginary = Akima1DInterpolator(x, y.imag, method="makima", extrapolate=True)
            poly = PPoly(poly.c + 1j * imaginary.c, x)
    return _pp(poly.x, poly.c) if xq is None else _pp_evaluate(poly, xq)


def pchip(x, y, xq=None):
    """Shape-preserving piecewise cubic interpolation, or a polynomial for ppval.

    Example: pchip([0, 1, 2], [0, 1, 0], [0.5, 1.5])
    """
    return _piecewise("pchip", x, y, xq)


def makima(x, y, xq=None):
    """Modified Akima interpolation, or a polynomial for ppval.

    Example: makima([0, 1, 2, 3], [0, 1, 1, 0], [0.5, 2.5])
    """
    return _piecewise("makima", x, y, xq)


def spline(x, y, xq=None):
    """Cubic interpolation with not-a-knot or explicit endpoint slopes, or return its pp form.

    Supply the two endpoint slopes before and after the samples in y.

    Example: spline([0, 1, 2], [0, 1, 4], [0.5, 1.5])
    """
    return _piecewise("spline", x, y, xq)


def _options(args, method, extrapolation):
    for i, arg in enumerate(args):
        if isinstance(arg, str):
            rest = args[i:]
            if len(rest) > 2:
                raise TypeError("Supply a method and optional extrapolation after the data")
            return args[:i], rest[0], rest[1] if len(rest) == 2 else extrapolation
    return args, method, extrapolation


def interp1(*args, method="linear", extrapolation=None):
    """Interpolate values along their first dimension at specified real coordinates.

    Call interp1(x, v, xq) or interp1(v, xq). Methods include linear, nearest,
    next, previous, pchip, makima and spline. Supply 'extrap' or a scalar fill.

    Example: interp1([0, 1, 2], [0, 10, 40], [0.5, 1.5])
    """
    from scipy.interpolate import interp1d

    args, method, extrapolation = _options(args, method, extrapolation)
    if len(args) == 2:
        v, xq = args
        y = _numeric(v)
        length = y.size if y.ndim <= 2 and (y.ndim < 2 or 1 in y.shape) else y.shape[0]
        x = np.arange(1, length + 1, dtype=float)
    elif len(args) == 3:
        x, v, xq = args
        x, y = _vector(x), _numeric(v)
    else:
        raise TypeError("Supply (v, xq) or (x, v, xq)")
    if y.ndim <= 2 and y.size == len(x):
        y = y.ravel()
    if len(x) < 2 or not y.ndim or y.shape[0] != len(x) or not np.isfinite(x).all():
        raise ValueError("Supply at least two finite sample coordinates and matching values")
    order = np.argsort(x)
    x, y = x[order], y[order]
    if np.any(np.diff(x) == 0):
        raise ValueError("Sample coordinates must be distinct")
    xq = _coordinates(xq)
    if method in {"pchip", "makima", "spline"}:
        result = _piecewise(method, x, np.moveaxis(y, 0, -1), xq)
        if y.ndim > 1:
            result = np.moveaxis(result, range(y.ndim - 1), range(xq.ndim, result.ndim))
        if extrapolation in (None, "extrap"):
            return result
    elif method in {"linear", "nearest", "next", "previous"}:
        kind = "nearest-up" if method == "nearest" else method
        fill = np.nan if extrapolation is None else extrapolation
        if fill == "extrap":
            if method != "linear":
                xq = np.clip(xq, x[0], x[-1])
            fill = "extrapolate"
        return interp1d(x, y, kind=kind, axis=0, bounds_error=False, fill_value=fill,
                        assume_sorted=True)(xq)
    else:
        raise ValueError("Unknown or unsupported interp1 method")
    mask = ((xq < x[0]) | (xq > x[-1])).reshape(xq.shape + (1,) * (y.ndim - 1))
    return np.where(mask, extrapolation, result)


def interpft(x, n, dim=None):
    """Interpolate periodic samples to n equally spaced points using Fourier coefficients.

    Example: interpft([1, 0, -1, 0], 8)
    """
    from scipy.signal import resample

    original, array, axis = _working_array(_numeric(x), dim)
    if axis >= array.ndim:
        array = array.reshape(array.shape + (1,) * (axis + 1 - array.ndim))
    result = resample(array, _integer(n, 1, "Sample count"), axis=axis)
    return result.ravel() if original.ndim < 2 and result.ndim == 2 and 1 in result.shape else result


def _grid_vectors(axes, shape):
    vectors = []
    for axis, arg in enumerate(axes):
        values = _coordinates(arg)
        if values.shape == shape and values.ndim > 1:
            index = [0] * len(shape)
            index[axis] = slice(None)
            vector = values[tuple(index)]
            expected = [1] * len(shape)
            expected[axis] = shape[axis]
            if not np.all(values == vector.reshape(expected)):
                raise ValueError("Coordinate arrays must describe a full rectilinear grid")
        else:
            vector = _vector(values)
        vectors.append(vector)
    return vectors


def _regular(vectors, values, method, extrapolation):
    from scipy.interpolate import RegularGridInterpolator

    methods = {"linear", "nearest", "spline"}
    if method not in methods or (isinstance(extrapolation, str) and
                                 extrapolation not in methods | {"none", "extrap"}):
        raise ValueError("Supported gridded methods are linear, nearest and spline")

    def build(name):
        return RegularGridInterpolator(vectors, values, method="cubic_legacy" if name == "spline" else name,
                                       bounds_error=False, fill_value=None)

    interpolate = build(method)
    outside = build(extrapolation) if isinstance(extrapolation, str) and extrapolation in methods - {method} else None

    def evaluate(*queries):
        combined = _query_points(queries, len(vectors))
        result = interpolate(combined).reshape(combined.shape[:-1])
        mask = np.zeros(result.shape, dtype=bool)
        for i, vector in enumerate(vectors):
            mask |= (combined[..., i] < min(vector[0], vector[-1])) | (
                combined[..., i] > max(vector[0], vector[-1]))
        if outside is not None and mask.any():
            result[mask] = outside(combined[mask])
        elif extrapolation in (None, "none"):
            result[mask] = np.nan
        elif not isinstance(extrapolation, str):
            result[mask] = extrapolation
        return result

    return evaluate


def _query_points(queries, dimensions):
    if len(queries) == 1:
        points = _coordinates(queries[0])
        if dimensions == 1:
            return points[..., None]
        if points.ndim and points.shape[-1] == dimensions:
            return points
    if len(queries) != dimensions:
        raise ValueError("Supply one query array per dimension or a point array")
    return np.stack(np.broadcast_arrays(*map(_coordinates, queries)), axis=-1)


def _interpn(args, dims, mesh, method, extrapolation):
    args, method, extrapolation = _options(args, method, extrapolation)
    if not args:
        raise TypeError("Supply grid values")
    if len(args) <= 2:
        values = _numeric(args[0])
        dims = dims or max(1, values.ndim)
        k = _integer(args[1], 0, "Refinement") if len(args) == 2 else 1
        lengths = values.shape
        if len(lengths) != dims or any(n == 0 for n in lengths):
            raise ValueError("Grid values must match interpolation dimensions")
        grid = [np.arange(1, n + 1) for n in lengths]
        queries = np.meshgrid(*(np.linspace(1, n, (n - 1) * 2**k + 1) for n in lengths), indexing="ij")
        axes = grid
    else:
        if dims is None:
            dims = (len(args) - 1) // 2
            implicit_dims = len(args) - 1
            if _numeric(args[0]).ndim == implicit_dims or len(args) % 2 == 0:
                dims = implicit_dims
        if len(args) == dims + 1:
            values = _numeric(args[0])
            axes = [np.arange(1, n + 1) for n in values.shape]
            queries = args[1:]
        elif len(args) == 2 * dims + 1:
            axes = list(args[:dims])
            values = _numeric(args[dims])
            queries = args[dims + 1:]
            if mesh:
                axes[:2] = reversed(axes[:2])
            axes = _grid_vectors(axes, values.shape)
        else:
            raise TypeError("Supply grid values and query coordinates, with optional grid coordinates")
        if mesh:
            queries = (queries[1], queries[0], *queries[2:])
    if values.ndim != dims or len(axes) != dims:
        raise ValueError("Grid values must match interpolation dimensions")
    if extrapolation is None and method == "spline":
        extrapolation = "extrap"
    return _regular(axes, values, method, extrapolation)(*queries)


def interp2(*args, method="linear", extrapval=None):
    """Interpolate a 2-D meshgrid (x across columns), or refine a matrix grid.

    Supports explicit grid vectors and arrays, linear, nearest and spline.

    Example: interp2([[1, 3], [5, 7]], 1.5, 1.5)
    """
    return _interpn(args, 2, True, method, extrapval)


def interp3(*args, method="linear", extrapval=None):
    """Interpolate a 3-D meshgrid (x across columns), or refine a 3-D grid.

    Example: interp3([[[0, 1], [2, 3]], [[4, 5], [6, 7]]], 1.5, 1.5, 1.5)
    """
    return _interpn(args, 3, True, method, extrapval)


def interpn(*args, method="linear", extrapval=None):
    """Interpolate an N-D ndgrid, with optional grid coordinates or refinement level.

    Example: interpn([0, 2], [1, 3], [[0, 2], [4, 6]], 1, 2)
    """
    return _interpn(args, None, False, method, extrapval)


def griddedInterpolant(*args, method="linear", extrapolation="extrap", query=None):
    """Build a callable for a rectilinear grid, or evaluate immediately with query.

    Supply V, (grid_vectors, V), or each grid coordinate followed by V. Query is a
    coordinate/point array, or a tuple of per-axis arrays in a Python session.

    Example: griddedInterpolant([[0, 1], [0, 2]], [[0, 2], [2, 4]], query=[[0.5, 1]])
    """
    args, method, extrapolation = _options(args, method, extrapolation)
    if not args:
        raise TypeError("Supply grid values")
    values = np.atleast_1d(_numeric(args[-1]))
    if len(args) == 1:
        vectors = [np.arange(1, n + 1) for n in values.shape]
    elif len(args) == 2 and values.ndim > 1:
        vectors = _grid_vectors(args[0], values.shape)
    else:
        vectors = _grid_vectors(args[:-1], values.shape)
    if len(vectors) != values.ndim:
        raise ValueError("Grid values must match interpolation dimensions")
    evaluate = _regular(vectors, values, method, extrapolation)
    if query is None:
        return evaluate
    return evaluate(*query) if isinstance(query, tuple) else evaluate(query)


def _scattered(points, values, method, extrapolation, qhull_options=None):
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.spatial import Delaunay, QhullError

    points, values = _coordinates(points), _numeric(values)
    if points.ndim != 2 or points.shape[1] < 2 or not np.isfinite(points).all():
        raise ValueError("Supply finite points in rows with at least two coordinates")
    count, dims = points.shape
    if values.ndim == 2 and 1 in values.shape:
        values = values.ravel()
    if not values.ndim or count != values.shape[0]:
        raise ValueError("Supply one sample value per point")
    if method not in {"linear", "nearest"} or extrapolation not in {"nearest", "none"}:
        raise ValueError("Scattered interpolation supports linear or nearest, with none or nearest extrapolation")
    distinct, inverse, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    if len(distinct) != count:
        averaged = np.zeros((len(distinct), *values.shape[1:]), dtype=np.result_type(values, np.float64))
        np.add.at(averaged, inverse, values)
        values = averaged / counts.reshape((-1,) + (1,) * (values.ndim - 1))
        points = distinct
    nearest = NearestNDInterpolator(points, values) if method == "nearest" or extrapolation == "nearest" else None
    triangulation = None
    if method == "linear" or extrapolation == "none":
        try:
            triangulation = Delaunay(points, qhull_options=qhull_options)
        except QhullError:
            raise ValueError("Sample points must span the interpolation dimensions") from None
    interpolate = LinearNDInterpolator(triangulation, values) if method == "linear" else nearest

    def evaluate(*queries):
        queries = _query_points(queries, dims)
        if not np.isfinite(queries).all():
            raise ValueError("Query coordinates must be finite")
        flat = queries.reshape(-1, dims)
        result = interpolate(flat)
        if triangulation is not None:
            outside = triangulation.find_simplex(flat) < 0
            if outside.any():
                result[outside] = np.nan if extrapolation == "none" else nearest(flat[outside])
        return result.reshape(queries.shape[:-1] + values.shape[1:])

    return evaluate


def griddata(*args, method="linear", nargout=1):
    """Interpolate 2-D or 3-D scattered samples using linear or nearest interpolation.

    With nargout=3 in 2-D, also return the expanded query grids.

    Example: griddata([0, 1, 0], [0, 0, 1], [0, 1, 1], 0.2, 0.2)
    """
    args, method, _ = _options(args, method, None)
    if len(args) not in {5, 7}:
        raise TypeError("Supply sample coordinates, values, and matching query coordinates")
    dims = len(args) // 2
    coordinates = np.broadcast_arrays(*map(_coordinates, args[:dims]))
    points = np.stack(coordinates, axis=-1).reshape(-1, dims)
    values = _numeric(args[dims]).ravel()
    queries = np.broadcast_arrays(*map(_coordinates, args[dims + 1:]))
    result = _scattered(points, values, method, "none")(*queries)
    if nargout == 3 and dims == 2:
        return *queries, result
    if nargout != 1:
        raise ValueError("Select one output, or three outputs for a 2-D grid")
    return result


def griddatan(x, v, xq, method="linear", options=None):
    """Interpolate scattered N-D samples with points in rows, using linear or nearest.

    An explicit Qhull option string is accepted for the triangulation.

    Example: griddatan([[0, 0], [1, 0], [0, 1]], [0, 2, 2], [[0.25, 0.25]])
    """
    return _scattered(x, v, method, "none", options)(xq)


def scatteredInterpolant(*args, method="linear", extrapolation="none", query=None):
    """Build a callable for 2-D or 3-D scattered samples, or evaluate with query.

    Supply (points, values) or separate sample-coordinate vectors and values.
    Supports linear and nearest interpolation and none or nearest extrapolation.

    Example: scatteredInterpolant([[0, 0], [1, 0], [0, 1]], [0, 2, 2], query=[[0.25, 0.25]])
    """
    args, method, extrapolation = _options(args, method, extrapolation)
    if len(args) == 2:
        points, values = args
    elif len(args) in {3, 4}:
        points, values = np.column_stack([_vector(x) for x in args[:-1]]), args[-1]
    else:
        raise TypeError("Supply (points, values) or separate coordinate vectors and values")
    shape = np.shape(points)
    if len(shape) != 2 or shape[1] not in {2, 3}:
        raise ValueError("Scattered points must have two or three coordinates")
    evaluate = _scattered(points, values, method, extrapolation)
    if query is None:
        return evaluate
    return evaluate(*query) if isinstance(query, tuple) else evaluate(query)
