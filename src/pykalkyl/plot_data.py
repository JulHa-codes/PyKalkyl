"""Standard grid construction and plotting example data."""

import numpy as np

from .catalog import _integer
from .plot_types import numeric, scalar


def _grid_vector(values):
    array = numeric(values, "Grid coordinates")
    if array.ndim > 2 or array.ndim == 2 and 1 not in array.shape and array.size:
        raise ValueError("Supply a numeric row or column vector per grid axis")
    return array.reshape(-1)


def meshgrid(x, y=None, z=None):
    """Return two or three coordinate arrays in meshgrid order.

    The first two axes of each result have sizes len(y) and len(x).

    Example: X, Y = meshgrid([-1, 0, 1], [2, 3])
    """
    inputs = (x, x if y is None else y)
    if z is not None:
        inputs = (*inputs, z)
    return tuple(np.meshgrid(*(_grid_vector(value) for value in inputs), indexing="xy"))


def ndgrid(x, *vectors, nargout=None):
    """Return coordinate grids in input-axis order.

    With one vector, repeat it on two axes or on nargout axes.

    Example: X, Y, Z = ndgrid([0, 1], [2, 3, 4], [5, 6])
    """
    if vectors:
        if nargout is not None:
            raise ValueError("Use nargout with a single shared vector")
        inputs = (x, *vectors)
    else:
        count = 2 if nargout is None else _integer(nargout, 1, "Number of grids")
        inputs = (x,) * count
    results = tuple(np.meshgrid(*(_grid_vector(value) for value in inputs), indexing="ij"))
    return results[0] if len(results) == 1 else results


def logspace(a, b, n=50):
    """Return n values from 10**a to 10**b, with the pi endpoint convention.

    Example: frequencies = logspace(0, 3, 4)
    """
    from .catalog import linspace

    a, b = scalar(a, "Start exponent"), scalar(b, "Final exponent")
    last = np.log10(np.pi) if b == np.pi else b
    with np.errstate(over="ignore", under="ignore"):
        result = np.power(10., linspace(a, last, n))
    if b == np.pi and result.size:
        result[-1] = np.pi
    return result


def peaks(x_or_n=49, y=None, *, return_grid=False):
    """Return the peaks surface on a square mesh or at supplied X/Y coordinates.

    An integer size samples [-3, 3]. A vector supplies the shared mesh axis.
    Set return_grid=True for (X, Y, Z).

    Example: X, Y, Z = peaks(21, return_grid=True)
    """
    data = numeric(x_or_n)
    if y is not None:
        x, y = np.broadcast_arrays(data.astype(float, copy=False), numeric(y).astype(float, copy=False))
    else:
        values = (np.linspace(-3, 3, _integer(scalar(data, "Grid size"), 1, "Grid size"))
                  if data.size == 1 else _grid_vector(data))
        x, y = meshgrid(values)
    z = (3 * (1 - x)**2 * np.exp(-x**2 - (y + 1)**2)
         - 10 * (x / 5 - x**3 - y**5) * np.exp(-x**2 - y**2)
         - np.exp(-(x + 1)**2 - y**2) / 3)
    return (x, y, z) if return_grid else z
