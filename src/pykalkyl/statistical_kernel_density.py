"""Gaussian and compact product kernel estimation."""

import numpy as np

from .catalog import _integer
from .statistical_learning import _outputs
from .statistics import _numeric_array


def _kernel_samples(x, name, *, finite=True):
    sample = _numeric_array(x, name).astype(float, copy=False)
    if sample.ndim == 1:
        sample = sample[:, None]
    if sample.ndim != 2 or not sample.size or (finite and not np.all(np.isfinite(sample))) or np.isnan(sample).any():
        raise ValueError(f"Supply a nonempty real observation matrix for {name}")
    return sample


def _stock_kernel(name, z, density):
    from scipy.special import ndtr

    if name == "normal":
        return np.exp(-z**2 / 2) / np.sqrt(2 * np.pi) if density else ndtr(z)
    u = np.clip(z, -1, 1)
    if name == "box":
        return .5 * (abs(z) <= 1) if density else (u + 1) / 2
    if name == "triangle":
        return 1 - abs(u) if density else .5 + u * (1 - abs(u) / 2)
    if name == "epanechnikov":
        return .75 * (1 - u**2) if density else .5 + .75 * (u - u**3 / 3)
    raise ValueError("Use normal, box, triangle, or epanechnikov as Kernel")


def _support_bounds(definition, dimensions):
    if isinstance(definition, str):
        if definition == "unbounded":
            return np.full(dimensions, -np.inf), np.full(dimensions, np.inf)
        if definition == "positive":
            return np.zeros(dimensions), np.full(dimensions, np.inf)
        raise ValueError("Use unbounded, positive, or a 2-by-d matrix of limits")
    bounds = np.asarray(definition, dtype=float)
    if dimensions == 1 and bounds.shape == (2,):
        bounds = bounds[:, None]
    if bounds.shape != (2, dimensions) or not np.all(bounds[0] < bounds[1]):
        raise ValueError("Supply an increasing lower and upper bound per dimension")
    return bounds[0], bounds[1]


def _log_transform(values, lower, upper):
    transformed = values.copy()
    jacobian = np.ones_like(transformed)
    for index, (low, high) in enumerate(zip(lower, upper)):
        column = values[:, index]
        below, above = column <= low, column >= high
        with np.errstate(divide="ignore", invalid="ignore"):
            if np.isfinite(low) and np.isfinite(high):
                transformed[:, index] = np.log(column - low) - np.log(high - column)
                jacobian[:, index] = (high - low) / ((column - low) * (high - column))
            elif np.isfinite(low):
                transformed[:, index] = np.log(column - low)
                jacobian[:, index] = 1 / (column - low)
            elif np.isfinite(high):
                transformed[:, index] = -np.log(high - column)
                jacobian[:, index] = 1 / (high - column)
        transformed[below, index] = -np.inf
        transformed[above, index] = np.inf
        jacobian[below | above, index] = 0
    return transformed, np.prod(jacobian, axis=1)


def _kernel_bandwidth(value, sample):
    observations, dimensions = sample.shape
    if value is None or isinstance(value, str) and value == "normal-approx":
        spread = np.std(sample, axis=0, ddof=1) if observations > 1 else np.zeros(dimensions)
        odds = np.quantile(sample, [.25, .75], axis=0)
        quartile_sd = (odds[1] - odds[0]) / 1.3489795003921634
        mixed = np.where(quartile_sd > 0, np.minimum(spread, quartile_sd), spread)
        spread = np.where(mixed > 0, mixed, np.maximum(1., np.abs(sample[0])) * .1)
        return spread * (4 / ((dimensions + 2) * observations))**(1 / (dimensions + 4))
    widths = _numeric_array(value, "Bandwidth").ravel()
    if widths.size not in (1, dimensions) or not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("Supply a positive bandwidth for each dimension or a common positive bandwidth")
    return np.broadcast_to(widths, (dimensions,))


def _estimate_kernel(sample, points, bandwidth, function, kernel, support, weights):
    rows, dimensions = sample.shape
    if points.shape[1] != dimensions or function not in ("pdf", "cdf", "survivor"):
        raise ValueError("Supply matching point dimensions and a pdf, cdf, or survivor function")
    lower, upper = _support_bounds(support, dimensions)
    if np.any((sample <= lower) | (sample >= upper)):
        raise ValueError("Sample observations must lie in the interior of the specified support")
    fitted, _ = _log_transform(sample, lower, upper)
    coordinates, jacobian = _log_transform(points, lower, upper)
    widths = _kernel_bandwidth(bandwidth, fitted)
    mass = np.full(rows, 1 / rows)
    if weights is not None:
        mass = _numeric_array(weights, "Weights").ravel().astype(float)
        total = mass.sum()
        if mass.size != rows or not np.all(mass >= 0) or not np.isfinite(total) or total <= 0:
            raise ValueError("Supply one nonnegative weight per observation with a positive finite sum")
        mass /= total
    result = np.empty(len(points))
    batch = max(1, min(len(points), 262144 // sample.size))
    for start in range(0, len(points), batch):
        stop = min(len(points), start + batch)
        standard = (coordinates[start:stop, None, :] - fitted[None, :, :]) / widths
        values = _stock_kernel(kernel, -standard if function == "survivor" else standard, function == "pdf")
        result[start:stop] = np.prod(values, axis=2) @ mass
    if function == "pdf":
        result *= jacobian / np.prod(widths)
    return result, widths


def mvksdensity(x, pts, *, Bandwidth, Function="pdf", Kernel="normal", Support="unbounded", Weights=None):
    """Evaluate a product kernel PDF, CDF or survivor at observation rows.

    Supply positive bandwidths and use normal, box, triangle or
    Epanechnikov kernels. Bounded supports use log or logit correction.

    Example: mvksdensity([[1, 0], [2, 2], [3, 1]], [[1, 1], [3, 2]], Bandwidth=[.5, .75])
    """
    sample = _kernel_samples(x, "Sample")
    points = _kernel_samples(pts, "Points", finite=False)
    result, _ = _estimate_kernel(sample, points, Bandwidth, Function, Kernel, Support, Weights)
    return result[:, None]


def ksdensity(x, pts=None, *, Bandwidth=None, Function="pdf", Kernel="normal", NumPoints=None,
              Support="unbounded", Weights=None, nargout=1):
    """Estimate a univariate or bivariate kernel PDF, CDF or survivor.

    By default, return an estimate at a regular grid using a normal-reference
    bandwidth. nargout=2 includes points and nargout=3 includes bandwidth.

    Example: ksdensity([.2, .4, .5, .9, 2.1], [.25, .75, 1.5], Bandwidth=.4, nargout=3)
    """
    from itertools import product

    sample = _kernel_samples(x, "Sample")
    dimensions = sample.shape[1]
    if dimensions > 2:
        raise ValueError("Use mvksdensity when there are more than two variables")
    if pts is not None:
        raw = np.asarray(pts)
        points = _kernel_samples(raw.ravel() if dimensions == 1 else raw, "Points", finite=False)
        output_shape = raw.shape if dimensions == 1 and raw.ndim == 2 else (len(points), 1)
    else:
        lower, upper = _support_bounds(Support, dimensions)
        count = _integer((100 if dimensions == 1 else 30) if NumPoints is None else NumPoints, 1, "NumPoints")
        transformed, _ = _log_transform(sample, lower, upper)
        widths = _kernel_bandwidth(Bandwidth, transformed)
        grids = []
        for i, (minimum, maximum) in enumerate(zip(sample.min(axis=0), sample.max(axis=0))):
            padding = max((maximum - minimum) / 6, np.finfo(float).eps * max(1., abs(maximum)))
            if lower[i] == -np.inf and upper[i] == np.inf:
                padding = 3 * widths[i]
            grids.append(np.linspace(max(minimum - padding, lower[i]), min(maximum + padding, upper[i]), count))
        points = np.array(list(product(*grids[::-1])))[:, ::-1]
        output_shape = (len(points), 1)
    density, bandwidth = _estimate_kernel(sample, points, Bandwidth, Function, Kernel, Support, Weights)
    positions = points.reshape(output_shape) if dimensions == 1 else points
    return _outputs(nargout, density.reshape(output_shape), positions, bandwidth.item() if dimensions == 1 else bandwidth)
