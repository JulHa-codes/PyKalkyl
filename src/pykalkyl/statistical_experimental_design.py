"""Factorial, response-surface and Latin hypercube designs."""

from itertools import combinations
from math import prod

import numpy as np

from .catalog import _integer
from .statistical_descriptive import _symmetric_matrix
from .statistical_learning import _observations, _outputs, _sample_vector
from .statistics import _numeric_array


def ff2n(n):
    """Produce all binary assignments for n factors, last factor changing fastest.

    Example: ff2n(3)
    """
    count = _integer(n, 0, "Number of factors")
    if count > 26:
        raise ValueError("A full factorial design can use at most 26 factors")
    rows = np.arange(1 << count, dtype=np.uint32)
    design = np.empty((len(rows), count), dtype=np.float64)
    for column, shift in enumerate(reversed(range(count))):
        design[:, column] = (rows >> shift) & 1
    return design


def fullfact(levels):
    """Produce 1-based factorial assignments, first factor changing fastest.

    Example: fullfact([2, 4])
    """
    levels = [_integer(level, 1, "Factor levels") for level in _sample_vector(levels, "Levels").ravel()]
    if not levels:
        raise ValueError("Supply at least one factor")
    rows = np.arange(prod(levels), dtype=np.int64)
    strides = [prod(levels[:index]) for index in range(len(levels))]
    return (rows[:, None] // strides) % levels + 1


def bbdesign(n, *, Center=None, nargout=1):
    """Build a Box-Behnken design with signed factor pairs and center runs.

    A second result gives the block labels for the unblocked design.

    Example: bbdesign(3, Center=4, nargout=2)
    """
    count = _integer(n, 3, "Number of factors")
    center = (3 if count <= 4 else 6) if Center is None else _integer(Center, 0, "Center runs")
    pairs = list(combinations(range(count), 2))
    design = np.zeros((4 * len(pairs) + center, count))
    levels = 2. * ff2n(2) - 1
    for number, pair in enumerate(pairs):
        design[number * 4:(number + 1) * 4, pair] = levels
    return _outputs(nargout, design, np.ones((len(design), 1), dtype=int))


def _fractional_cube(count, fraction):
    independent = count - fraction
    signs = 2. * ff2n(independent) - 1
    if not fraction:
        return signs
    if fraction == 1:
        return np.column_stack((signs, signs.prod(axis=1)))
    projected = []
    relations = [(0, 0)]
    for _ in range(fraction):
        mask = max(range(1, 1 << independent), key=lambda candidate: min(
            (candidate ^ relation).bit_count() + length for relation, length in relations))
        columns = [j for j in range(independent) if mask & (1 << j)]
        projected.append(signs[:, columns].prod(axis=1))
        relations.extend([(relation ^ mask, length + 1) for relation, length in relations])
    return np.column_stack((signs, *projected))


def ccdesign(n, *, Center="orthogonal", Fraction=None, Type="circumscribed", nargout=1):
    """Return cube, axial and center runs of a central composite design.

    Support full or regular fractional cubes and orthogonal or explicit
    center counts. Type selects circumscribed, inscribed or faced.

    Example: ccdesign(3, Type="faced", nargout=2)
    """
    width = _integer(n, 2, "Number of factors")
    if width > 26:
        raise ValueError("Use from two through 26 factors")
    default = next((value for bound, value in ((4, 0), (7, 1), (9, 2), (10, 3), (11, 4), (26, 0))
                    if width <= bound))
    fraction = default if Fraction is None else _integer(Fraction, 0, "Fraction")
    if fraction > (1 if width > 11 else default):
        raise ValueError("The fraction index exceeds the design allowed for this factor count")
    cube = _fractional_cube(width, fraction)
    distance = len(cube)**.25
    if Type not in ("circumscribed", "inscribed", "faced"):
        raise ValueError("Use circumscribed, inscribed, or faced as Type")
    axis = np.repeat(np.eye(width), 2, axis=0) * np.tile((-1, 1), width)[:, None]
    if Type == "inscribed":
        cube /= distance
    elif Type == "circumscribed":
        axis *= distance
    if Center == "orthogonal":
        centers = max(0, int(np.ceil(4 * np.sqrt(len(cube)) + 4 - 2 * width)))
    else:
        centers = _integer(Center, 0, "Center runs")
    design = np.vstack((cube, axis, np.zeros((centers, width))))
    first = int(round(centers * len(cube) / (len(cube) + len(axis))))
    blocks = np.repeat([1, 2, 1, 2], [len(cube), len(axis), first, centers - first])
    return _outputs(nargout, design, blocks[:, None])


def _smooth(flag):
    if flag not in ("on", "off"):
        raise ValueError("Smooth must be on or off")
    return flag == "on"


def lhsdesign(n, p, *, Smooth="on", Criterion="maximin", Iterations=5, seed=None):
    """Sample each probability stratum once per column in a Latin hypercube.

    Choose no optimization, maximum minimum distance or minimum squared
    correlation. Supply a seed for reproducibility.

    Example: lhsdesign(5, 3, Smooth="off", seed=42)
    """
    from scipy.spatial.distance import pdist

    size = _integer(n, 1, "Number of runs")
    width = _integer(p, 1, "Number of variables")
    tries = _integer(Iterations, 1, "Iterations")
    smooth = _smooth(Smooth)
    if Criterion not in ("maximin", "correlation", "none"):
        raise ValueError("Use maximin, correlation, or none as Criterion")
    rng = np.random.default_rng(seed)
    best, best_score = None, -np.inf
    for _ in range(1 if Criterion == "none" else tries):
        strata = np.column_stack([rng.permutation(size) for _ in range(width)])
        jitter = rng.random((size, width)) if smooth and Criterion != "correlation" else .5
        candidate = (strata + jitter) / size
        score = 0.
        if size > 1 and Criterion == "maximin":
            score = pdist(candidate, "sqeuclidean").min()
        elif size > 1 and width > 1 and Criterion == "correlation":
            score = -np.sum(np.corrcoef(candidate, rowvar=False)**2)
        if score > best_score:
            best, best_score = candidate, score
    return best


def lhsnorm(mu, sigma, n, Smooth="on", *, seed=None, nargout=1):
    """Sample a multivariate normal with stratified marginal probabilities.

    Stratify the marginal ranks of a normally distributed source sample.
    Use nargout=2 to also return the source sample.

    Example: lhsnorm([0, 4], [[1, .6], [.6, 2]], 10, "off", seed=42, nargout=2)
    """
    from scipy.special import ndtri

    mean = _sample_vector(mu, "Mean").astype(float).ravel()
    covariance = _symmetric_matrix(sigma, "Covariance")
    count = _integer(n, 0, "Number of samples")
    smooth = _smooth(Smooth)
    if len(mean) != len(covariance) or not len(mean) or not np.all(np.isfinite(mean)):
        raise ValueError("Supply a finite mean for each covariance row")
    generator = np.random.default_rng(seed)
    source = generator.multivariate_normal(mean, covariance, count, check_valid="raise")
    if not count:
        return _outputs(nargout, source.copy(), source)
    order = np.argsort(np.argsort(source, axis=0, kind="stable"), axis=0, kind="stable")
    jitter = generator.random(source.shape) if smooth else .5
    probability = np.clip((order + jitter) / count, np.finfo(float).tiny, np.nextafter(1., 0.))
    result = mean + ndtri(probability) * np.sqrt(np.maximum(np.diag(covariance), 0))
    return _outputs(nargout, result, source)


def _model_exponents(model, width):
    if not isinstance(model, str):
        terms = np.atleast_2d(_numeric_array(model, "Exponent table"))
        if terms.ndim != 2 or terms.shape[1] != width or not np.all(np.isfinite(terms) & (terms >= 0) & (terms == np.floor(terms))):
            raise ValueError("Supply one nonnegative integer exponent per predictor in each term")
        return terms
    if model not in ("linear", "additive", "interactions", "quadratic", "purequadratic"):
        raise ValueError("Use a supported named polynomial model or a numeric exponent table")
    units = np.eye(width, dtype=int)
    terms = [np.zeros(width, dtype=int), *units]
    if model in ("interactions", "quadratic"):
        terms.extend(units[i] + units[j] for i, j in combinations(range(width), 2))
    if model in ("quadratic", "purequadratic"):
        terms.extend(units * 2)
    return terms


def x2fx(X, modelspec="linear", CategoricalPredictors=None, CategoricalLevels=None):
    """Expand predictors into named polynomial terms or an exponent matrix.

    Categorical predictors use one-based column indices. Each gets
    indicator columns for all levels except the last reference level.

    Example: x2fx([[1, 10], [4, 20], [8, 10], [16, 20]], "quadratic")
    """
    data = _observations(X)
    rows, columns = data.shape
    indices = [] if CategoricalPredictors is None else [
        _integer(value, 1, "Categorical predictor") - 1
        for value in _sample_vector(CategoricalPredictors, "Categorical predictors").ravel()]
    if len(set(indices)) != len(indices) or any(index >= columns for index in indices):
        raise ValueError("Categorical predictors must be distinct existing columns")
    if CategoricalLevels is None:
        levels = [np.unique(data[:, index]) for index in indices]
    else:
        amounts = [_integer(value, 1, "Categorical level count")
                   for value in _sample_vector(CategoricalLevels, "Categorical levels").ravel()]
        if len(amounts) != len(indices):
            raise ValueError("Supply one level count per categorical predictor")
        levels = [np.arange(1, count + 1) for count in amounts]
    categorical = dict(zip(indices, levels))
    for index, labels in categorical.items():
        if not np.all(np.isin(data[:, index], labels)):
            raise ValueError("Categorical values must match the declared levels")
    design = []
    for term in _model_exponents(modelspec, columns):
        if isinstance(modelspec, str) and any(term[index] > 1 for index in indices):
            continue
        result = np.ones((rows, 1))
        for index in np.flatnonzero(term):
            if index in categorical:
                effects = data[:, index, None] == categorical[index][None, :-1]
            else:
                effects = np.power(data[:, index, None], term[index])
            result = (result[:, :, None] * effects[:, None, :]).reshape(rows, result.shape[1] * effects.shape[1])
        design.append(result)
    return np.column_stack(design) if design else np.empty((rows, 0))
