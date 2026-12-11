"""Paired resampling and cross-validation for dense observation arrays."""

from dataclasses import dataclass

import numpy as np

from .catalog import _integer
from .statistical_groups import _labels
from .statistical_learning import _hypothesis_options, _outputs, _sample_vector
from .statistical_multivariate import _rng
from .statistics import _numeric_array


def _paired_data(data):
    if not data:
        raise ValueError("Supply at least one observation array")
    arrays = tuple(np.atleast_1d(value) for value in data)
    lengths = [len(value) for value in arrays]
    if not lengths[0] or any(length != lengths[0] for length in lengths[1:]):
        raise ValueError("Observation arrays must have equal nonempty first dimensions")
    return arrays


def _statistic(fun, inputs):
    value = _numeric_array(fun(*inputs), "Callback statistic").ravel(order="F")
    if not value.size or not np.isfinite(value).all():
        raise ValueError("Callback must return a nonempty finite real statistic")
    return value


def _replicated_stats(fun, arrays, selections):
    if not callable(fun):
        raise ValueError("Supply a callable statistic")
    results = [_statistic(fun, (array[indices] for array in arrays)) for indices in selections]
    if any(result.shape != results[0].shape for result in results[1:]):
        raise ValueError("Callback result size must be constant across samples")
    return np.vstack(results)


def bootstrp(nboot, bootfun, *data, weights=None, seed=None, nargout=1):
    """Evaluate a Python statistic on paired bootstrap draws of observation rows.

    An optional second output gives one-based draw indices in columns.

    Example: stats = bootstrp(10, lambda x: mean(x), [1, 2, 5], seed=2)
    """
    arrays = _paired_data(data)
    count = _integer(nboot, 1, "Bootstrap replicate count")
    length = len(arrays[0])
    generator = _rng(seed)
    p = None
    if weights is not None:
        p = _sample_vector(weights, "Weights").astype(float)
        if len(p) != length or not np.all(np.isfinite(p) & (p >= 0)) or p.max(initial=0) == 0:
            raise ValueError("Supply a nonnegative weight per row and at least one positive weight")
        p = p / p.max()
        p /= p.sum()
    indices = generator.choice(length, size=(count, length), p=p)
    return _outputs(nargout, _replicated_stats(bootfun, arrays, indices), indices.T + 1)


def jackknife(jackfun, *data):
    """Evaluate a Python statistic after omitting each observation row in turn.

    Example: jackknife(lambda x: mean(x), [1, 2, 5])
    """
    arrays = _paired_data(data)
    length = len(arrays[0])
    if length < 2:
        raise ValueError("Jackknife requires at least two observations")
    indices = np.arange(length)
    return _replicated_stats(jackfun, arrays, (indices[indices != i] for i in indices))


def bootci(nboot, bootfun, *data, type="bca", alpha=0.05, weights=None, seed=None, nargout=1):
    """Compute bootstrap confidence limits for one or more real statistics.

    Supports bias-corrected accelerated ('bca'), percentile ('per'), and
    normal approximation ('norm'). The optional second output is bootstat.

    Example: ci = bootci(80, lambda x: mean(x), [1, 2, 5, 7], type='per', seed=2)
    """
    from scipy.special import ndtr, ndtri

    alpha = _hypothesis_options(alpha, "both")
    count = _integer(nboot, 2, "Bootstrap replicate count")
    if not isinstance(type, str) or type not in ("bca", "per", "norm"):
        raise ValueError("Type must be 'bca', 'per', or 'norm'")
    samples = _paired_data(data)
    stats = bootstrp(count, bootfun, *samples, weights=weights, seed=seed)
    probs = np.array([alpha / 2, 1 - alpha / 2])
    if type == "per":
        limits = np.quantile(stats, probs, axis=0)
    else:
        observed = _statistic(bootfun, samples)
        if observed.size != stats.shape[1]:
            raise ValueError("Callback result size must be constant")
        normal = ndtri(probs)[:, None]
        if type == "norm":
            limits = 2 * observed - stats.mean(axis=0) + normal * stats.std(axis=0, ddof=1)
        else:
            leaveone = jackknife(bootfun, *samples)
            delta = leaveone.mean(axis=0) - leaveone
            maximum = np.max(abs(delta), axis=0)
            delta = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 0)
            denominator = 6 * np.sum(delta**2, axis=0)**1.5
            acceleration = np.divide(np.sum(delta**3, axis=0), denominator,
                                     out=np.zeros_like(denominator), where=denominator > 0)
            frac = (np.count_nonzero(stats < observed, axis=0) + np.count_nonzero(stats == observed, axis=0) / 2) / count
            bias = ndtri(np.clip(frac, 0.5 / count, 1 - 0.5 / count))
            adjusted = bias + normal
            with np.errstate(divide="ignore", invalid="ignore"):
                quantiles = ndtr(bias + adjusted / (1 - acceleration * adjusted))
            limits = np.column_stack([np.quantile(column, np.sort(q)) for column, q in zip(stats.T, quantiles.T)])
    return _outputs(nargout, limits, stats)


@dataclass(frozen=True)
class CVPartition:
    """Holdout or fold assignments and one-based train/test mask access."""

    _assignment: np.ndarray
    num_test_sets: int
    type: str

    @property
    def num_observations(self):
        return self._assignment.size

    @property
    def test_size(self):
        return np.bincount(self._assignment[self._assignment >= 0], minlength=self.num_test_sets)

    @property
    def train_size(self):
        if self.type == "resubstitution":
            return self.test_size
        return self.num_observations - self.test_size

    def test(self, i=1):
        """Return the logical test mask for one one-based fold index."""
        fold = _integer(i, 1, "Fold index") - 1
        if fold >= self.num_test_sets:
            raise ValueError("Fold index exceeds the number of test sets")
        return (self._assignment == fold)[:, None]

    def training(self, i=1):
        """Return the logical training mask for a one-based fold index."""
        mask = self.test(i)
        return mask if self.type == "resubstitution" else ~mask


def cvpartition(group_or_n, *, kfold=None, holdout=None, leaveout=False,
                resubstitution=False, stratify=True, seed=None):
    """Partition observations into stratified folds, holdout, or leave-one-out.

    Supply a count or a vector of known group labels. The returned partition
    exposes training(i) and test(i) masks indexed from one.

    Example: cvpartition(10, kfold=5, seed=2).test(1)
    """
    if not all(isinstance(flag, (bool, np.bool_)) for flag in (leaveout, resubstitution, stratify)):
        raise ValueError("Leaveout, resubstitution and stratify must be boolean")
    if sum((kfold is not None, holdout is not None, leaveout, resubstitution)) > 1:
        raise ValueError("Choose one partition type")
    supplied = np.asarray(group_or_n)
    if supplied.ndim == 0:
        count = _integer(supplied.item(), 1, "Observation count")
        groups = [np.arange(count)]
    else:
        codes, names, _ = _labels(group_or_n)
        if not codes.size or (codes < 0).any():
            raise ValueError("Supply complete group labels")
        count = len(codes)
        groups = [np.flatnonzero(codes == i) for i in range(len(names))] if stratify else [np.arange(count)]
    if resubstitution:
        return CVPartition(np.zeros(count, dtype=np.intp), 1, "resubstitution")
    if count < 2:
        raise ValueError("At least two observations are required for validation")
    if leaveout:
        return CVPartition(np.arange(count), count, "leaveout")
    generator = _rng(seed)
    assignment = np.full(count, -1, dtype=np.intp)
    if holdout is not None:
        value = _numeric_array(holdout, "Holdout")
        if value.ndim or not np.isfinite(value) or value <= 0:
            raise ValueError("Holdout must be a positive fraction or count")
        if value < 1:
            target = min(count - 1, max(1, int(np.floor(float(value) * count + 0.5))))
        else:
            target = _integer(float(value), 1, "Holdout count")
        if target >= count:
            raise ValueError("Holdout count must be smaller than the observation count")
        sizes = np.array([len(group) for group in groups]) * (target / count)
        allocated = np.floor(sizes).astype(np.intp)
        order = np.argsort(allocated - sizes, kind="stable")
        allocated[order[:target - allocated.sum()]] += 1
        for group, amount in zip(groups, allocated):
            assignment[generator.permutation(group)[:amount]] = 0
        return CVPartition(assignment, 1, "holdout")
    folds = min(10, count) if kfold is None else _integer(kfold, 2, "KFold")
    if folds > count:
        raise ValueError("KFold cannot exceed the observation count")
    offset = 0
    for group in groups:
        assignment[generator.permutation(group)] = (np.arange(len(group)) + offset) % folds
        offset += len(group)
    return CVPartition(assignment, folds, "kfold")


def _resolve_partition(cv, count, seed):
    if isinstance(cv, CVPartition):
        if cv.num_observations != count:
            raise ValueError("Partition size must match the observation count")
        return cv
    if isinstance(cv, str) and cv == "resubstitution":
        return cvpartition(count, resubstitution=True)
    return cvpartition(count, kfold=cv, seed=seed)


def crossval(criterion, *data, predfun=None, cv=None, seed=None):
    """Evaluate a Python function across splits or estimate MSE/misclassification.

    Generic callbacks receive all training arrays followed by all test arrays.
    For 'mse' or 'mcr', predfun receives Xtrain, Ytrain, and Xtest.

    Example: crossval('mse', [1, 2, 3, 4], [1, 2, 3, 4], predfun=lambda x, y, z: z, cv=2, seed=2)
    """
    arrays = _paired_data(data)
    partition = _resolve_partition(cv, len(arrays[0]), seed)
    if callable(criterion):
        if predfun is not None:
            raise ValueError("Predfun applies only to the built-in loss criteria")
        output = []
        for fold in range(1, partition.num_test_sets + 1):
            train, test = partition.training(fold).ravel(), partition.test(fold).ravel()
            output.append(_statistic(criterion, [array[train] for array in arrays] + [array[test] for array in arrays]))
        if any(row.shape != output[0].shape for row in output[1:]):
            raise ValueError("Callback result size must be constant across folds")
        return np.vstack(output)
    if not isinstance(criterion, str) or criterion not in ("mse", "mcr") or not callable(predfun) or len(arrays) != 2:
        raise ValueError("Supply a callback, or a supported criterion with X, Y and predfun")
    x, y = arrays
    error, count = 0.0, 0
    for fold in range(1, partition.num_test_sets + 1):
        train, test = partition.training(fold).ravel(), partition.test(fold).ravel()
        target = y[test]
        predicted = np.asarray(predfun(x[train], y[train], x[test]))
        if predicted.size != target.size:
            raise ValueError("Predfun must predict one value per held-out response")
        if criterion == "mse":
            delta = _numeric_array(predicted, "Predictions").astype(float).ravel() - target.astype(float).ravel()
            error += np.sum(delta**2)
        else:
            error += np.count_nonzero(predicted.ravel() != target.ravel())
        count += target.size
    return float(error / count)
