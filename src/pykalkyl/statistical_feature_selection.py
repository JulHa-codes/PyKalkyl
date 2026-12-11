"""Principal-component reconstruction and greedy feature selection."""

import numpy as np

from .catalog import _integer
from .statistical_learning import _observations, _outputs, pca
from .statistical_resampling import _resolve_partition, crossval
from .statistics import _numeric_array


def pcares(x, num_components, *, nargout=1):
    """Return PCA truncation residuals and optional reconstructed observations.

    Uses centered PCA over complete rows and permits retaining zero components.

    Example: residual, reconstructed = pcares([[0, 0], [1, 2], [2, 4]], 1, nargout=2)
    """
    values = _observations(x)
    present = ~np.isnan(values).any(axis=1)
    if np.count_nonzero(present) < 2:
        raise ValueError("At least two complete observations are required")
    count = _integer(num_components, 0, "Components")
    if count > min(values.shape[1], np.count_nonzero(present) - 1):
        raise ValueError("Too many components for available complete data")
    reconstructed = np.full_like(values, np.nan)
    mean = values[present].mean(axis=0)
    if count:
        coefficients, scores = pca(values[present], num_components=count, nargout=2)
        reconstructed[present] = scores @ coefficients.T + mean
    else:
        reconstructed[present] = mean
    return _outputs(nargout, values - reconstructed, reconstructed)


def _feature_flags(value, features, label):
    selected = np.zeros(features, dtype=bool)
    if value is None:
        return selected
    data = _numeric_array(value, label)
    if data.dtype.kind == "b":
        if data.size != features:
            raise ValueError(f"{label} needs one flag per feature")
        return data.ravel().copy()
    for raw in data.ravel():
        i = _integer(raw, 1, label) - 1
        if i >= features:
            raise ValueError(f"{label} has an out-of-range feature index")
        selected[i] = True
    return selected


def sequentialfs(fun, x, y=None, *, cv=None, direction="forward", n_features=None, keep_in=None, keep_out=None,
                 null_model=False, tolerance=1e-6, seed=None, nargout=1):
    """Select dense feature columns using a cross-validated Python loss callback.

    Use forward or backward selection, mandatory/excluded columns, and an
    optional target size. The second result records visited masks and losses.

    Example: selected = sequentialfs(lambda a,b,c,d: sum((d-c[:,0])**2), [[1,3],[2,3],[3,3],[4,3]], [1,2,3,4], n_features=1, cv=2, seed=3)
    """
    values = _observations(x)
    if not callable(fun) or not isinstance(direction, str) or direction not in ("forward", "backward"):
        raise ValueError("Supply a loss callback and forward or backward direction")
    if not isinstance(null_model, (bool, np.bool_)):
        raise ValueError("NullModel must be boolean")
    tol = _numeric_array(tolerance, "Tolerance")
    if tol.ndim or not np.isfinite(tol) or tol < 0:
        raise ValueError("Tolerance must be a finite nonnegative scalar")
    include = _feature_flags(keep_in, values.shape[1], "KeepIn")
    exclude = _feature_flags(keep_out, values.shape[1], "KeepOut")
    if np.any(include & exclude):
        raise ValueError("KeepIn and KeepOut must be disjoint")
    forward = direction == "forward"
    selected = include.copy() if forward else ~exclude
    maximum = int(np.count_nonzero(~exclude))
    minimum = max(int(np.count_nonzero(include)), 0 if null_model else 1)
    if maximum < minimum:
        raise ValueError("No feasible feature subsets")
    target = None if n_features is None else _integer(n_features, minimum, "Number of features")
    if target is not None and target > maximum:
        raise ValueError("Target feature count exceeds the number available")
    partition = _resolve_partition(cv, len(values), seed)
    response = () if y is None else (y,)

    def evaluate(mask):
        losses = crossval(fun, values[:, mask], *response, cv=partition)
        if losses.shape[1] != 1:
            raise ValueError("Feature-selection criterion must return one scalar")
        return float(losses.sum() / partition.test_size.sum())

    masks, scores = [], []
    if selected.any() or null_model:
        masks.append(selected.copy())
        scores.append(evaluate(selected))
    while target is None or selected.sum() != target:
        allowed = ~selected & ~exclude if forward else selected & ~include
        if not allowed.any() or (not forward and selected.sum() <= minimum):
            break
        candidates = []
        for index in np.flatnonzero(allowed):
            mask = selected.copy()
            mask[index] = forward
            candidates.append((evaluate(mask), mask))
        loss, chosen = min(candidates, key=lambda entry: entry[0])
        if target is None and scores and loss >= scores[-1] - float(tol):
            break
        selected = chosen
        masks.append(selected.copy())
        scores.append(loss)
    return _outputs(nargout, selected[None, :], {"In": np.asarray(masks), "Crit": np.asarray(scores)[:, None]})
