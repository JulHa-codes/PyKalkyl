"""Dense numeric classifiers with local prediction methods."""

from dataclasses import dataclass

import numpy as np

from .catalog import _integer
from .statistical_groups import _labels
from .statistical_learning import _observations, _outputs, _sample_vector
from .statistical_neighbors import _distance_data, knnsearch
from .statistics import _numeric_array


def _classifier_data(x, y, prior, weights):
    values = _observations(x, column_vector=True)
    codes, _, names = _labels(y)
    if len(codes) != len(values):
        raise ValueError("Supply one label per observation")
    w = np.ones(len(values)) if weights is None else _sample_vector(weights, "Weights").astype(float)
    if len(w) != len(values) or not np.all(np.isfinite(w) & (w >= 0)):
        raise ValueError("Supply a finite nonnegative weight per observation")
    complete = (codes >= 0) & ~np.isnan(values).any(axis=1) & (w > 0)
    values, codes, w = values[complete], codes[complete], w[complete]
    classes, codes = np.unique(codes, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Two or more classes with complete data are required")
    class_names = names[classes]
    w /= w.max()
    counts = np.bincount(codes, weights=w, minlength=len(classes))
    if isinstance(prior, str):
        if prior not in ("empirical", "uniform"):
            raise ValueError("Prior must be 'empirical', 'uniform', or a probability vector")
        probabilities = counts if prior == "empirical" else np.ones_like(counts)
    else:
        probabilities = _sample_vector(prior, "Prior").astype(float)
        if probabilities.size != counts.size or not np.all(np.isfinite(probabilities) & (probabilities > 0)):
            raise ValueError("Supply a finite positive prior for each class")
    probabilities = probabilities / probabilities.max()
    probabilities /= probabilities.sum()
    return values, codes, w, class_names, probabilities, counts


def _prediction(x, predictors):
    query = _observations(x, "Predictors", column_vector=predictors == 1)
    if query.shape[1] != predictors:
        raise ValueError("Predictor count does not match the classifier")
    return query, ~np.isnan(query).any(axis=1)


def _classification_output(scores, class_names, indices, nargout):
    labels = np.empty((len(scores), 1), dtype=object)
    labels[:, 0] = None
    valid = indices >= 0
    labels[valid, 0] = class_names[indices[valid]]
    return _outputs(nargout, labels, scores)


@dataclass(frozen=True)
class KNNClassifier:
    """Local k-nearest-neighbor classifier for dense predictors."""

    _x: np.ndarray
    _codes: np.ndarray
    _weights: np.ndarray
    _center: np.ndarray
    _scale: np.ndarray
    classes: np.ndarray
    num_neighbors: int
    distance: str
    dist_parameter: object
    distance_weight: str
    include_ties: bool
    break_ties: str

    def predict(self, xnew, *, nargout=1):
        query, complete = _prediction(xnew, self._x.shape[1])
        scores = np.full((len(query), len(self.classes)), np.nan)
        winner = np.full(len(query), -1, dtype=np.intp)
        query = (query[complete] - self._center) / self._scale
        indices, distances = knnsearch(self._x, query, k=self.num_neighbors, distance=self.distance,
                                       dist_parameter=self.dist_parameter, include_ties=self.include_ties, nargout=2)
        for row, selected, metric in zip(np.flatnonzero(complete), indices, distances):
            valid = np.isfinite(selected)
            selected, metric = selected[valid].astype(np.intp) - 1, metric[valid]
            if not len(selected):
                continue
            if self.distance_weight == "equal":
                mass = self._weights[selected]
            elif np.any(metric == 0):
                mass = (metric == 0) * self._weights[selected]
            else:
                exponent = 2 if self.distance_weight == "squaredinverse" else 1
                mass = (metric.min() / metric)**exponent * self._weights[selected]
            votes = np.bincount(self._codes[selected], weights=mass, minlength=len(self.classes))
            if votes.sum() == 0:
                continue
            scores[row] = votes / votes.sum()
            tied = votes == votes.max()
            if self.break_ties == "smallest":
                winner[row] = np.argmax(tied)
            else:
                near_codes = self._codes[selected]
                winner[row] = near_codes[tied[near_codes]][0]
        return _classification_output(scores, self.classes, winner, nargout)


def fitcknn(x, y, *, num_neighbors=1, distance="euclidean", dist_parameter=None, standardize=False,
            distance_weight="equal", include_ties=False, break_ties="smallest", prior="empirical", weights=None):
    """Fit a numeric k-nearest-neighbor classifier. Use model.predict(new_x).

    Accepts PyKalkyl pairwise metrics, empirical or supplied class priors,
    and uniform or inverse-distance votes. Predict can also return scores.

    Example: fitcknn([0, 1, 9, 10], ['a', 'a', 'b', 'b']).predict([2, 8])
    """
    if not all(isinstance(flag, (bool, np.bool_)) for flag in (standardize, include_ties)):
        raise ValueError("Standardize and IncludeTies must be boolean")
    if distance_weight not in ("equal", "inverse", "squaredinverse") or break_ties not in ("smallest", "nearest"):
        raise ValueError("Unsupported distance weighting or tie rule")
    values, codes, w, classes, priors, counts = _classifier_data(x, y, prior, weights)
    k = _integer(num_neighbors, 1, "Number of neighbors")
    if k > len(values):
        raise ValueError("Too many neighbors for the complete observations")
    center, scale = np.zeros(values.shape[1]), np.ones(values.shape[1])
    if standardize:
        center = np.average(values, weights=w, axis=0)
        scale = np.sqrt(np.average((values - center)**2, weights=w, axis=0))
        scale = np.where(scale > 0, scale, 1)
    stored = (values - center) / scale
    _distance_data(stored, stored[:0], distance, dist_parameter)
    return KNNClassifier(stored, codes, w * (priors / counts)[codes], center, scale, classes,
                         k, distance, dist_parameter, distance_weight, include_ties, break_ties)


@dataclass(frozen=True)
class GaussianClassifier:
    """Local Gaussian classifier, with full or diagonal class covariance."""

    classes: np.ndarray
    prior: np.ndarray
    means: np.ndarray
    _factors: np.ndarray

    def predict(self, xnew, *, nargout=1):
        from scipy.linalg import solve_triangular
        from scipy.special import softmax

        query, complete = _prediction(xnew, self.means.shape[1])
        log_probability = np.empty((np.count_nonzero(complete), len(self.classes)))
        for cls, (mu, factor) in enumerate(zip(self.means, self._factors)):
            delta = solve_triangular(factor, (query[complete] - mu).T, lower=True, check_finite=False)
            log_probability[:, cls] = (np.log(self.prior[cls]) - np.log(np.diag(factor)).sum()
                                       - 0.5 * np.sum(delta**2, axis=0))
        scores = np.full((len(query), len(self.classes)), np.nan)
        winner = np.full(len(query), -1, dtype=np.intp)
        scores[complete] = softmax(log_probability, axis=1)
        winner[complete] = np.argmax(log_probability, axis=1)
        return _classification_output(scores, self.classes, winner, nargout)


def _class_moments(values, codes, weights, counts):
    nclasses = len(counts)
    predictors = values.shape[1]
    means = np.empty((nclasses, predictors))
    squares = np.empty((nclasses, predictors, predictors))
    df = np.empty(nclasses)
    for index in range(nclasses):
        sample = values[codes == index]
        weight = weights[codes == index]
        mean = np.average(sample, weights=weight, axis=0)
        means[index] = mean
        residual = (sample - mean) * np.sqrt(weight)[:, None]
        squares[index] = residual.T @ residual
        df[index] = counts[index] - (weight @ weight) / counts[index]
    return means, squares, df


def _gaussian_classifier(classes, priors, means, covariance):
    try:
        factors = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        raise ValueError("Each fitted class covariance must be positive definite") from None
    return GaussianClassifier(classes, priors, means, factors)


def fitcnb(x, y, *, prior="empirical", weights=None):
    """Fit Gaussian naive Bayes with conditionally independent numeric predictors.

    Returns a local classifier. Predict can return labels and probabilities.

    Example: fitcnb([0, 1, 9, 10], ['a', 'a', 'b', 'b']).predict([2, 8])
    """
    values, codes, w, classes, priors, counts = _classifier_data(x, y, prior, weights)
    means, squares, _ = _class_moments(values, codes, w, counts)
    variances = np.diagonal(squares, axis1=1, axis2=2) / counts[:, None]
    cov = np.eye(values.shape[1])[None, :, :] * variances[:, None, :]
    return _gaussian_classifier(classes, priors, means, cov)


def fitcdiscr(x, y, *, discrim_type="linear", gamma=0, prior="empirical", weights=None):
    """Fit linear or quadratic discriminant analysis for numeric predictors.

    Supports diagonal covariance variants and optional linear shrinkage.
    The classifier's predict method returns labels and optional probabilities.

    Example: fitcdiscr([0, 1, 9, 10], ['a', 'a', 'b', 'b']).predict([2, 8])
    """
    if not isinstance(discrim_type, str) or discrim_type not in ("linear", "quadratic", "diaglinear", "diagquadratic"):
        raise ValueError("Use linear, quadratic, diaglinear, or diagquadratic discrimination")
    values, codes, w, classes, priors, counts = _classifier_data(x, y, prior, weights)
    means, squares, df = _class_moments(values, codes, w, counts)
    amount = _numeric_array(gamma, "Gamma")
    if amount.ndim or not 0 <= amount <= 1 or (amount != 0 and discrim_type != "linear"):
        raise ValueError("Linear discriminant shrinkage Gamma must be in [0, 1]")
    if discrim_type.endswith("quadratic"):
        if np.any(df <= 0):
            raise ValueError("Quadratic discrimination needs multiple samples per class")
        covariance = squares / df[:, None, None]
    else:
        if df.sum() <= 0:
            raise ValueError("Pooled covariance requires positive residual degrees of freedom")
        pooled = squares.sum(axis=0) / df.sum()
        covariance = np.broadcast_to(pooled, squares.shape)
    diagonals = covariance * np.eye(values.shape[1])
    if discrim_type.startswith("diag"):
        covariance = diagonals
    elif amount:
        covariance = (1 - amount) * covariance + amount * diagonals
    return _gaussian_classifier(classes, priors, means, covariance)
