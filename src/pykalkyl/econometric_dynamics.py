"""Impulse responses, variance decompositions and Markov chain diagnostics."""

from collections import deque
from math import gcd

import numpy as np

from .catalog import _integer
from .statistical_descriptive import _symmetric_matrix


def _lag_matrix(coefficients):
    values = np.asarray(coefficients)
    if values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
        raise ValueError("AR and MA coefficients must be finite and real")
    if values.ndim < 2 or (values.ndim == 2 and 1 in values.shape):
        return values.reshape(-1, 1, 1)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ValueError("Supply a scalar coefficient vector or a stack of square lag matrices")
    return values


def _arma_response(ar0, ma0, num_obs, covariance):
    ar, ma = _lag_matrix(ar0), _lag_matrix(ma0)
    dimensions = {lag.shape[-1] for lag in (ar, ma) if lag.size}
    if len(dimensions) > 1:
        raise ValueError("The AR and MA lag matrices must use the same response dimension")
    if covariance is None:
        matrix = np.eye(next(iter(dimensions), 1))
    else:
        matrix = _symmetric_matrix(np.atleast_2d(covariance), "Innovation covariance")
        if dimensions and len(matrix) not in dimensions:
            raise ValueError("The innovation covariance must match the lag matrices")
    if not matrix.size:
        raise ValueError("Supply a nonempty innovation covariance")
    try:
        factor = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("Innovation covariance must be positive definite") from error
    length = _integer(num_obs, 1, "Number of periods")
    response = np.zeros((length, len(matrix), len(matrix)))
    response[0] = np.eye(len(matrix))
    for time in range(1, length):
        if time <= len(ma):
            response[time] = ma[time - 1]
        for lag in range(min(time, len(ar))):
            response[time] += ar[lag] @ response[time - lag - 1]
    if not np.isfinite(response).all():
        raise ValueError("The impulse response exceeds the numerical range")
    return response, matrix, factor


def _shock(covariance, lower, method):
    if method == "orthogonalized":
        return lower
    if method == "generalized":
        return covariance / np.sqrt(np.diag(covariance))
    raise ValueError("Use orthogonalized or generalized as Method")


def _impulse_layout(result):
    return result[:, :, 0] if result.shape[-1] == 1 else np.swapaxes(result, 1, 2)


def armairf(ar0, ma0, *, NumObs=20, InnovCov=None, Method="orthogonalized"):
    """Return impulse responses for a reduced-form numeric ARMA or VARMA.

    Provide scalar lag vectors or lag-first stacks of coefficient matrices.
    Output is indexed by time, shocked variable and responding variable,
    or a column for a single series. Period zero is included.

    Example: armairf([.6], [.2], NumObs=5)
    """
    response, matrix, factor = _arma_response(ar0, ma0, NumObs, InnovCov)
    return _impulse_layout(response @ _shock(matrix, factor, Method))


def armafevd(ar0, ma0, *, NumObs=20, InnovCov=None, Method="orthogonalized"):
    """Return forecast-error variance contributions of ARMA innovations.

    Numeric reduced-form coefficients use the same layout as armairf.
    The generalized contributions use each forecast's total variance
    and need not sum to one with correlated innovations.

    Example: armafevd([[[.7, .25], [0, .4]]], [], NumObs=4)
    """
    response, matrix, factor = _arma_response(ar0, ma0, NumObs, InnovCov)
    terms = np.cumsum((response @ _shock(matrix, factor, Method))**2, axis=0)
    total = np.cumsum(np.sum((response @ factor)**2, axis=2), axis=0)
    return _impulse_layout(terms / total[:, :, None])


def _transition_matrix(values):
    matrix = np.asarray(values)
    if (matrix.ndim != 2 or not matrix.size or matrix.dtype.kind not in "iuf"
            or not np.all(np.isfinite(matrix) & (matrix >= 0))):
        raise ValueError("Supply a finite, nonnegative probability matrix")
    precision = np.finfo(matrix.dtype).eps if matrix.dtype.kind == "f" else 0.
    matrix = matrix.astype(float, copy=False)
    totals = matrix.sum(axis=1, keepdims=True)
    if not np.allclose(totals, 1, rtol=max(2 * precision, 1e-10), atol=1e-12):
        raise ValueError("Each probability row must sum to one")
    return matrix / totals


def _transition_graph(mc):
    matrix = _transition_matrix(mc)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("The state transition matrix must be square")
    return matrix > 0


def _strongly_connected(graph):
    from scipy.sparse.csgraph import connected_components

    return connected_components(graph, directed=True, connection="strong", return_labels=False) == 1


def isreducible(mc):
    """Check whether a numeric finite-state transition matrix is reducible.

    Example: isreducible([[1, 0], [.4, .6]])
    """
    return not _strongly_connected(_transition_graph(mc))


def isergodic(mc):
    """Check whether a finite-state transition matrix is irreducible and aperiodic.

    Example: isergodic([[.75, .25], [.4, .6]])
    """
    graph = _transition_graph(mc)
    if not _strongly_connected(graph):
        return False
    start = 0
    distances = [-1] * len(graph)
    distances[start] = 0
    frontier = deque([start])
    period = 0
    while frontier:
        i = frontier.popleft()
        for j in np.flatnonzero(graph[i]):
            if distances[j] == -1:
                distances[j] = distances[i] + 1
                frontier.append(j)
            period = gcd(period, distances[i] + 1 - distances[j])
        if period == 1:
            return True
    return period == 1
