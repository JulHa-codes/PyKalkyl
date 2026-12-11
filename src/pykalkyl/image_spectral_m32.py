"""M32 hyperspectral statistics commands: RX anomaly score, PCA/MNF transforms, N-FINDR endmembers."""

import numpy as np

from .image_util_m32 import choice, cube, outputs, scalar


def _flat(data):
    return data.reshape(-1, data.shape[2])


def anomalyRX(inputData):
    """Global RX anomaly score map: squared Mahalanobis distance of each pixel spectrum to the cube's spectral mean/covariance.

    inputData is M-by-N-by-C; a singular covariance is handled with a pseudoinverse. Larger values are more anomalous.

    Example: anomalyRX(cat(3, [[1, 2], [3, 40]], [[2, 1], [4, 30]], [[5, 6], [8, 60]]))
    """
    data = cube(inputData)
    x = _flat(data)
    if len(x) < 2:
        raise ValueError("At least two pixels are required")
    centered = x - x.mean(axis=0)
    inv = np.linalg.pinv(np.cov(x, rowvar=False).reshape(x.shape[1], x.shape[1]))
    score = np.einsum("ij,jk,ik->i", centered, inv, centered)
    return np.maximum(score, 0).reshape(data.shape[:2])


def _components(n, bands, label="numComponents"):
    k = scalar(n, label, 1, integer=True)
    if k > bands:
        raise ValueError(f"{label} cannot exceed the number of bands")
    return k


def _fix_sign(vecs):
    idx = np.argmax(np.abs(vecs), axis=0)
    signs = np.sign(vecs[idx, np.arange(vecs.shape[1])])
    return vecs * np.where(signs == 0, 1, signs)


def hyperpca(inputData, numComponents, *, Method="svd", MeanCentered=True, nargout=1):
    """Principal component transform of a hyperspectral cube.

    Returns the M-by-N-by-numComponents score cube, the C-by-numComponents coefficient matrix (columns by descending
    variance, sign set so each column's largest entry is positive) and the percentage of variance per component.
    Method is 'svd' or 'eig'; MeanCentered subtracts the band means first.

    Example: hyperpca(cat(3, [[1, 2], [3, 4]], [[2, 4], [6, 9]], [[5, 5], [5, 6]]), 2, nargout=3)
    """
    data = cube(inputData)
    choice_method = choice(Method, ("svd", "eig"), "Method")
    x = _flat(data)
    k = _components(numComponents, x.shape[1])
    mean = x.mean(axis=0) if MeanCentered else np.zeros(x.shape[1])
    xc = x - mean
    if choice_method == "svd":
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        var = np.zeros(x.shape[1])
        var[:len(s)] = s ** 2 / max(len(x) - 1, 1)
        coeff = vt.T
        if coeff.shape[1] < x.shape[1]:
            coeff = np.hstack([coeff, np.zeros((x.shape[1], x.shape[1] - coeff.shape[1]))])
    else:
        var, coeff = np.linalg.eigh(np.cov(x, rowvar=False).reshape(x.shape[1], x.shape[1]) if MeanCentered
                                    else xc.T @ xc / max(len(x) - 1, 1))
        order = np.argsort(-var)
        var, coeff = var[order], coeff[:, order]
    coeff = _fix_sign(coeff)[:, :k]
    pct = 100 * var[:k] / var.sum() if var.sum() > 0 else np.zeros(k)
    cubed = (xc @ coeff).reshape(data.shape[:2] + (k,))
    return outputs(nargout, cubed, coeff, pct)


def hypermnf(inputData, numComponents, *, MeanCentered=True, nargout=1):
    """Minimum noise fraction transform of a hyperspectral cube.

    Noise covariance is estimated from horizontal neighbour differences (half their covariance), the data are noise-
    whitened and then rotated by PCA, so components are ordered by decreasing signal-to-noise. Returns the score cube
    and the C-by-numComponents coefficient matrix mapping (centered) spectra to scores.

    Example: hypermnf(cat(3, [[1, 2, 3], [2, 3, 5]], [[2, 4, 5], [1, 3, 2]], [[5, 5, 6], [7, 6, 9]]), 2, nargout=2)
    """
    data = cube(inputData)
    if data.shape[1] < 2:
        raise ValueError("At least two columns are needed to estimate noise")
    x = _flat(data)
    bands = x.shape[1]
    k = _components(numComponents, bands)
    mean = x.mean(axis=0) if MeanCentered else np.zeros(bands)
    xc = x - mean
    diff = (data[:, 1:, :] - data[:, :-1, :]).reshape(-1, bands)
    noise = diff.T @ diff / (2 * max(len(diff) - 1, 1))
    nvals, nvecs = np.linalg.eigh(noise)
    nvals = np.maximum(nvals, 1e-12 * max(nvals.max(), 1e-300))
    whiten = nvecs @ np.diag(nvals ** -0.5)
    adjusted = xc @ whiten
    var, rot = np.linalg.eigh(adjusted.T @ adjusted / max(len(adjusted) - 1, 1))
    order = np.argsort(-var)
    coeff = _fix_sign(whiten @ rot[:, order])[:, :k]
    return outputs(nargout, (xc @ coeff).reshape(data.shape[:2] + (k,)), coeff)


def nfindr(inputData, numEndmembers, *, NumIterations=None, ReductionMethod="MNF", nargout=1):
    """N-FINDR endmember extraction: choose pixel spectra whose simplex has the largest volume.

    The cube is reduced to numEndmembers-1 components (MNF or PCA), seeded pseudo-randomly (fixed seed), and refined by
    swapping pixels in while volume grows, for at most NumIterations sweeps (default 3 * numEndmembers). Returns the
    C-by-numEndmembers matrix of selected spectra and, as second output, their one-based column-major pixel indices.

    Example: nfindr(cat(3, [[1, 0, 0.5], [0, 1, 0.5]], [[0, 1, 0.5], [0, 0, 0.5]], [[0, 0, 0], [1, 0, 0.5]]), 3)
    """
    data = cube(inputData)
    x = _flat(data)
    bands = x.shape[1]
    p = _components(numEndmembers, bands, "numEndmembers")
    sweeps = 3 * p if NumIterations is None else scalar(NumIterations, "NumIterations", 1, integer=True)
    reduction = choice(ReductionMethod, ("mnf", "pca"), "ReductionMethod")
    if p == 1:
        pick = np.array([int(np.argmax(np.linalg.norm(x, axis=1)))])
    else:
        dim = p - 1
        if reduction == "mnf" and data.shape[1] > 1:
            reduced = hypermnf(data, dim).reshape(-1, dim)
        else:
            reduced = hyperpca(data, dim).reshape(-1, dim)
        aug = np.vstack([np.ones(len(reduced)), reduced.T])               # (p) x N
        pick = np.random.default_rng(0).choice(len(x), p, replace=False)
        volume = abs(np.linalg.det(aug[:, pick]))
        for _ in range(sweeps):
            changed = False
            for pixel in range(len(x)):
                best, slot = volume, -1
                for j in range(p):
                    trial = pick.copy()
                    trial[j] = pixel
                    v = abs(np.linalg.det(aug[:, trial]))
                    if v > best * (1 + 1e-12):
                        best, slot = v, j
                if slot >= 0:
                    pick[slot] = pixel
                    volume = best
                    changed = True
            if not changed:
                break
    rows, cols = data.shape[:2]
    # row-major pixel index -> column-major one-based index
    linear = (pick % cols) * rows + pick // cols + 1
    return outputs(nargout, x[pick].T, linear.astype(float).reshape(-1, 1))
