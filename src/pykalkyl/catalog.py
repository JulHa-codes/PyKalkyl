"""Numerical commands and the searchable command catalog."""

from inspect import Parameter, getdoc, signature
from math import floor, isfinite, isnan, prod
from operator import index

import warnings

import numpy as np


def _integer(value, minimum, label):
    if isinstance(value, (float, np.floating)) and isfinite(value) and value.is_integer():
        value = int(value)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be an integer greater than or equal to {minimum}")
    try:
        result = index(value)
    except TypeError:
        raise ValueError(f"{label} must be an integer greater than or equal to {minimum}") from None
    if result < minimum:
        raise ValueError(f"{label} must be an integer greater than or equal to {minimum}")
    return result


def _shape(first, rest, *, square=False, minimum=0):
    if not rest and isinstance(first, (tuple, list)):
        dimensions = first
    elif not rest and isinstance(first, np.ndarray) and first.ndim == 1:
        dimensions = tuple(first)
    else:
        dimensions = (first, *rest)
    if not dimensions:
        raise ValueError("Supply at least one dimension")
    sizes = tuple(_integer(item, minimum, "Size") for item in dimensions)
    return sizes * 2 if square and len(sizes) == 1 else sizes


def array(values, dtype=None):
    """Create a NumPy array from values, with optional dtype. Python indexing starts at zero.

    Example: A = array([[1, 2], [3, 4]])
    """
    return np.array(values, dtype=dtype)


def zeros(n, *dimensions):
    """Create a floating-point array of zeros. A single size creates a square matrix.

    Example: zeros(2, 3)
    """
    return np.zeros(_shape(n, dimensions, square=True))


def ones(n, *dimensions):
    """Create a floating-point array of ones. A single size creates a square matrix.

    Example: ones((2, 3, 4))
    """
    return np.ones(_shape(n, dimensions, square=True))


def eye(n, m=None):
    """Create an identity matrix or a rectangular array with ones on its diagonal.

    Example: eye(3)
    """
    dimensions = _shape(n, () if m is None else (m,), square=True)
    if len(dimensions) != 2:
        raise ValueError("eye requires one or two sizes")
    return np.eye(*dimensions)


def linspace(start, stop, n=100):
    """Create an evenly spaced vector including both endpoints. One point yields stop.

    Example: x = linspace(0, 1, 100)
    """
    if np.ndim(start) or np.ndim(stop) or np.ndim(n):
        raise ValueError("linspace requires scalar endpoints and a scalar point count")
    if isnan(n):
        return np.array([np.nan])
    count = max(0, floor(n))
    if count == 1:
        start = stop
    return np.linspace(start, stop, count)


def size(a, dim=None):
    """Return the shape or the length of a 1-based dimension. A native vector is a row.

    Example: size(zeros(2, 3), 2)
    """
    shape = np.shape(a)
    if len(shape) < 2:
        shape = (1,) * (2 - len(shape)) + shape
    if dim is None:
        return shape
    axis = _integer(dim, 1, "Dimension") - 1
    return shape[axis] if axis < len(shape) else 1


def numel(a):
    """Count all elements of a scalar, vector, or array.

    Example: numel(ones(2, 3))
    """
    return prod(np.shape(a))


def reshape(a, n, *dimensions):
    """Reshape an array in column-major order. Use -1 to infer one size.

    Example: reshape(array([[1, 2], [3, 4]]), 4, 1)
    """
    return np.reshape(a, _shape(n, dimensions, minimum=-1), order="F")


def _working_array(a, dim):
    original = np.asarray(a)
    working = original.reshape(size(original)) if original.ndim < 2 else original
    if dim is None:
        fallback = 1 if original.ndim == 1 else 0
        axis = next((i for i, length in enumerate(working.shape) if length != 1), fallback)
    else:
        axis = _integer(dim, 1, "Dimension") - 1
    return original, working, axis


def _reduce(operation, a, dim):
    if isinstance(dim, str) and dim == "all":
        return operation(a)
    original, working, axis = _working_array(a, dim)
    if axis >= working.ndim or (original.ndim == 1 and axis == 0):
        return original[()] if original.ndim == 0 else original
    result = operation(working, axis=axis, keepdims=True)
    return result[0, 0] if original.ndim < 2 else result


_NAN_FLAGS = ("includenan", "omitnan", "includemissing", "omitmissing")


def _nan_option(dim, missing):
    if isinstance(dim, str) and dim in _NAN_FLAGS:
        if missing != "includenan":
            raise ValueError("Specify the missing-value option only once")
        dim, missing = None, dim
    if not isinstance(missing, str) or missing not in _NAN_FLAGS:
        raise ValueError("Missing-value option must be 'includenan' or 'omitnan' (or their 'missing' aliases)")
    return dim, missing.startswith("omit")


def _nan_reduce(operation, omit_operation, a, dim, missing):
    dim, omit = _nan_option(dim, missing)
    if not omit or np.asarray(a).dtype.kind not in "fc":
        return _reduce(operation, a, dim)

    def quiet(*args, **kwargs):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return omit_operation(*args, **kwargs)

    return _reduce(quiet, a, dim)


def sum(a, dim=None, missing="includenan"):
    """Sum along the first non-singleton dimension, a 1-based dimension, or 'all'.

    Accumulation uses NumPy's dtype rules. Supply 'omitnan' (before or after
    the dimension) to ignore NaNs; 'includenan' is the default.

    Example: sum(array([[1, 2], [3, 4]]), 1)
    """
    return _nan_reduce(np.sum, np.nansum, a, dim, missing)


def mean(a, dim=None, missing="includenan"):
    """Average along the first non-singleton dimension, a 1-based dimension, or 'all'.

    Supply 'omitnan' (before or after the dimension) to ignore NaNs; 'includenan' is the default.

    Example: mean(array([[1, 2], [3, 4]]), 2)
    """
    return _nan_reduce(np.mean, np.nanmean, a, dim, missing)


def sin(a):
    """Compute the elementwise sine with angles measured in radians.

    Example: sin(linspace(0, 3.14159))
    """
    return np.sin(a)


def cos(a):
    """Compute the elementwise cosine with angles measured in radians.

    Example: cos(linspace(0, 3.14159))
    """
    return np.cos(a)


def sqrt(a):
    """Compute elementwise square roots, including complex roots for negative inputs.

    Example: sqrt(array([4, -1]))
    """
    return np.lib.scimath.sqrt(a)


def linsolve(a, b):
    """Solve A @ x = b for square A. Rectangular A uses minimum-norm least squares.

    Example: linsolve(array([[2, 0], [0, 4]]), array([6, 8]))
    """
    matrix = np.asarray(a)
    if matrix.ndim != 2:
        raise ValueError("linsolve requires a two-dimensional coefficient matrix")
    rows, columns = matrix.shape
    if rows == columns:
        return np.linalg.solve(matrix, b)
    return np.linalg.lstsq(matrix, b, rcond=None)[0]


def fft(a, n=None, dim=None):
    """Compute a discrete Fourier transform along the first non-singleton or a 1-based dimension.

    Example: fft(array([1, 2, 3, 4]), 8)
    """
    from scipy.fft import fft as scipy_fft

    original, working, axis = _working_array(a, dim)
    length = None if n is None else _integer(n, 0, "FFT length")
    if axis >= working.ndim:
        if length is None or length == 1:
            return original
        working = working.reshape(working.shape + (1,) * (axis + 1 - working.ndim))
    if length == 0 or (length is None and working.shape[axis] == 0):
        result = np.take(working, [], axis=axis).astype(np.result_type(working, np.complex64))
    else:
        result = scipy_fft(working, n=length, axis=axis)
    if original.ndim == 0 and result.size == 1:
        return result.item()
    if original.ndim == 1 and result.ndim == 2 and result.shape[0] == 1:
        return result[0]
    return result


def _numeric_groups():
    from .ber import berawgn
    from .bit_conversions import bit2int, int2bit
    from .communications import (dpskdemod, dpskmod, fskdemod, fskmod, genqamdemod, genqammod,
                                 mskdemod, mskmod, pamdemod, pammod, pskdemod, pskmod, qamdemod, qammod)
    from .communications_analysis import berconfint, qfunc, qfuncinv
    from .communications_ofdm import ofdmdemod, ofdmmod
    from .constrained_optimization import linprog, lsqcurvefit, lsqlin, lsqnonlin
    from .control import dcgain, evalfr, pole, step, tf, zero
    from .curve_fitting import csapi, csaps, fnder, fnint, fnval
    from .error_rates import biterr, symerr
    from .image import graythresh, im2double, imbinarize, imgaussfilt, imhist, rgb2gray
    from .image_analysis import (bwareaopen, bwconncomp, bwlabel, edge, hsv2rgb, imclose,
                                 imdilate, imerode, imfill, imopen, normxcorr2, regionprops,
                                 rgb2hsv, strel)
    from .image_features import bwdist, bwperim, fspecial, imgradient, imgradientxy
    from .image_geometry import imcrop, imfilter, imresize, imrotate, medfilt2
    from .image_intensity import (gray2ind, histeq, im2single, im2uint8, im2uint16, imadjust,
                                  imcomplement, ind2gray, ind2rgb, label2rgb, mat2gray,
                                  padarray, stretchlim)
    from .image_morphology import (imbothat, imclearborder, imextendedmax, imreconstruct,
                                   imregionalmax, imregionalmin, imtophat)
    from .linear_systems import bode, c2d, ctrb, freqresp, impulse, isstable, lsim, obsv, ss, zpk
    from .noise import awgn, convertSNR
    from .optimization import fminbnd, fminsearch, fzero
    from .optimization_solvers import fmincon, fminunc, fsolve, intlinprog, quadprog
    from .optim_api import optimizer_report, optimizer_solve
    from .nn_api import (NetworkBuilder, network_create, network_evaluate, network_load, network_predict,
                         network_save, network_summary, network_train)
    from .signal import butter, conv, filter, freqz, hamming, hann, pwelch, xcorr
    from .signal_analysis import chirp, findpeaks, hilbert, periodogram, spectrogram
    from .signal_filters import (cheby1, cheby2, decimate, downsample, ellip, filtfilt,
                                 fir1, resample, sosfilt, upsample)
    from .signal_operations import finddelay, rcosdesign, upfirdn, xcov
    from .signal_spectral import bandpower, cpsd, goertzel, grpdelay, istft, mscohere, stft, tfestimate
    from .signal_windows import (bartlett, blackman, blackmanharris, flattopwin,
                                 gausswin, kaiser, rectwin, tukeywin)
    from .solvers import ode15s, ode45
    from .splines import csape, fnbrk, spapi
    from .statistical_clustering import cluster, linkage, silhouette
    from .statistical_distributions import (chi2cdf, chi2inv, chi2pdf, expcdf, expinv, exppdf, exprnd,
                                            fcdf, finv, fpdf, gamcdf, gaminv, unifcdf, unifinv,
                                            unifpdf, unifrnd)
    from .statistical_inference import anova1, kruskalwallis, mad, regress, signrank, tiedrank
    from .statistical_learning import (binocdf, binopdf, fitlm, kmeans, normcdf, norminv, normpdf,
                                        normrnd, pca, pdist, poisscdf, poisspdf, ranksum, squareform,
                                        tcdf, tinv, tpdf, ttest, ttest2, zscore)
    from .statistics import corrcoef, median, prctile, std, var
    from .system_design import (append, dlqr, feedback, initial, lqr, parallel, place, series,
                                ss2tf, ss2zp, ssdata, tf2ss, tf2zp, tfdata, zp2ss, zp2tf, zpkdata)
    from .toolbox_extensions import numeric_toolbox_groups
    from .toolbox_m19 import numeric_m19_groups
    from .toolbox_m21 import numeric_m21_groups
    from .toolbox_m22 import numeric_m22_groups
    from .toolbox_m23 import numeric_m23_groups
    from .toolbox_m24 import numeric_m24_groups
    from .toolbox_m25 import numeric_m25_groups
    from .toolbox_m26 import numeric_m26_groups
    from .toolbox_m27 import numeric_m27_groups
    from .toolbox_m28 import numeric_m28_groups
    from .toolbox_m32 import numeric_m32_groups
    from .toolbox_m34 import numeric_m34_groups
    from .finance_m39 import numeric_finance_m39_groups
    from .symbolic_m33 import numeric_m33_groups
    from .file_io_m33 import numeric_file_io_m33_groups
    from .toolbox_workflows import numeric_workflow_groups
    from .plot_data import logspace, meshgrid, ndgrid, peaks

    groups = {
        "Arrays": (array, zeros, ones, eye, linspace, logspace, meshgrid, ndgrid, peaks, size, numel, reshape),
        "Elementary math": (sin, cos, sqrt),
        "Linear algebra": (linsolve,),
        "Signal processing": (fft, conv, filter, butter, freqz, hann, hamming, xcorr, pwelch,
                              findpeaks, filtfilt, fir1, resample, upsample, downsample, hilbert,
                              spectrogram, periodogram, decimate, cheby1, cheby2, ellip, sosfilt, chirp,
                              blackman, bartlett, blackmanharris, flattopwin, kaiser, tukeywin,
                              gausswin, rectwin, cpsd, mscohere, tfestimate, stft, istft, goertzel,
                              finddelay, xcov, bandpower, grpdelay, upfirdn, rcosdesign,
                              ss2tf, tf2ss, tf2zp, zp2tf, zp2ss, ss2zp),
        "Communications": (qammod, qamdemod, awgn, convertSNR, pskmod, pskdemod, pammod, pamdemod,
                           genqammod, genqamdemod, dpskmod, dpskdemod, fskmod, fskdemod, mskmod, mskdemod,
                           berawgn, biterr, symerr, bit2int, int2bit,
                           qfunc, qfuncinv, berconfint, ofdmmod, ofdmdemod),
        "Image processing": (im2double, rgb2gray, imhist, graythresh, imbinarize, imgaussfilt,
                             imresize, imrotate, imcrop, imfilter, medfilt2, edge, strel, imerode,
                             imdilate, imopen, imclose, imfill, bwareaopen, bwlabel, bwconncomp,
                             regionprops, rgb2hsv, hsv2rgb, normxcorr2, padarray, mat2gray,
                             imadjust, stretchlim, histeq, imcomplement, im2uint8, im2uint16, im2single,
                             gray2ind, ind2gray, ind2rgb, label2rgb, fspecial, imgradientxy, imgradient,
                             bwdist, bwperim, imregionalmax, imregionalmin, imclearborder,
                             imreconstruct, imtophat, imbothat, imextendedmax),
        "Control system": (tf, pole, zero, dcgain, evalfr, step, ss, zpk, c2d, impulse, lsim,
                           bode, freqresp, isstable, ctrb, obsv, tfdata, ssdata, zpkdata, feedback,
                           series, parallel, append, place, lqr, dlqr, initial),
        "Curve fitting": (csapi, csaps, fnval, fnder, fnint, csape, spapi, fnbrk),
        "Optimization": (fminbnd, fminsearch, fzero, linprog, lsqlin, lsqcurvefit, lsqnonlin,
                         fsolve, fminunc, fmincon, quadprog, intlinprog),
        "Statistics": (sum, mean, std, var, median, corrcoef, prctile, normpdf, normcdf, norminv,
                       normrnd, binopdf, binocdf, poisspdf, poisscdf, tpdf, tcdf, tinv, ttest,
                       ttest2, ranksum, zscore, pca, kmeans, pdist, squareform, fitlm,
                       unifpdf, unifcdf, unifinv, unifrnd, exppdf, expcdf, expinv, exprnd,
                       chi2pdf, chi2cdf, chi2inv, fpdf, fcdf, finv, gamcdf, gaminv,
                       anova1, kruskalwallis, signrank, tiedrank, mad, regress,
                       linkage, cluster, silhouette),
        "ODE solvers": (ode45, ode15s),
        "Optimizer Studio": (optimizer_solve, optimizer_report),
        "Network Lab": (network_train, network_predict, network_evaluate, network_summary, network_save,
                        network_load, network_create, NetworkBuilder),
    }
    for toolbox_groups in (numeric_toolbox_groups(), numeric_workflow_groups(), numeric_m19_groups(),
                           numeric_m21_groups(), numeric_m22_groups(), numeric_m23_groups(),
                           numeric_m24_groups(), numeric_m25_groups(), numeric_m26_groups(),
                           numeric_m27_groups(), numeric_m28_groups(),
                           numeric_m32_groups(), numeric_m33_groups(), numeric_file_io_m33_groups(),
                           numeric_m34_groups(), numeric_finance_m39_groups()):
        for category, functions in toolbox_groups.items():
            groups[category] = (*groups.get(category, ()), *functions)
    return groups


def numeric_functions():
    """Return the numerical commands installed in every session."""
    return {command.__name__: command
            for group in _numeric_groups().values() for command in group}


def help_entries(query="", session=None):
    """Search the signatures, descriptions and examples of installed commands."""
    from .plots import PlotStore

    groups = _numeric_groups()
    commands = {command.__name__: command for group in groups.values() for command in group}
    categories = {command.__name__: category for category, group in groups.items() for command in group}
    if session is None:
        from .model_api import ModelRegistry
        from .studio_api import StudioRegistry

        commands.update(PlotStore().commands())
        commands.update(ModelRegistry().commands())
        commands.update(StudioRegistry().commands())
    else:
        commands.update(session.plots.commands())
        commands.update(session.commands)

    entries = []
    keywords = query.casefold().split()
    for name, command in sorted(commands.items()):
        details, _, example = (getdoc(command) or "").partition("\n\nExample: ")
        declared = signature(command)
        display = declared.replace(
            parameters=[param.replace(annotation=Parameter.empty) for param in declared.parameters.values()],
            return_annotation=declared.empty,
        )
        entry = {"name": name, "signature": f"{name}{display}",
                 "description": details, "example": example or f"{name}()"}
        searchable = " ".join((*entry.values(), categories.get(name, ""))).casefold()
        if all(keyword in searchable for keyword in keywords):
            entries.append(entry)
    exact_name = query.strip().casefold()
    entries.sort(key=lambda entry: entry["name"].casefold() != exact_name)
    return entries
