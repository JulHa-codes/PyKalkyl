"""Incomplete integrals, Airy and Bessel functions, and related special functions."""

import numpy as np
from scipy import special

from .catalog import _integer
from .elementary_math import _numeric, _real


def _scalar_expand(*arrays):
    shapes = {array.shape for array in arrays if array.size != 1}
    if len(shapes) > 1:
        raise ValueError("Inputs must be scalars or arrays of the same shape")
    if shapes:
        return tuple(array.reshape(()) if array.size == 1 else array for array in arrays)
    return np.broadcast_arrays(*arrays)


def _bounded(value, low, high, label, *, positive=False):
    result = _real(value)
    below = result <= low if positive else result < low
    if np.any(below | (result > high)):
        interval = f"{'(' if positive else '['}{low}, {high}]"
        raise ValueError(f"{label} must lie in {interval}")
    return result


def _tail(tail, lower, upper):
    if tail == "lower":
        return lower
    if tail == "upper":
        return upper
    raise ValueError("Tail must be 'lower' or 'upper'")


def gammainc(x, a, tail="lower"):
    """Regularized incomplete gamma at nonnegative x and a.

    Evaluate the lower or upper tail directly with scalar expansion.

    Example: gammainc([0, 1, 2], 2, 'upper')
    """
    x, a = _scalar_expand(
        _bounded(x, 0, np.inf, "Evaluation points"),
        _bounded(a, 0, np.inf, "Shape parameters"),
    )
    operation = _tail(tail, special.gammainc, special.gammaincc)
    result = operation(a, x)
    return np.where((x == 0) & (a == 0), 1 if tail == "lower" else 0, result)[()]


def gammaincinv(y, a, tail="lower"):
    """Inverse regularized gamma tail at probabilities in [0, 1] and positive a.

    Example: gammaincinv([0.25, 0.5, 0.75], 2)
    """
    y, a = _scalar_expand(
        _bounded(y, 0, 1, "Probabilities"),
        _bounded(a, 0, np.inf, "Shape parameters", positive=True),
    )
    return _tail(tail, special.gammaincinv, special.gammainccinv)(a, y)


def _beta_arguments(z, w):
    return (
        _bounded(z, 0, np.inf, "First shape"),
        _bounded(w, 0, np.inf, "Second shape"),
    )


def beta(z, w):
    """Evaluate the beta function with real nonnegative shapes and scalar expansion.

    Example: beta([1, 2, 3], 3)
    """
    z, w = _scalar_expand(*_beta_arguments(z, w))
    return np.where((z == 0) & (w == 0), np.nan, special.beta(z, w))[()]


def betaln(z, w):
    """Evaluate the logarithm of beta without first forming the beta function.

    Example: betaln(510, 510)
    """
    z, w = _scalar_expand(*_beta_arguments(z, w))
    return np.where((z == 0) & (w == 0), np.nan, special.betaln(z, w))[()]


def betainc(x, z, w, tail="lower"):
    """Evaluate a regularized beta tail at x in [0, 1] and nonnegative shapes.

    Example: betainc(0.5, [1, 2, 3], 3, 'upper')
    """
    x, z, w = _scalar_expand(
        _bounded(x, 0, 1, "Evaluation points"),
        *_beta_arguments(z, w),
    )
    return _tail(tail, special.betainc, special.betaincc)(z, w, x)


def betaincinv(y, z, w, tail="lower"):
    """Invert the regularized lower or upper beta tail for positive shapes.

    Example: betaincinv([0.25, 0.5, 0.75], 2, 3)
    """
    y, z, w = _scalar_expand(
        _bounded(y, 0, 1, "Probabilities"),
        _bounded(z, 0, np.inf, "First shape", positive=True),
        _bounded(w, 0, np.inf, "Second shape", positive=True),
    )
    return _tail(tail, special.betaincinv, special.betainccinv)(z, w, y)


def erf(x):
    """Evaluate the error function for each real input.

    Example: erf([-1, 0, 1])
    """
    return special.erf(_real(x))


def erfc(x):
    """Evaluate the complementary error function directly for each real input.

    Example: erfc([0, 1, 8])
    """
    return special.erfc(_real(x))


def erfcx(x):
    """Evaluate the scaled complementary error function for real x.

    Example: erfcx([0, 1, 40])
    """
    return special.erfcx(_real(x))


def erfinv(x):
    """Invert the real error function, returning NaN outside [-1, 1].

    Example: erfinv([-0.5, 0, 0.5])
    """
    return special.erfinv(_real(x))


def erfcinv(x):
    """Invert the real complementary error function, returning NaN outside [0, 2].

    Example: erfcinv([0.25, 1, 1.75])
    """
    return special.erfcinv(_real(x))


def _binary_scale(scale):
    mode = _integer(scale, 0, "Scaling option")
    if mode > 1:
        raise ValueError("Scaling option must be 0 or 1")
    return mode


def airy(k_or_z, z=None, scale=0):
    """Evaluate Ai, Ai', Bi or Bi' on a real or complex array.

    Use airy(z) for Ai or airy(k, z, scale) with k in 0 through 3.
    Scaling option 1 selects exponential scaling.

    Example: airy(2, [0, 1, 2], 1)
    """
    if z is None:
        k, z = 0, k_or_z
    else:
        k = _integer(k_or_z, 0, "Airy function type")
    if k > 3:
        raise ValueError("Airy function type must be 0, 1, 2, or 3")

    value = _numeric(z)
    if not _binary_scale(scale):
        return special.airy(value)[k]
    if k < 2 and not np.iscomplexobj(value) and np.any(value < 0):
        value = value.astype(np.result_type(value.dtype, np.complex64))
    return special.airye(value)[k]


def _bessel(nu, z, scale, unscaled, scaled, *, branch_cut=None):
    order, value = _scalar_expand(_real(nu), _numeric(z))
    operation = scaled if _binary_scale(scale) else unscaled
    if branch_cut is None or np.iscomplexobj(value):
        return operation(order, value)
    complex_branch = value < 0
    if branch_cut == "nonintegral":
        complex_branch = complex_branch & (order != np.trunc(order))
    if not np.any(complex_branch):
        return operation(order, value)

    order, value, complex_branch = np.broadcast_arrays(order, value, complex_branch)
    dtype = np.result_type(order.dtype, value.dtype, np.complex64)
    result = np.empty(value.shape, dtype=dtype)
    result[~complex_branch] = operation(order[~complex_branch], value[~complex_branch])
    result[complex_branch] = operation(order[complex_branch], value[complex_branch].astype(dtype))
    return result[()]


def besselj(nu, z, scale=0):
    """Bessel J for real orders and real or complex arguments.

    Use scale=1 to remove exp(abs(imag(z))).

    Example: besselj([0, 1, 2], 1)
    """
    return _bessel(nu, z, scale, special.jv, special.jve, branch_cut="nonintegral")


def bessely(nu, z, scale=0):
    """Bessel Y for real orders and real or complex arguments.

    Use scale=1 to remove exp(abs(imag(z))).

    Example: bessely([0, 1, 2], 1)
    """
    return _bessel(nu, z, scale, special.yv, special.yve, branch_cut="negative")


def besseli(nu, z, scale=0):
    """Modified Bessel I for real orders and real or complex arguments.

    Use scale=1 to remove exp(abs(real(z))).

    Example: besseli(0, [0, 5, 10], 1)
    """
    return _bessel(nu, z, scale, special.iv, special.ive, branch_cut="nonintegral")


def besselk(nu, z, scale=0):
    """Modified Bessel K for real orders and real or complex arguments.

    Use scale=1 to multiply by exp(z) as part of the evaluation.

    Example: besselk(0, [1, 5, 10], 1)
    """
    return _bessel(nu, z, scale, special.kv, special.kve, branch_cut="negative")


def besselh(nu, k_or_z, z=None, scale=0):
    """Evaluate Hankel functions of the first or second kind.

    Use besselh(nu, z) for the first kind or besselh(nu, k, z, scale)
    to choose kind 1 or 2 and optional exponential scaling.

    Example: besselh(0, 2, [1, 2, 3], 1)
    """
    if z is None:
        kind, z = 1, k_or_z
    else:
        kind = _integer(k_or_z, 1, "Hankel function kind")
    if kind == 1:
        return _bessel(nu, z, scale, special.hankel1, special.hankel1e)
    if kind == 2:
        return _bessel(nu, z, scale, special.hankel2, special.hankel2e)
    raise ValueError("Hankel function kind must be 1 or 2")


def legendre(n, x, normalization="unnorm"):
    """Associated Legendre functions for orders 0 through n and x in [-1, 1].

    Orders form the first axis. Scalar and vector inputs produce a 2-D
    result. Use 'sch' for Schmidt or 'norm' for full normalization.

    Example: legendre(2, [0, 0.5, 1], 'sch')
    """
    degree = _integer(n, 0, "Degree")
    points = _bounded(x, -1, 1, "Evaluation points")
    if normalization not in ("unnorm", "sch", "norm"):
        raise ValueError("Normalization must be 'unnorm', 'sch', or 'norm'")

    if points.ndim < 2 or (points.ndim == 2 and 1 in points.shape):
        points = points.reshape(-1)
    orders = np.arange(degree + 1).reshape((-1,) + (1,) * points.ndim)
    result = special.assoc_legendre_p(degree, orders, points, norm=normalization != "unnorm")[0]
    if normalization == "unnorm":
        return result

    phase = np.where(orders % 2 == 0, 1, -1).astype(result.dtype)
    if normalization == "sch":
        phase *= np.sqrt(np.where(orders == 0, 1, 2) / (degree + 0.5)).astype(result.dtype)
    return result * phase


def ellipj(u, m, *, nargout=1):
    """Evaluate the real Jacobi functions for a parameter m in [0, 1].

    The default returns sn. Request two or three outputs to include cn
    and dn. Computations use the backend's default accuracy.

    Example: ellipj([0, 0.5, 1], 0.5, nargout=3)
    """
    count = _integer(nargout, 1, "Output count")
    if count > 3:
        raise ValueError("ellipj supports one, two, or three outputs")
    u, m = _scalar_expand(_real(u), _bounded(m, 0, 1, "Elliptic parameters"))
    result = special.ellipj(u, m)
    return result[0] if count == 1 else result[:count]


def ellipke(m, *, nargout=1):
    """Evaluate complete elliptic integrals for m in [0, 1].

    The default returns K. Request two outputs for K and E.
    Computations use the backend's default accuracy.

    Example: ellipke([0, 0.5, 1], nargout=2)
    """
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("ellipke supports one or two outputs")
    m = _bounded(m, 0, 1, "Elliptic parameters")
    result = special.ellipk(m)
    return result if count == 1 else (result, special.ellipe(m))


def expint(x):
    """Evaluate exponential integral E1 with continuation above the negative real axis.

    Example: expint([-1, 0.5, 2])
    """
    value = _numeric(x)
    if not np.iscomplexobj(value) and np.any(value < 0):
        value = value.astype(np.result_type(value.dtype, np.complex64))
    positive_infinity = np.isposinf(value.real) & (value.imag == 0)
    return np.where(positive_infinity, 0, special.exp1(value))[()]
