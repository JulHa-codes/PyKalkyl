"""M32 special functions: integral functions, orthogonal polynomials, elliptic and Jacobi functions."""

from math import comb

import numpy as np
from scipy import special

from .comms_util_m28 import real, ret

EULER_GAMMA = 0.5772156649015329
CATALAN = 0.915965594177219


def _finite(a, label="Result"):
    a = np.asarray(a)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{label} is not finite for these arguments")
    return ret(a)


def _order(n, label="n"):
    a = real(n, label)
    if np.any(a != np.round(a)) or np.any(a < 0):
        raise ValueError(f"{label} must be nonnegative integers")
    return a.astype(int)


def _int_scalar(n, label="n"):
    a = _order(n, label)
    if a.size != 1:
        raise ValueError(f"{label} must be a scalar")
    return int(a.reshape(-1)[0])


def cosint(x):
    """Cosine integral Ci(x) for positive real x.

    Example: cosint([0.5, 1, 10])
    """
    a = real(x, "x")
    if np.any(a <= 0):
        raise ValueError("x must be positive (the negative axis is complex-valued)")
    return ret(special.sici(a)[1])


def sinint(x):
    """Sine integral Si(x) for real x.

    Example: sinint([0, 1, 10])
    """
    return ret(special.sici(real(x, "x"))[0])


def coshint(x):
    """Hyperbolic cosine integral Chi(x) for positive real x.

    Example: coshint([0.5, 1, 3])
    """
    a = real(x, "x")
    if np.any(a <= 0):
        raise ValueError("x must be positive")
    return ret(special.shichi(a)[1])


def sinhint(x):
    """Hyperbolic sine integral Shi(x) for real x.

    Example: sinhint([-1, 0, 2])
    """
    return ret(special.shichi(real(x, "x"))[0])


def ssinint(x):
    """Shifted sine integral Si(x) - pi/2 for real x.

    Example: ssinint([0, 5])
    """
    return ret(special.sici(real(x, "x"))[0] - np.pi / 2)


def _borwein_eta(s, n=40):
    """Dirichlet eta by Borwein's algorithm (fast alternating-series acceleration)."""
    from math import factorial
    from fractions import Fraction
    run, d = Fraction(0), []
    for i in range(n + 1):
        run += Fraction(n * factorial(n + i - 1) * 4 ** i, factorial(n - i) * factorial(2 * i))
        d.append(run)
    total = sum((-1) ** k * float(d[k] - d[n]) / (k + 1) ** s for k in range(n))
    return -total / float(d[n])


def _zeta_scalar(s):
    if s == 1:
        raise ValueError("zeta has a pole at s = 1")
    if s > 1:
        return float(special.zeta(s, 1))
    if s == 0:
        return -0.5
    if s < 0:
        return float(2 ** s * np.pi ** (s - 1) * np.sin(np.pi * s / 2) * special.gamma(1 - s) * special.zeta(1 - s, 1)) \
            if s > -170 else 0.0
    return _borwein_eta(s) / (1 - 2 ** (1 - s))


def zeta(s):
    """Riemann zeta function at real s other than 1 (negative and fractional s allowed).

    Example: zeta([2, 0.5, -1, 4])
    """
    a = real(s, "s")
    return _finite(np.vectorize(_zeta_scalar, otypes=[float])(a))


def hurwitzZeta(s, q):
    """Hurwitz zeta sum 1/(k+q)^s for real s > 1 and q > 0 (broadcasting).

    Example: hurwitzZeta(2, [1, 2, 0.5])
    """
    a, b = np.broadcast_arrays(real(s, "s"), real(q, "q"))
    if np.any(a <= 1) or np.any(b <= 0):
        raise ValueError("Require s > 1 and q > 0")
    return ret(special.zeta(a, b))


def ei(x):
    """Exponential integral Ei(x) for nonzero real x (principal value).

    Example: ei([1, -1, 2.5])
    """
    a = real(x, "x")
    if np.any(a == 0):
        raise ValueError("x must be nonzero")
    return ret(special.expi(a))


def dawson(x):
    """Dawson integral exp(-x^2) * int_0^x exp(t^2) dt for real x.

    Example: dawson([0, 1, 2])
    """
    return ret(special.dawsn(real(x, "x")))


def erfi(x):
    """Imaginary error function -i*erf(i*x) for real x.

    Example: erfi([0, 0.5, 1])
    """
    return _finite(special.erfi(real(x, "x")))


def fresnelc(x):
    """Fresnel cosine integral int_0^x cos(pi t^2 / 2) dt.

    Example: fresnelc([0.5, 1, 2])
    """
    return ret(special.fresnel(real(x, "x"))[1])


def fresnels(x):
    """Fresnel sine integral int_0^x sin(pi t^2 / 2) dt.

    Example: fresnels([0.5, 1, 2])
    """
    return ret(special.fresnel(real(x, "x"))[0])


def lambertw(*args):
    """Real Lambert W: lambertw(x) is the principal branch, lambertw(k, x) with k in {0, -1}.

    Example: lambertw(-1, -0.2)
    """
    if len(args) not in (1, 2):
        raise ValueError("Use lambertw(x) or lambertw(k, x)")
    k = 0
    if len(args) == 2:
        kk = real(args[0], "k")
        if kk.size != 1 or float(kk.reshape(-1)[0]) not in (0.0, -1.0):
            raise ValueError("Only the real branches k = 0 and k = -1 are supported")
        k = int(kk.reshape(-1)[0])
    x = real(args[-1], "x")
    if np.any(x < -1 / np.e - 1e-15) or (k == -1 and np.any(x >= 0)):
        raise ValueError("x outside the real domain of this branch")
    w = special.lambertw(np.maximum(x, -1 / np.e), k).real
    return ret(w)


def dilog(z):
    """Dilogarithm int_1^z ln(t)/(1-t) dt for real z >= 0.

    Example: dilog([0, 0.5, 1, 2])
    """
    a = real(z, "z")
    if np.any(a < 0):
        raise ValueError("z must be nonnegative")
    return ret(special.spence(a))


def harmonic(x):
    """Harmonic number H(x) = psi(x+1) + Euler's gamma for real x > -1.

    Example: harmonic([1, 2, 10, 0.5])
    """
    a = real(x, "x")
    if np.any(a <= -1):
        raise ValueError("x must exceed -1")
    return ret(special.digamma(a + 1) + EULER_GAMMA)


def catalan():
    """Catalan's constant 0.9159655941772190.

    Example: catalan()
    """
    return CATALAN


def eulergamma():
    """Euler-Mascheroni constant 0.5772156649015329.

    Example: eulergamma()
    """
    return EULER_GAMMA


def _bernoulli_numbers(n):
    from fractions import Fraction
    b = [Fraction(1)]
    for m in range(1, n + 1):
        b.append(-sum(comb(m + 1, k) * b[k] for k in range(m)) / (m + 1))
    return b


def bernoulli(n, x=None):
    """Bernoulli number B_n (B_1 = -1/2), or the polynomial B_n(x) when x is given.

    Example: bernoulli(4, [0, 0.5, 1])
    """
    k = _int_scalar(n)
    if k > 120:
        raise ValueError("n is limited to 120")
    b = _bernoulli_numbers(k)
    if x is None:
        return float(b[k])
    xs = real(x, "x")
    return ret(sum(float(comb(k, j) * b[j]) * xs ** (k - j) for j in range(k + 1)))


def _euler_numbers(n):
    e = [0] * (n + 1)
    e[0] = 1
    for m in range(2, n + 1, 2):
        e[m] = -sum(comb(m, k) * e[k] for k in range(0, m, 2))
    return e


def euler(n, x=None):
    """Euler number E_n (E_2 = -1, E_4 = 5), or the Euler polynomial E_n(x) when x is given.

    Example: euler(4)
    """
    k = _int_scalar(n)
    if k > 60:
        raise ValueError("n is limited to 60")
    e = _euler_numbers(k)
    if x is None:
        return float(e[k])
    xs = real(x, "x")
    return ret(sum(comb(k, j) * e[j] / 2.0 ** j * (xs - 0.5) ** (k - j) for j in range(k + 1)))


def chebyshevT(n, x):
    """Chebyshev polynomial of the first kind T_n(x), integer n >= 0 (broadcasting).

    Example: chebyshevT(3, [0.5, 1, -0.2])
    """
    return ret(special.eval_chebyt(*np.broadcast_arrays(_order(n), real(x, "x"))))


def chebyshevU(n, x):
    """Chebyshev polynomial of the second kind U_n(x), integer n >= 0 (broadcasting).

    Example: chebyshevU(3, [0.5, 1, -0.2])
    """
    return ret(special.eval_chebyu(*np.broadcast_arrays(_order(n), real(x, "x"))))


def hermiteH(n, x):
    """Physicists' Hermite polynomial H_n(x), integer n >= 0 (broadcasting).

    Example: hermiteH(3, [0.5, 1, 2])
    """
    return ret(special.eval_hermite(*np.broadcast_arrays(_order(n), real(x, "x"))))


def laguerreL(n, *args):
    """Laguerre polynomial laguerreL(n, x), or generalized laguerreL(n, a, x) with a > -1.

    Example: laguerreL(3, 0.5, [0, 1, 2])
    """
    if len(args) == 1:
        return ret(special.eval_laguerre(*np.broadcast_arrays(_order(n), real(args[0], "x"))))
    if len(args) == 2:
        a = real(args[0], "a")
        if np.any(a <= -1):
            raise ValueError("a must exceed -1")
        return ret(special.eval_genlaguerre(*np.broadcast_arrays(_order(n), a, real(args[1], "x"))))
    raise ValueError("Use laguerreL(n, x) or laguerreL(n, a, x)")


def gegenbauerC(n, a, x):
    """Gegenbauer polynomial C_n^(a)(x) with a > -1/2, a != 0.

    Example: gegenbauerC(3, 0.75, [0.1, 0.5])
    """
    al = real(a, "a")
    if np.any(al <= -0.5) or np.any(al == 0):
        raise ValueError("a must exceed -1/2 and be nonzero")
    return ret(special.eval_gegenbauer(*np.broadcast_arrays(_order(n), al, real(x, "x"))))


def jacobiP(n, a, b, x):
    """Jacobi polynomial P_n^(a,b)(x) with a, b > -1.

    Example: jacobiP(3, 0.5, 1, [0, 0.5])
    """
    al, be = real(a, "a"), real(b, "b")
    if np.any(al <= -1) or np.any(be <= -1):
        raise ValueError("a and b must exceed -1")
    return ret(special.eval_jacobi(*np.broadcast_arrays(_order(n), al, be, real(x, "x"))))


def legendreP(n, x):
    """Legendre polynomial P_n(x), integer n >= 0 (broadcasting).

    Example: legendreP(3, [0.5, 1, -0.2])
    """
    return ret(special.eval_legendre(*np.broadcast_arrays(_order(n), real(x, "x"))))


def pochhammer(x, n):
    """Rising factorial Gamma(x+n)/Gamma(x) for real x and n (broadcasting).

    Example: pochhammer(3, [0, 1, 4])
    """
    return _finite(special.poch(*np.broadcast_arrays(real(x, "x"), real(n, "n"))))


def hypergeom(a, b, z):
    """Generalized hypergeometric pFq(a; b; z); a and b are vectors (possibly empty), z real.

    Example: hypergeom([1, 2], [3], [0.1, 0.5])
    """
    av = np.atleast_1d(real(a, "a")) if np.size(a) else np.zeros(0)
    bv = np.atleast_1d(real(b, "b")) if np.size(b) else np.zeros(0)
    zs = real(z, "z")
    if np.any(bv <= 0) and np.any((bv == np.round(bv)) & (bv <= 0)):
        raise ValueError("Lower parameters must not be nonpositive integers")
    if len(av) > len(bv) + 1 or (len(av) == len(bv) + 1 and np.any(np.abs(zs) >= 1)):
        raise ValueError("Series does not converge: need p <= q, or p = q+1 with |z| < 1")
    if (len(av), len(bv)) == (2, 1):
        return ret(special.hyp2f1(av[0], av[1], bv[0], zs))
    if (len(av), len(bv)) == (1, 1):
        return ret(special.hyp1f1(av[0], bv[0], zs))
    if (len(av), len(bv)) == (0, 1):
        return ret(special.hyp0f1(bv[0], zs))
    out = np.zeros(zs.shape)
    term = np.ones(zs.shape)
    for k in range(5000):
        out = out + term
        ratio = np.prod(av + k) / np.prod(bv + k) / (k + 1) if len(av) or len(bv) else 1.0 / (k + 1)
        term = term * ratio * zs
        if np.all(np.abs(term) <= 1e-17 * np.maximum(np.abs(out), 1e-300)) and k > 3:
            break
    return _finite(out)


def _m(m, label="m"):
    a = real(m, label)
    if np.any(a > 1):
        raise ValueError(f"{label} must not exceed 1")
    return a


def ellipticK(m):
    """Complete elliptic integral of the first kind K(m), parameter m <= 1 (m = 1 is a pole).

    Example: ellipticK([0, 0.5, 0.9])
    """
    a = _m(m)
    if np.any(a == 1):
        raise ValueError("K has a pole at m = 1")
    return ret(special.ellipk(a))


def ellipticCK(m):
    """Complementary complete integral K(1 - m) for m > 0.

    Example: ellipticCK([0.1, 0.5, 1])
    """
    a = real(m, "m")
    if np.any(a <= 0):
        raise ValueError("m must be positive")
    return ret(special.ellipkm1(a))


def ellipticCE(m):
    """Complementary complete integral E(1 - m) for m >= 0.

    Example: ellipticCE([0.1, 0.5, 1])
    """
    a = real(m, "m")
    if np.any(a < 0):
        raise ValueError("m must be nonnegative")
    return ret(special.ellipe(1 - a))


def _phi_m(phi, m):
    return np.broadcast_arrays(real(phi, "phi"), _m(m))


def ellipticE(*args):
    """Elliptic integral of the second kind: ellipticE(m) complete, ellipticE(phi, m) incomplete.

    Example: ellipticE(0.5, 0.3)
    """
    if len(args) == 1:
        return ret(special.ellipe(_m(args[0])))
    if len(args) == 2:
        p, m = _phi_m(*args)
        return ret(special.ellipeinc(p, m))
    raise ValueError("Use ellipticE(m) or ellipticE(phi, m)")


def ellipticF(phi, m):
    """Incomplete elliptic integral of the first kind F(phi, m), m <= 1.

    Example: ellipticF(0.5, 0.3)
    """
    p, mm = _phi_m(phi, m)
    return _finite(special.ellipkinc(p, mm))


def ellipticPi(*args):
    """Third-kind elliptic integral: ellipticPi(n, m) complete, ellipticPi(n, phi, m) incomplete (n sin^2 < 1).

    Example: ellipticPi(0.3, 0.5)
    """
    if len(args) == 2:
        n, m = np.broadcast_arrays(real(args[0], "n"), _m(args[1]))
        phi = np.full(n.shape, np.pi / 2)
    elif len(args) == 3:
        n, phi, m = np.broadcast_arrays(real(args[0], "n"), real(args[1], "phi"), _m(args[2]))
    else:
        raise ValueError("Use ellipticPi(n, m) or ellipticPi(n, phi, m)")

    def single(nn, pp, mm, shift=0):
        s, c = np.sin(pp), np.cos(pp)
        return s * special.elliprf(c * c, 1 - mm * s * s, 1.0) + nn / 3 * s ** 3 * special.elliprj(
            c * c, 1 - mm * s * s, 1.0, 1 - nn * s * s)

    k = np.round(phi / np.pi)
    red = phi - k * np.pi
    if np.any(n >= 1) and np.any(np.abs(np.sin(phi)) ** 2 * n >= 1):
        raise ValueError("Require n*sin(phi)^2 < 1")
    out = single(n, red, m)
    if np.any(k != 0):
        out = out + 2 * k * single(n, np.full(n.shape, np.pi / 2), m)
    return _finite(out)


def ellipticCPi(n, m):
    """Complementary complete integral Pi(n, 1 - m), with n < 1 and m > 0.

    Example: ellipticCPi(0.3, 0.5)
    """
    nn, mm = np.broadcast_arrays(real(n, "n"), real(m, "m"))
    if np.any(mm <= 0) or np.any(mm > 1) or np.any(nn >= 1):
        raise ValueError("Require n < 1 and 0 < m <= 1")
    return ellipticPi(nn, 1 - mm)


def ellipticNome(m):
    """Elliptic nome q = exp(-pi K(1-m)/K(m)) for 0 <= m < 1.

    Example: ellipticNome([0, 0.5, 0.9])
    """
    a = real(m, "m")
    if np.any(a < 0) or np.any(a >= 1):
        raise ValueError("m must lie in [0, 1)")
    return ret(np.exp(-np.pi * special.ellipkm1(a) / special.ellipk(a)) * (a > 0))


def _jacobi(u, m):
    uu, mm = np.broadcast_arrays(real(u, "u"), real(m, "m"))
    if np.any(mm < 0) or np.any(mm > 1):
        raise ValueError("m must lie in [0, 1]")
    return special.ellipj(uu, mm)


def _ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return _finite(num / den, "Quotient")


def jacobiAM(u, m):
    """Jacobi amplitude am(u | m), 0 <= m <= 1.

    Example: jacobiAM([0, 0.5, 1], 0.3)
    """
    return ret(_jacobi(u, m)[3])


def jacobiSN(u, m):
    """Jacobi sn(u | m).

    Example: jacobiSN([0.5, 1], 0.3)
    """
    return ret(_jacobi(u, m)[0])


def jacobiCN(u, m):
    """Jacobi cn(u | m).

    Example: jacobiCN([0.5, 1], 0.3)
    """
    return ret(_jacobi(u, m)[1])


def jacobiDN(u, m):
    """Jacobi dn(u | m).

    Example: jacobiDN([0.5, 1], 0.3)
    """
    return ret(_jacobi(u, m)[2])


def jacobiSC(u, m):
    """Jacobi sc = sn/cn.

    Example: jacobiSC(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(s, c)


def jacobiCS(u, m):
    """Jacobi cs = cn/sn (u not a multiple of 2K).

    Example: jacobiCS(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(c, s)


def jacobiSD(u, m):
    """Jacobi sd = sn/dn.

    Example: jacobiSD(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(s, d)


def jacobiDS(u, m):
    """Jacobi ds = dn/sn.

    Example: jacobiDS(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(d, s)


def jacobiCD(u, m):
    """Jacobi cd = cn/dn.

    Example: jacobiCD(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(c, d)


def jacobiDC(u, m):
    """Jacobi dc = dn/cn.

    Example: jacobiDC(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(d, c)


def jacobiNS(u, m):
    """Jacobi ns = 1/sn.

    Example: jacobiNS(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(1.0, s)


def jacobiNC(u, m):
    """Jacobi nc = 1/cn.

    Example: jacobiNC(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(1.0, c)


def jacobiND(u, m):
    """Jacobi nd = 1/dn.

    Example: jacobiND(0.5, 0.3)
    """
    s, c, d, _ = _jacobi(u, m)
    return _ratio(1.0, d)


def numeric_special_m32_functions():
    return (
        cosint, sinint, coshint, sinhint, ssinint, zeta, hurwitzZeta, ei, dawson, erfi, fresnelc, fresnels,
        lambertw, dilog, harmonic, catalan, eulergamma, bernoulli, euler, chebyshevT, chebyshevU, hermiteH,
        laguerreL, gegenbauerC, jacobiP, legendreP, pochhammer, hypergeom, ellipticK, ellipticE, ellipticF,
        ellipticPi, ellipticCK, ellipticCE, ellipticCPi, ellipticNome, jacobiAM, jacobiSN, jacobiCN, jacobiDN,
        jacobiSC, jacobiCS, jacobiSD, jacobiDS, jacobiCD, jacobiDC, jacobiNS, jacobiNC, jacobiND)
