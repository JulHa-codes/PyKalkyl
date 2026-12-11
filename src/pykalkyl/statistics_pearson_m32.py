"""M32 Pearson and Johnson distribution systems (pdf, cdf, inverse cdf, sampling)."""

import numpy as np
from scipy import integrate, interpolate, optimize

from .statistical_learning import _outputs


def _real(value, label):
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise TypeError(f"{label} must be real numeric")
    return array.astype(float)


def _scalar(value, label):
    array = _real(value, label)
    if array.size != 1 or not np.isfinite(array.item()):
        raise ValueError(f"{label} must be a finite scalar")
    return float(array.item())


class _Pearson:
    """Standardized (mean 0, variance 1) member of the Pearson family with a closed-form kernel."""

    def __init__(self, skew, kurt):
        b1, b2 = skew * skew, kurt
        if b2 < b1 + 1 - 1e-12:
            raise ValueError("Kurtosis must be at least skewness squared plus one")
        d = 10 * b2 - 12 * b1 - 18
        self.type = None
        tol = 1e-9
        if abs(skew) < tol and abs(kurt - 3) < tol:
            self.type = 0
            self.lo, self.hi = -np.inf, np.inf
            self.c0 = self.c1 = self.c2 = None
            self.logk = lambda y: -0.5 * y * y
            self.zero = 0.0
            return
        if abs(d) < tol:
            raise ValueError("Moments lie on a degenerate boundary of the Pearson system")
        self.c0 = (4 * b2 - 3 * b1) / d
        self.c1 = skew * (b2 + 3) / d
        self.c2 = (2 * b2 - 3 * b1 - 6) / d
        c0, c1, c2 = self.c0, self.c1, self.c2
        a = c1
        self.zero = 0.0
        scale = max(abs(c0), abs(c1), abs(c2), 1.0)
        if abs(c2) < 1e-10 * scale:
            self.type = 3
            s = np.sign(c1)
            self.lo, self.hi = (-c0 / c1, np.inf) if c1 > 0 else (-np.inf, -c0 / c1)
            self.logk = lambda y: -(y / c1 + (c1 - c0 / c1) / c1 * np.log(np.abs(c1 * y + c0)))
            return
        disc = c1 * c1 - 4 * c0 * c2
        if disc > 1e-10 * scale * scale:
            root = np.sqrt(disc)
            r1, r2 = sorted(((-c1 + root) / (2 * c2), (-c1 - root) / (2 * c2)))
            a1, a2 = (r1 + a) / (r1 - r2), (r2 + a) / (r2 - r1)
            if c2 < 0:
                self.lo, self.hi = r1, r2
                self.type = 2 if abs(c1) < 1e-10 * scale else 1
            else:
                self.lo, self.hi = (r2, np.inf) if r2 < 0 else (-np.inf, r1)
                self.type = 6
            self.logk = lambda y: -(a1 * np.log(np.abs(y - r1)) + a2 * np.log(np.abs(y - r2))) / c2
        elif abs(disc) <= 1e-10 * scale * scale:
            r = -c1 / (2 * c2)
            self.type = 5
            self.lo, self.hi = (r, np.inf) if r < 0 else (-np.inf, r)
            self.logk = lambda y: -(np.log(np.abs(y - r)) - (r + a) / (y - r)) / c2
        else:
            self.type = 7 if abs(c1) < 1e-10 * scale else 4
            q = np.sqrt(-disc)
            k = (a - c1 / (2 * c2)) * 2 / q
            self.lo, self.hi = -np.inf, np.inf
            self.logk = lambda y: -np.log(c0 + c1 * y + c2 * y * y) / (2 * c2) - k * np.arctan((2 * c2 * y + c1) / q)
        self._normalize()

    def _normalize(self):
        pass

    def _kernel(self, y):
        with np.errstate(all="ignore"):
            return np.exp(self.logk(y) - self._ref)

    def prepare(self):
        self._ref = float(self.logk(np.array(self.zero)))
        total = integrate.quad(lambda y: float(self._kernel(np.array(y))), self.lo, self.hi,
                               points=None, limit=400, epsabs=0, epsrel=1e-11)[0]
        self.norm = total
        return self

    def pdf(self, y):
        y = np.asarray(y, dtype=float)
        out = np.zeros(y.shape)
        inside = (y > self.lo) & (y < self.hi)
        out[inside] = self._kernel(y[inside]) / self.norm
        return out

    def cdf(self, y):
        flat = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
        result = np.empty(flat.size)
        for i, v in enumerate(flat):
            if v <= self.lo:
                result[i] = 0.0
            elif v >= self.hi:
                result[i] = 1.0
            else:
                value = integrate.quad(lambda t: float(self._kernel(np.array(t))), self.lo, v,
                                       limit=400, epsabs=0, epsrel=1e-11)[0]
                result[i] = min(max(value / self.norm, 0.0), 1.0)
        return result.reshape(np.shape(y))

    def inv(self, p):
        flat = np.atleast_1d(np.asarray(p, dtype=float)).ravel()
        result = np.empty(flat.size)
        for i, u in enumerate(flat):
            if np.isnan(u) or u < 0 or u > 1:
                result[i] = np.nan
            elif u == 0:
                result[i] = self.lo
            elif u == 1:
                result[i] = self.hi
            else:
                lo = self.lo if np.isfinite(self.lo) else -1.0
                hi = self.hi if np.isfinite(self.hi) else 1.0
                step = 1.0
                if not np.isfinite(self.lo):
                    while float(self.cdf(lo)) > u:
                        step *= 2
                        lo = -step
                if not np.isfinite(self.hi):
                    step = 1.0
                    hi = 1.0
                    while float(self.cdf(hi)) < u:
                        step *= 2
                        hi = step
                if np.isfinite(self.lo):
                    lo = self.lo
                if np.isfinite(self.hi):
                    hi = self.hi
                result[i] = optimize.brentq(lambda t: float(self.cdf(t)) - u, lo, hi, xtol=1e-12, rtol=1e-12,
                                            maxiter=300) if lo < hi else lo
        return result.reshape(np.shape(p))


def _build(mu, sigma, skew, kurt):
    mu, sigma = _scalar(mu, "Mean"), _scalar(sigma, "Sigma")
    skew, kurt = _scalar(skew, "Skewness"), _scalar(kurt, "Kurtosis")
    if sigma <= 0:
        raise ValueError("Sigma must be positive")
    return _Pearson(skew, kurt).prepare(), mu, sigma


def pearspdf(x, mu, sigma, skew, kurt):
    """Pearson-system density with given mean, standard deviation, skewness and kurtosis.

    f = pearspdf(x, mu, sigma, skew, kurt)  (kurt >= skew**2 + 1; Pearson types 0-7 chosen automatically).
    The density is evaluated from the closed-form kernel and normalized by numerical quadrature.

    Example: pearspdf([-1, 0, 1], 0, 1, 0.5, 4)
    """
    dist, mu, sigma = _build(mu, sigma, skew, kurt)
    y = (_real(x, "X") - mu) / sigma
    return dist.pdf(y) / sigma


def pearscdf(x, mu, sigma, skew, kurt):
    """Cumulative distribution of a Pearson-system member.

    p = pearscdf(x, mu, sigma, skew, kurt); the integral of the density is computed by adaptive quadrature.

    Example: pearscdf([-1, 0, 1], 0, 1, 0.5, 4)
    """
    dist, mu, sigma = _build(mu, sigma, skew, kurt)
    return dist.cdf((_real(x, "X") - mu) / sigma)


def pearsinv(p, mu, sigma, skew, kurt):
    """Quantile function of a Pearson-system member.

    x = pearsinv(p, mu, sigma, skew, kurt); P outside [0, 1] gives NaN, 0 and 1 give the support ends.

    Example: pearsinv([0.1, 0.5, 0.9], 0, 1, 0.5, 4)
    """
    dist, mu, sigma = _build(mu, sigma, skew, kurt)
    return mu + sigma * dist.inv(_real(p, "P"))


def _shape(args):
    dims = []
    for a in args:
        arr = _real(a, "Size")
        dims.extend(int(v) for v in arr.ravel())
    if not dims:
        dims = [1, 1]
    elif len(dims) == 1:
        dims = [dims[0], dims[0]]
    if any(d < 0 for d in dims):
        raise ValueError("Sizes must be nonnegative")
    return tuple(dims)


def pearsrnd(mu, sigma, skew, kurt, *size, seed=None, nargout=1):
    """Random numbers from a Pearson-system member.

    r = pearsrnd(mu, sigma, skew, kurt, m, n, seed=1); [r, type] = pearsrnd(..., nargout=2) also gives the Pearson type 0-7.
    Sampling inverts a tabulated cumulative distribution (monotone interpolation), so extreme tails are approximate.

    Example: pearsrnd(0, 1, 0.5, 4, 3, 2, seed=1)
    """
    dist, mu, sigma = _build(mu, sigma, skew, kurt)
    shape = _shape(size)
    count = int(np.prod(shape))
    if count == 0:
        return _outputs(nargout, np.zeros(shape), dist.type)
    # tabulate the cdf on a mapped grid clustered towards the support ends
    t = (1 - np.cos(np.pi * np.linspace(0, 1, 801)[1:-1])) / 2
    lo, hi = dist.lo, dist.hi
    if np.isfinite(lo) and np.isfinite(hi):
        grid = lo + (hi - lo) * t
    elif np.isfinite(lo):
        grid = lo + t / (1 - t) * 1.0
    elif np.isfinite(hi):
        grid = hi - (1 - t) / t * 1.0
    else:
        grid = np.tan(np.pi * (t - 0.5))
    grid = np.unique(grid)
    cum = np.empty(grid.size)
    edge = lo
    total = 0.0
    for i, g in enumerate(grid):
        left = edge if i == 0 else grid[i - 1]
        total += integrate.quad(lambda s: float(dist._kernel(np.array(s))), left, g,
                                limit=200, epsabs=0, epsrel=1e-9)[0]
        cum[i] = total
    cum = cum / dist.norm
    keep = np.concatenate(([True], np.diff(cum) > 1e-15))
    spline = interpolate.PchipInterpolator(cum[keep], grid[keep], extrapolate=True)
    rng = np.random.default_rng(seed)
    u = np.clip(rng.random(count), cum[keep][0], cum[keep][-1])
    r = mu + sigma * spline(u)
    return _outputs(nargout, r.reshape(shape), dist.type)


def _johnson_fit(q):
    """Fit a Johnson curve by the Slifker-Shapiro rule on quantiles at z = -1.5, -0.5, 0.5, 1.5."""
    z = 0.5
    x1, x2, x3, x4 = q
    m, n, p = x4 - x3, x2 - x1, x3 - x2
    if p <= 0 or m <= 0 or n <= 0:
        raise ValueError("Quantiles must be strictly increasing")
    ratio = m * n / p**2
    if abs(m - n) < 1e-9 * (m + n) and abs(ratio - 1) < 1e-9 * 4 + 1e-12 and abs(m - p) < 1e-9 * (m + p):
        return "SN", (0.0, 1.0, (x2 + x3) / 2, p), None
    if abs(ratio - 1) < 1e-9:
        if m < n:
            kind, (g, e, ep, _), _ = _johnson_fit(-q[::-1])
            return "SL", (-g, -e, -ep, -1.0), None
        eta = 2 * z / np.log(m / p)
        gamma = eta * np.log((m / p - 1) / (p * np.sqrt(m / p)))
        eps = (x2 + x3) / 2 - 0.5 * p * (m / p + 1) / (m / p - 1)
        return "SL", (gamma, eta, eps, 1.0), None
    if ratio > 1:
        s = m / p + n / p
        eta = 2 * z / np.arccosh(0.5 * s)
        root = np.sqrt(ratio - 1)
        gamma = eta * np.arcsinh((n / p - m / p) / (2 * root))
        lam = 2 * p * root / ((s - 2) * np.sqrt(s + 2))
        eps = (x2 + x3) / 2 + p * (n / p - m / p) / (2 * (s - 2))
        return "SU", (gamma, eta, eps, lam), None
    return "SB", _johnson_sb(q), None


def _johnson_sb(q):
    x1, x2, x3, x4 = q
    zs = np.array([-1.5, -0.5, 0.5, 1.5])
    target = np.array([(x2 - x1) / (x4 - x3), (x3 - x2) / (x4 - x3)])

    def u_of(gamma, eta):
        return 1.0 / (1.0 + np.exp(-(zs - gamma) / eta))

    def residual(v):
        u = u_of(v[0], np.exp(v[1]))
        return np.array([(u[1] - u[0]) / (u[3] - u[2]), (u[2] - u[1]) / (u[3] - u[2])]) - target

    best = None
    for g0 in (0.0, -2.0, 2.0, -5.0, 5.0):
        for e0 in (0.0, -1.0, 1.0):
            sol = optimize.root(residual, [g0, e0], method="hybr", tol=1e-13)
            if sol.success and np.max(np.abs(residual(sol.x))) < 1e-9:
                best = sol.x
                break
        if best is not None:
            break
    if best is None:
        raise ValueError("Could not fit a bounded Johnson curve to these quantiles")
    gamma, eta = best[0], float(np.exp(best[1]))
    u = u_of(gamma, eta)
    lam = (x4 - x3) / (u[3] - u[2])
    return gamma, eta, x1 - lam * u[0], lam


def _johnson_apply(kind, coefs, z):
    gamma, eta, eps, lam = coefs
    w = (z - gamma) / eta
    if kind == "SN":
        return eps + lam * z
    if kind == "SL":
        return eps + lam * np.exp(w)
    if kind == "SU":
        return eps + lam * np.sinh(w)
    return eps + lam / (1 + np.exp(-w))


def johnsrnd(quantiles, *size, seed=None, nargout=1):
    """Random numbers from the Johnson curve matching four quantiles.

    r = johnsrnd([x1 x2 x3 x4], m, n, seed=1); [r, type, coefs] = johnsrnd(..., nargout=3), type in SN/SL/SB/SU and coefs = [gamma eta epsilon lambda].
    The four quantiles belong to standard normal points -1.5, -0.5, 0.5, 1.5 (a 2x4 matrix with evenly spaced first row is also accepted); the fit uses the Slifker-Shapiro quantile rule. For SL, lambda holds the orientation sign (+1 right tail, -1 left tail).

    Example: johnsrnd([-1.2, -0.4, 0.5, 2.1], 2, 3, seed=2)
    """
    q = _real(quantiles, "Quantiles")
    if q.shape == (2, 4):
        zs, vals = q[0], q[1]
        if not np.allclose(np.diff(zs), np.diff(zs)[0]):
            raise ValueError("Normal quantiles must be evenly spaced")
        if abs(zs[1] - zs[0] - 1.0) > 1e-9:
            z = np.array([-1.5, -0.5, 0.5, 1.5])
            q = np.interp(z, zs, vals)
        else:
            q = vals
    q = q.ravel()
    if q.size != 4 or not np.all(np.isfinite(q)) or np.any(np.diff(q) <= 0):
        raise ValueError("Quantiles must be four increasing finite values")
    kind, coefs, _ = _johnson_fit(q)
    shape = _shape(size) if size else (1, 1)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(shape)
    r = _johnson_apply(kind, coefs, z)
    return _outputs(nargout, r, kind, np.array(coefs, dtype=float))


def numeric_stats_m32_pearson_groups():
    return {"Statistics": (pearspdf, pearscdf, pearsinv, pearsrnd, johnsrnd)}
