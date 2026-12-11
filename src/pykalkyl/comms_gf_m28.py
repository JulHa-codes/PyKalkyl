"""Galois-field polynomial arithmetic, source coding, analog and amplitude-phase modulation, interleaving."""

import numpy as np
from scipy import signal

from .catalog import _integer
from .comms_util_m28 import positive, prime, real, residues, ret, scalar
from .statistical_learning import _outputs


def _pad(a, b):
    n = max(a.shape[-1], b.shape[-1])
    return (np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, n - a.shape[-1])]),
            np.pad(b, [(0, 0)] * (b.ndim - 1) + [(0, n - b.shape[-1])]))


def _combine(a, b, p, sign):
    pf = prime(p)
    x, y = residues(a, pf, "a"), residues(b, pf, "b")
    if x.ndim <= 1 and y.ndim <= 1:
        x, y = _pad(np.atleast_1d(x), np.atleast_1d(y))
    return ret(np.mod(x + sign * y, pf))


def gfadd(a, b, p=2):
    """Add two polynomials (ascending coefficient vectors, zero-padded) or equal-size arrays over GF(p), p prime.

    Example: gfadd([1, 1, 0, 1], [1, 1], 2)
    """
    return _combine(a, b, p, 1)


def gfsub(a, b, p=2):
    """Subtract polynomial b from a over GF(p), p prime (ascending coefficient vectors, zero-padded).

    Example: gfsub([1, 2, 1], [2, 2], 3)
    """
    return _combine(a, b, p, -1)


def gfmul(a, b, p=2):
    """Multiply elements of GF(p) elementwise (p prime) with scalar expansion.

    Example: gfmul([1, 2, 2], 2, 3)
    """
    pf = prime(p)
    return ret(np.mod(residues(a, pf, "a") * residues(b, pf, "b"), pf))


def gfdiv(a, b, p=2):
    """Divide elements of GF(p) elementwise (p prime); the divisor must be nonzero.

    Example: gfdiv([1, 2, 2], 2, 3)
    """
    pf = prime(p)
    x, y = np.broadcast_arrays(residues(a, pf, "a"), residues(b, pf, "b"))
    if np.any(y == 0):
        raise ValueError("Cannot divide by zero in GF(p)")
    inverse = np.vectorize(lambda v: pow(int(v), -1, pf), otypes=[np.int64])(y)
    return ret(np.mod(x * inverse, pf))


def gfconv(a, b, p=2):
    """Multiply two polynomials over GF(p), p prime, with ascending coefficient vectors.

    Example: gfconv([1, 1, 1], [1, 1], 2)
    """
    pf = prime(p)
    x, y = residues(a, pf, "a"), residues(b, pf, "b")
    if x.ndim != 1 or y.ndim != 1 or not x.size or not y.size:
        raise ValueError("Polynomials must be nonempty vectors")
    return np.mod(np.convolve(x, y), pf)


def gftrunc(a):
    """Remove trailing (highest-order) zero coefficients from an ascending polynomial vector, keeping one element.

    Example: gftrunc([1, 0, 1, 0, 0])
    """
    x = np.asarray(a)
    if x.ndim != 1 or not x.size:
        raise ValueError("Polynomial must be a nonempty vector")
    nz = np.flatnonzero(x)
    return x[:(nz[-1] + 1 if nz.size else 1)]


def gfdeconv(b, a, p=2, *, nargout=1):
    """Divide polynomial b by a over GF(p), p prime (ascending vectors); returns quotient and remainder.

    Example: q, r = gfdeconv([1, 0, 0, 1, 1], [1, 1], 2, nargout=2)
    """
    pf = prime(p)
    num, den = gftrunc(residues(b, pf, "b")).astype(np.int64), gftrunc(residues(a, pf, "a")).astype(np.int64)
    if not den[-1]:
        raise ValueError("Divisor must be nonzero")
    inv = pow(int(den[-1]), -1, pf)
    r, q = num.copy(), np.zeros(max(len(num) - len(den) + 1, 1), np.int64)
    for k in range(len(num) - len(den), -1, -1):
        c = (r[k + len(den) - 1] * inv) % pf
        q[k] = c
        r[k:k + len(den)] = (r[k:k + len(den)] - c * den) % pf
    return _outputs(nargout, q, gftrunc(r[:max(len(den) - 1, 1)]))


def _eliminate(m, pf):
    m = m.copy()
    row, pivots = 0, []
    for col in range(m.shape[1] - (0)):
        if row >= m.shape[0]:
            break
        hit = np.flatnonzero(m[row:, col])
        if not hit.size:
            continue
        m[[row, row + hit[0]]] = m[[row + hit[0], row]]
        m[row] = (m[row] * pow(int(m[row, col]), -1, pf)) % pf
        for other in range(m.shape[0]):
            if other != row and m[other, col]:
                m[other] = (m[other] - m[other, col] * m[row]) % pf
        pivots.append(col)
        row += 1
    return m, pivots


def gfrank(A, p=2):
    """Return the rank of a matrix over GF(p), p prime.

    Example: gfrank([[1, 1, 0], [0, 1, 1], [1, 0, 1]], 2)
    """
    pf = prime(p)
    a = residues(A, pf, "A")
    if a.ndim != 2:
        raise ValueError("A must be a matrix")
    return len(_eliminate(a, pf)[1])


def gflineq(A, b, p=2, *, nargout=1):
    """Solve A*x = b over GF(p), p prime, returning x (free variables zero) and a validity flag.

    Example: x, vld = gflineq([[1, 0], [1, 1]], [1, 0], 2, nargout=2)
    """
    pf = prime(p)
    a, rhs = residues(A, pf, "A"), residues(b, pf, "b").reshape(-1)
    if a.ndim != 2 or rhs.size != a.shape[0]:
        raise ValueError("A must be a matrix and b a vector with one entry per row")
    m, pivots = _eliminate(np.column_stack((a, rhs)), pf)
    if a.shape[1] in pivots:
        return _outputs(nargout, np.zeros(a.shape[1], np.int64), 0)
    x = np.zeros(a.shape[1], np.int64)
    for row, col in enumerate(pivots):
        x[col] = m[row, -1]
    return _outputs(nargout, x, 1)


def gffilter(b, a, x, p=2):
    """Filter the GF(p) sequence x with numerator b and denominator a (a[0] nonzero), p prime.

    Example: gffilter([1, 1], [1], [1, 0, 1, 1], 2)
    """
    pf = prime(p)
    num, den, sig = (residues(v, pf, n).reshape(-1).astype(np.int64) for v, n in ((b, "b"), (a, "a"), (x, "x")))
    if not den.size or not den[0]:
        raise ValueError("Leading denominator coefficient must be nonzero")
    inv = pow(int(den[0]), -1, pf)
    y = np.zeros(sig.size, np.int64)
    for n in range(sig.size):
        acc = sum(num[k] * sig[n - k] for k in range(min(len(num), n + 1)))
        acc -= sum(den[k] * y[n - k] for k in range(1, min(len(den), n + 1)))
        y[n] = (acc * inv) % pf
    return y


def gfweight(genmat, n=None):
    """Return the minimum Hamming weight of a binary linear code from a generator matrix or cyclic generator polynomial.

    For a cyclic code pass the ascending generator polynomial and the codeword length n; at most 20 message bits.

    Example: gfweight([[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 0, 1, 1], [0, 0, 1, 0, 1, 1, 1], [0, 0, 0, 1, 1, 0, 1]])
    """
    g = residues(genmat, 2, "Generator")
    if n is not None:
        poly = gftrunc(g.reshape(-1))
        length = _integer(n, 2, "Codeword length")
        k = length - len(poly) + 1
        if k < 1:
            raise ValueError("Generator polynomial degree must be less than n")
        g = np.zeros((k, length), np.int64)
        for i in range(k):
            g[i, i:i + len(poly)] = poly
    if g.ndim != 2:
        raise ValueError("Generator must be a matrix")
    k = g.shape[0]
    if k > 20:
        raise ValueError("At most 20 message bits are supported")
    messages = (np.arange(1, 2 ** k)[:, None] >> np.arange(k)) & 1
    return int(np.min(np.sum((messages @ g) % 2, axis=1)))


def _mulmod(a, b, poly, m):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a >> m & 1:
            a ^= poly
    return r


def _powmod(e, poly, m):
    result, base = 1, 2
    while e:
        if e & 1:
            result = _mulmod(result, base, poly, m)
        base = _mulmod(base, base, poly, m)
        e >>= 1
    return result


def _is_primitive(poly):
    m = int(poly).bit_length() - 1
    if m < 1 or not poly & 1:
        return False
    order = 2 ** m - 1
    if m == 1:
        return poly == 3
    if _powmod(order, poly, m) != 1:
        return False
    rest, q = order, 2
    while q * q <= rest:
        if rest % q == 0:
            if _powmod(order // q, poly, m) == 1:
                return False
            while rest % q == 0:
                rest //= q
        q += 1
    return rest == 1 or _powmod(order // rest, poly, m) != 1


def isprimitive(a):
    """Test whether binary polynomials given as decimal integers (bit k is the x^k coefficient) are primitive.

    Example: isprimitive([19, 21, 25])
    """
    x = np.asarray(a)
    if x.dtype.kind not in "iu" and not (x.dtype.kind == "f" and np.all(x == np.round(x))):
        raise ValueError("Polynomials must be positive integers")
    x = x.astype(np.int64)
    if np.any(x < 3):
        raise ValueError("Polynomials must be at least degree 1")
    if np.any(x >= 2 ** 17):
        raise ValueError("Degrees up to 16 are supported")
    return ret(np.vectorize(_is_primitive, otypes=[bool])(x))


def primpoly(m, opt="min"):
    """Return primitive binary polynomials of degree m (2 to 16) in decimal form.

    opt: 'min' (default, fewest nonzero terms, smallest value), 'max' (most nonzero terms, largest value),
    'all', or an integer count of nonzero terms (all matches returned).

    Example: primpoly(4, 'all')
    """
    deg = _integer(m, 2, "Degree")
    if deg > 16:
        raise ValueError("Degree must be from 2 through 16")
    found = [c for c in range(2 ** deg + 1, 2 ** (deg + 1), 2) if _is_primitive(c)]
    weights = [bin(c).count("1") for c in found]
    if isinstance(opt, str):
        key = opt.lower()
        if key == "all":
            return np.array(found)
        if key == "min":
            return min(c for c, w in zip(found, weights) if w == min(weights))
        if key == "max":
            return max(c for c, w in zip(found, weights) if w == max(weights))
        raise ValueError("opt must be 'min', 'max', 'all' or an integer term count")
    k = _integer(opt, 2, "Term count")
    out = [c for c, w in zip(found, weights) if w == k]
    if not out:
        raise ValueError("No primitive polynomial has that many nonzero terms")
    return out[0] if len(out) == 1 else np.array(out)


def gfprimdf(m, p=2):
    """Return the minimum-weight primitive polynomial of degree m over GF(2) as ascending coefficients.

    Only p = 2 is supported.

    Example: gfprimdf(3)
    """
    if prime(p) != 2:
        raise ValueError("Only p = 2 is supported")
    value = int(primpoly(m, "min"))
    return np.array([(value >> k) & 1 for k in range(value.bit_length())])


def bchnumerr(n):
    """Return the valid BCH message lengths and error-correction capabilities for codeword length n = 2^m - 1.

    Outputs are the count num, the message lengths k and the corresponding capabilities t.

    Example: num, k, t = bchnumerr(15)
    """
    length = _integer(n, 3, "Codeword length")
    m = (length + 1).bit_length() - 1
    if 2 ** m - 1 != length or m > 12:
        raise ValueError("Codeword length must be 2^m - 1 with m from 2 through 12")
    seen, ks, ts = set(), [], []
    roots = set()
    for design in range(1, length // 2 + 1):
        for r in (2 * design - 1, 2 * design):
            c = r % length
            while c not in roots:
                roots.add(c)
                c = c * 2 % length
        k = length - len(roots)
        run = 0
        while (run + 1) in roots:
            run += 1
        if k > 1 and k not in seen:
            seen.add(k)
            ks.append(k)
            ts.append(run // 2)
        if k <= 1:
            break
    return (len(ks), np.array(ks), np.array(ts))


def lloyds(training_set, ini_codebook, tol=1e-7, *, nargout=1):
    """Optimize a scalar quantizer with the Lloyd algorithm; returns partition, codebook, distortion and relative change.

    ini_codebook is a vector or an integer N (centres of N equal bins between the data minimum and maximum).

    Example: partition, codebook, distor = lloyds([1, 2, 2.5, 7, 8, 9], [1, 5, 9], nargout=3)
    """
    x = real(training_set, "Training set").ravel()
    if not x.size:
        raise ValueError("Training set must be nonempty")
    c = real(ini_codebook, "Initial codebook").ravel()
    if c.size == 1 and c[0] >= 1 and c[0] == round(c[0]):
        n = int(c[0])
        edges = np.linspace(x.min(), x.max(), n + 1)
        c = (edges[:-1] + edges[1:]) / 2
    c = np.sort(c)
    t = scalar(tol, "Tolerance")
    previous, rel = None, np.inf
    for _ in range(1000):
        part = (c[:-1] + c[1:]) / 2
        idx = np.searchsorted(part, x)
        dist = float(np.mean((x - c[idx]) ** 2))
        rel = abs(previous - dist) / dist if previous is not None and dist else 0.0 if not dist else np.inf
        if dist == 0 or (previous is not None and rel < t):
            break
        previous = dist
        for j in range(c.size):
            members = x[idx == j]
            if members.size:
                c[j] = members.mean()
        c = np.sort(c)
    return _outputs(nargout, (c[:-1] + c[1:]) / 2, c, dist, rel)


def _predict(predictor):
    p = real(predictor, "Predictor").ravel()
    if p.size < 2 or p[0] != 0:
        raise ValueError("Predictor must be [0, p1, p2, ...]")
    return p


def dpcmenco(sig, codebook, partition, predictor, *, nargout=1):
    """Differential PCM encode a signal; returns zero-based quantizer indices and quantized prediction errors.

    predictor is [0, p1, ..., pm]; prediction uses the reconstructed past samples.

    Example: indx, quants = dpcmenco([1, 2, 3, 4], [-1, 0, 1], [-0.5, 0.5], [0, 1], nargout=2)
    """
    x, cb, part, p = (real(v, n).ravel() for v, n in ((sig, "Signal"), (codebook, "Codebook"),
                                                      (partition, "Partition"), (predictor, "Predictor")))
    _predict(p)
    if cb.size != part.size + 1:
        raise ValueError("Codebook must have one more entry than the partition")
    rec = np.zeros(x.size)
    idx = np.zeros(x.size, dtype=np.int64)
    for n in range(x.size):
        pred = sum(p[j] * rec[n - j] for j in range(1, min(len(p), n + 1)))
        idx[n] = int(np.searchsorted(part, x[n] - pred))
        rec[n] = pred + cb[idx[n]]
    return _outputs(nargout, idx, cb[idx])


def dpcmdeco(indx, codebook, predictor):
    """Differential PCM decode zero-based indices using a codebook and predictor [0, p1, ..., pm].

    Example: dpcmdeco([2, 2, 2, 2], [-1, 0, 1], [0, 1])
    """
    ind, cb, p = np.asarray(indx).ravel(), real(codebook, "Codebook").ravel(), real(predictor, "Predictor").ravel()
    _predict(p)
    if ind.dtype.kind not in "iu" and not np.all(ind == np.round(ind)):
        raise ValueError("Indices must be integers")
    ind = ind.astype(np.int64)
    if np.any((ind < 0) | (ind >= cb.size)):
        raise ValueError("Indices must address the codebook")
    rec = np.zeros(ind.size)
    for n in range(ind.size):
        rec[n] = sum(p[j] * rec[n - j] for j in range(1, min(len(p), n + 1))) + cb[ind[n]]
    return rec


def _carrier(y, fc, fs, phase):
    f, s = scalar(positive(fc, "Fc")), scalar(positive(fs, "Fs"))
    if f >= s / 2:
        raise ValueError("Fc must be below Fs/2")
    t = np.arange(y.shape[0]) / s
    arg = 2 * np.pi * f * t + scalar(phase, "ini_phase")
    return (arg.reshape(-1, 1) if y.ndim == 2 else arg), f, s


def ssbmod(x, Fc, Fs, ini_phase=0, sideband="lower"):
    """Single-sideband amplitude modulate a signal (columns for matrices); sideband is 'lower' (default) or 'upper'.

    Example: ssbmod([0, 0.5, 1, 0.5, 0, -0.5, -1, -0.5], 100, 1000)
    """
    sig = real(x, "Signal")
    if sig.ndim not in (1, 2):
        raise ValueError("Signal must be a vector or matrix")
    if sideband not in ("lower", "upper"):
        raise ValueError("sideband must be 'lower' or 'upper'")
    arg, _, _ = _carrier(sig, Fc, Fs, ini_phase)
    h = signal.hilbert(sig, axis=0).imag
    return sig * np.cos(arg) + (1 if sideband == "lower" else -1) * h * np.sin(arg)


def ssbdemod(y, Fc, Fs, ini_phase=0, num=None, den=None):
    """Demodulate a single-sideband signal with a causal low-pass filter (default fifth-order Butterworth at Fc).

    Example: ssbdemod(ssbmod([0, 0.5, 1, 0.5, 0, -0.5, -1, -0.5], 100, 1000), 100, 1000)
    """
    sig = real(y, "Signal")
    if sig.ndim not in (1, 2):
        raise ValueError("Signal must be a vector or matrix")
    arg, f, s = _carrier(sig, Fc, Fs, ini_phase)
    if (num is None) != (den is None):
        raise ValueError("Supply both num and den, or neither")
    b, a = signal.butter(5, f * 2 / s) if num is None else (real(num, "num").ravel(), real(den, "den").ravel())
    return signal.lfilter(b, a, 2 * sig * np.cos(arg), axis=0)


def _apsk(M, radii, phase):
    m = real(M, "M").ravel()
    r = real(radii, "radii").ravel()
    if m.size != r.size or np.any(m < 1) or np.any(m != np.round(m)) or np.any(r <= 0):
        raise ValueError("M and radii need one positive entry per ring")
    ph = np.broadcast_to(real(phase, "phaseoffset").ravel(), r.shape) if np.size(phase) in (1, r.size) else None
    if ph is None:
        raise ValueError("phaseoffset must be a scalar or one value per ring")
    return np.concatenate([rad * np.exp(1j * (2 * np.pi * np.arange(int(k)) / k + o)) for k, rad, o in zip(m, r, ph)])


def apskmod(x, M, radii, phaseoffset=0):
    """Map integers to an APSK constellation; M gives points per ring, radii the ring radii (radians for the offset).

    Symbols are numbered ring by ring (innermost first) in order of increasing angle (binary order).

    Example: apskmod([0, 1, 2, 5], [4, 8], [1, 2.5], 0)
    """
    c = _apsk(M, radii, phaseoffset)
    s = np.asarray(x)
    if s.dtype.kind not in "iu" and not (s.dtype.kind == "f" and np.all(s == np.round(s))):
        raise ValueError("Symbols must be integers")
    s = s.astype(np.int64)
    if np.any((s < 0) | (s >= c.size)):
        raise ValueError(f"Symbols must be from 0 through {c.size - 1}")
    return ret(c[s])


def apskdemod(y, M, radii, phaseoffset=0):
    """Return the integer symbol of the nearest APSK constellation point for each received sample.

    Example: apskdemod([1, 2.5j], [4, 8], [1, 2.5], 0)
    """
    c = _apsk(M, radii, phaseoffset)
    r = np.asarray(y)
    if r.dtype.kind not in "iufc":
        raise ValueError("Received samples must be numeric")
    return ret(np.argmin(np.abs(r[..., None] - c), axis=-1))


def _branch_delay(data, nrows, slope, reverse):
    x = np.asarray(data)
    if x.ndim == 2 and 1 in x.shape:
        shape, x = x.shape, x.ravel()
    else:
        shape = None
    if x.ndim != 1:
        raise ValueError("Data must be a vector")
    n, s = _integer(nrows, 1, "nrows"), _integer(slope, 1, "slope")
    out = np.zeros_like(x)
    for i in range(x.size):
        b = i % n
        d = ((n - 1 - b) if reverse else b) * s * n
        if i - d >= 0:
            out[i] = x[i - d]
    return out.reshape(shape) if shape else out


def convintrlv(data, nrows, slope):
    """Apply a Forney convolutional interleaver with nrows branches and delay slope*(branch index), zero initial state.

    Example: convintrlv([1, 2, 3, 4, 5, 6, 7, 8], 2, 1)
    """
    return _branch_delay(data, nrows, slope, False)


def convdeintrlv(data, nrows, slope):
    """Apply the matching convolutional deinterleaver (branch delays reversed), zero initial state.

    Example: convdeintrlv([1, 2, 3, 4, 5, 6, 7, 8], 2, 1)
    """
    return _branch_delay(data, nrows, slope, True)
