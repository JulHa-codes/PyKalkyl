"""M34 forward error correction: arithmetic coding, BCH, block codes, LDPC, Reed-Solomon, Viterbi based decoders."""

import math

import numpy as np

from .comms_gfcode_m32 import _tables, bchgenpoly
from .comms_util_m28 import number, positive, real, scalar


def _bit_array(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isin(a, (0, 1))):
        raise ValueError(f"{label} must contain only 0 and 1")
    return a.astype(np.int64)


def _int_scalar(value, label, low=None, high=None):
    v = scalar(value, label)
    if v != round(v) or (low is not None and v < low) or (high is not None and v > high):
        raise ValueError(f"{label} must be an integer" + (f" of at least {low}" if low is not None else ""))
    return int(v)


# ---------------------------------------------------------------- arithmetic coding

_PREC = 32
_TOP = (1 << _PREC) - 1
_HALF = 1 << (_PREC - 1)
_QUARTER = 1 << (_PREC - 2)


def _counts(counts):
    c = real(counts, "counts").reshape(-1)
    if c.size < 2 or np.any(c < 1) or np.any(c != np.round(c)):
        raise ValueError("counts must be positive integers for at least two symbols")
    if c.sum() >= _QUARTER:
        raise ValueError("The sum of counts is too large")
    c = c.astype(np.int64)
    return np.concatenate(([0], np.cumsum(c))).tolist()


def arithenco(seq, counts):
    """Arithmetic code (bit vector) of a sequence of symbols 1..N with the given integer occurrence counts.

    Uses 32-bit integer range coding with carry-free bit stuffing; arithdeco needs the number of symbols to invert it.

    Example: arithenco([1, 2, 1, 1, 3, 2], [5, 3, 2])
    """
    cum = _counts(counts)
    s = real(seq, "seq").reshape(-1)
    if s.size == 0 or np.any(s != np.round(s)) or np.any(s < 1) or np.any(s > len(cum) - 1):
        raise ValueError("seq must contain symbols between 1 and the number of counts")
    total = cum[-1]
    low, high, pending, out = 0, _TOP, 0, []

    def emit(bit):
        nonlocal pending
        out.append(bit)
        out.extend([1 - bit] * pending)
        pending = 0

    for sym in s.astype(int):
        span = high - low + 1
        high = low + span * cum[sym] // total - 1
        low = low + span * cum[sym - 1] // total
        while True:
            if high < _HALF:
                emit(0)
            elif low >= _HALF:
                emit(1)
                low -= _HALF
                high -= _HALF
            elif low >= _QUARTER and high < _HALF + _QUARTER:
                pending += 1
                low -= _QUARTER
                high -= _QUARTER
            else:
                break
            low, high = 2 * low, 2 * high + 1
    pending += 1
    emit(0 if low < _QUARTER else 1)
    return np.array(out, dtype=np.int64)


def arithdeco(code, counts, len_):
    """Decode len_ symbols (values 1..N) from an arithmetic code produced by arithenco with the same counts.

    Example: arithdeco(arithenco([1, 2, 1, 1, 3, 2], [5, 3, 2]), [5, 3, 2], 6)
    """
    cum = _counts(counts)
    bits = _bit_array(code, "code").reshape(-1)
    n = _int_scalar(len_, "len", 0)
    total = cum[-1]
    pos = 0

    def nxt():
        nonlocal pos
        b = int(bits[pos]) if pos < bits.size else 0
        pos += 1
        return b

    value = 0
    for _ in range(_PREC):
        value = (value << 1) | nxt()
    low, high, out = 0, _TOP, []
    for _ in range(n):
        span = high - low + 1
        scaled = ((value - low + 1) * total - 1) // span
        sym = int(np.searchsorted(cum, scaled, side="right"))
        sym = min(max(sym, 1), len(cum) - 1)
        high = low + span * cum[sym] // total - 1
        low = low + span * cum[sym - 1] // total
        while True:
            if high < _HALF:
                pass
            elif low >= _HALF:
                value -= _HALF
                low -= _HALF
                high -= _HALF
            elif low >= _QUARTER and high < _HALF + _QUARTER:
                value -= _QUARTER
                low -= _QUARTER
                high -= _QUARTER
            else:
                break
            low, high = 2 * low, 2 * high + 1
            value = (value << 1) | nxt()
        out.append(sym)
    return np.array(out, dtype=np.int64)


# ---------------------------------------------------------------- GF(2) helpers and block codes

def _blocks(msg, k, label):
    a = _bit_array(msg, label)
    if a.ndim == 1:
        if a.size % k:
            raise ValueError(f"{label} length must be a multiple of {k}")
        return a.reshape(-1, k), True
    if a.ndim == 2 and a.shape[1] == k:
        return a, False
    raise ValueError(f"{label} must be a vector or a matrix with {k} columns")


def _gf2_rref(mat):
    m = mat.copy() % 2
    pivots, r = [], 0
    for c in range(m.shape[1]):
        rows = np.nonzero(m[r:, c])[0]
        if rows.size == 0:
            continue
        p = rows[0] + r
        m[[r, p]] = m[[p, r]]
        for i in range(m.shape[0]):
            if i != r and m[i, c]:
                m[i] ^= m[r]
        pivots.append(c)
        r += 1
        if r == m.shape[0]:
            break
    return m, pivots


def _parity_check_from_generator(g):
    k, n = g.shape
    rref, piv = _gf2_rref(g)
    if len(piv) != k:
        raise ValueError("Generator matrix must have full row rank")
    free = [c for c in range(n) if c not in piv]
    h = np.zeros((n - k, n), dtype=np.int64)
    for row, f in enumerate(free):
        h[row, f] = 1
        for i, p in enumerate(piv):
            h[row, p] = rref[i, f]
    return h


def _poly_mod2(num, den):
    """Remainder of binary polynomials given as Python ints (bit i = coefficient of x^i)."""
    dd = den.bit_length()
    while num.bit_length() >= dd:
        num ^= den << (num.bit_length() - dd)
    return num


def _gen_from_coeffs(coeffs):
    return int("".join(str(int(c)) for c in coeffs), 2)


def _cyclic_encode_rows(rows, n, k, gpoly):
    out = np.zeros((rows.shape[0], n), dtype=np.int64)
    for i, r in enumerate(rows):
        m = int("".join(map(str, r)), 2)
        rem = _poly_mod2(m << (n - k), gpoly)
        out[i, :k] = r
        for j in range(n - k):
            out[i, k + j] = (rem >> (n - k - 1 - j)) & 1
    return out


def bchenc(msg, n, k):
    """Systematic narrow-sense BCH encoding (message bits first, then parity) for n = 2^m - 1 and a valid k.

    msg is a bit vector with a multiple of k entries, or a matrix with k columns (one message per row).

    Example: bchenc([1, 0, 1, 1, 0, 0, 1], 15, 7)
    """
    nn, kk = _int_scalar(n, "n", 7), _int_scalar(k, "k", 1)
    g = bchgenpoly(nn, kk)
    rows, vec = _blocks(msg, kk, "msg")
    code = _cyclic_encode_rows(rows, nn, kk, _gen_from_coeffs(g))
    return code.reshape(-1) if vec else code


def _gf_poly_eval(poly, x, exp, log):
    acc = 0
    for c in poly[::-1]:
        acc = (int(exp[log[acc] + log[x]]) if acc and x else 0) ^ c
    return acc


def _bm(syn, exp, log, size):
    """Berlekamp-Massey over GF(2^m); syn[i] = S_{i+1}. Returns the locator polynomial (ascending)."""
    def mul(a, b):
        return int(exp[log[a] + log[b]]) if a and b else 0

    def inv(a):
        return int(exp[(size - 1 - log[a]) % (size - 1)])

    lam, prev, ell, shift, b = [1], [1], 0, 1, 1
    for i, _ in enumerate(syn):
        d = syn[i]
        for j in range(1, ell + 1):
            if j < len(lam):
                d ^= mul(lam[j], syn[i - j])
        if d == 0:
            shift += 1
            continue
        coef = mul(d, inv(b))
        new = lam + [0] * max(0, len(prev) + shift - len(lam))
        for j, pj in enumerate(prev):
            new[j + shift] ^= mul(coef, pj)
        if 2 * ell <= i:
            prev, ell, b, shift = lam, i + 1 - ell, d, 1
        else:
            shift += 1
        lam = new
    while len(lam) > 1 and lam[-1] == 0:
        lam.pop()
    return lam, ell


def bchdec(code, n, k):
    """Decode narrow-sense BCH words (message first); returns (message, numerr, corrected_code).

    numerr is the number of corrected bit errors per word (a plain number for a single word), or -1 when the word is uncorrectable (it is returned unchanged).

    Example: bchdec([1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], 15, 7)
    """
    nn, kk = _int_scalar(n, "n", 7), _int_scalar(k, "k", 1)
    g, t = bchgenpoly(nn, kk, nargout=2)
    m = int(round(math.log2(nn + 1)))
    exp, log = _tables(m)
    rows, vec = _blocks(code, nn, "code")
    out, errs = rows.copy(), []
    for w, r in enumerate(rows):
        syn = []
        for j in range(1, 2 * t + 1):
            s = 0
            for pos in np.nonzero(r)[0]:
                s ^= int(exp[(j * (nn - 1 - pos)) % nn])
            syn.append(s)
        if not any(syn):
            errs.append(0)
            continue
        lam, ell = _bm(syn, exp, log, nn + 1)
        found = [d for d in range(nn) if _gf_poly_eval(lam, int(exp[(nn - d) % nn]), exp, log) == 0]
        if ell > t or len(found) != ell:
            errs.append(-1)
            continue
        for d in found:
            out[w, nn - 1 - d] ^= 1
        errs.append(len(found))
    errs = np.array(errs)
    msg = out[:, :kk]
    if vec:
        return msg.reshape(-1), (int(errs[0]) if errs.size == 1 else errs), out.reshape(-1)
    return msg, errs, out


def _block_code(n, k, kind, genmat):
    key = str(kind).lower()
    if key == "linear":
        if genmat is None:
            raise ValueError("The linear code needs a generator matrix")
        g = _bit_array(genmat, "genmat")
        if g.shape != (k, n):
            raise ValueError("genmat must be k-by-n")
        return g
    if key in ("hamming", "cyclic"):
        if key == "hamming":
            m = int(round(math.log2(n + 1)))
            if 2 ** m - 1 != n or n - m != k or not 3 <= m <= 16:
                raise ValueError("A Hamming code needs n = 2^m - 1 and k = n - m")
            poly = _tables_poly(m)
        else:
            if genmat is None:
                raise ValueError("The cyclic code needs a generator polynomial (descending bit coefficients)")
            poly = _gen_from_coeffs(_bit_array(genmat, "genpoly").reshape(-1))
            if poly.bit_length() != n - k + 1 or (poly & 1) == 0 or _poly_mod2((1 << n) | 1, poly) != 0:
                raise ValueError("genpoly must have degree n-k, and divide x^n + 1")
        return _cyclic_encode_rows(np.eye(k, dtype=np.int64), n, k, poly)
    raise ValueError("kind must be 'linear', 'hamming' or 'cyclic'")


def _tables_poly(m):
    from .comms_gfcode_m32 import _DEFAULT_PRIM
    return _DEFAULT_PRIM[m]


def encode(msg, n, k, kind="linear", genmat=None):
    """Encode bits with a block code: 'linear' (genmat k-by-n), 'hamming' (primitive-polynomial cyclic form) or 'cyclic' (genmat = generator polynomial).

    Systematic output has the message bits first. msg is a bit vector (multiple of k) or a matrix with k columns.

    Example: encode([1, 0, 1, 1], 7, 4, 'hamming')
    """
    nn, kk = _int_scalar(n, "n", 2), _int_scalar(k, "k", 1)
    if kk >= nn:
        raise ValueError("k must be smaller than n")
    g = _block_code(nn, kk, kind, genmat)
    rows, vec = _blocks(msg, kk, "msg")
    code = (rows @ g) % 2
    return code.reshape(-1) if vec else code


def decode(code, n, k, kind="linear", genmat=None):
    """Syndrome decoding of a block code (same kinds as encode); returns (message, numerr) with -1 for undecodable words.

    The code must have fewer than 2^16 syndromes; the correction is the minimum-weight coset leader.

    Example: decode([1, 0, 1, 1, 0, 1, 0], 7, 4, 'hamming')
    """
    nn, kk = _int_scalar(n, "n", 2), _int_scalar(k, "k", 1)
    if kk >= nn:
        raise ValueError("k must be smaller than n")
    g = _block_code(nn, kk, kind, genmat)
    if nn - kk > 16:
        raise ValueError("n - k is too large for syndrome decoding")
    h = _parity_check_from_generator(g)
    rows, vec = _blocks(code, nn, "code")
    leaders = {}
    weight = 0
    target = 1 << (nn - kk)
    weights = np.array([1 << (nn - kk - 1 - i) for i in range(nn - kk)])
    cols = (h * weights[:, None]).sum(axis=0)
    from itertools import combinations
    leaders[0] = ()
    while len(leaders) < target and weight < nn:
        weight += 1
        for pos in combinations(range(nn), weight):
            s = 0
            for p in pos:
                s ^= int(cols[p])
            leaders.setdefault(s, pos)
    out, errs = [], []
    for r in rows:
        s = 0
        for p in np.nonzero(r)[0]:
            s ^= int(cols[p])
        c = r.copy()
        if s:
            lead = leaders.get(s)
            if lead is None:
                errs.append(-1)
                out.append(_solve_message(g, c))
                continue
            for p in lead:
                c[p] ^= 1
        errs.append(len(leaders[s]) if s else 0)
        out.append(_solve_message(g, c))
    out = np.array(out)
    errs = np.array(errs)
    return (out.reshape(-1) if vec else out), errs


def _solve_message(g, c):
    k, n = g.shape
    aug = np.concatenate((g.T % 2, c.reshape(-1, 1) % 2), axis=1)
    rref, piv = _gf2_rref(aug)
    msg = np.zeros(k, dtype=np.int64)
    for i, p in enumerate(piv):
        if p < k:
            msg[p] = rref[i, k]
    return msg


# ---------------------------------------------------------------- LDPC

def ldpcQuasiCyclicMatrix(blocksize, p):
    """Expand a prototype matrix into a binary parity-check matrix: -1 gives a zero block, s >= 0 a cyclic shift of the identity.

    Row i of a shifted block has its one in column (i + s) mod blocksize.

    Example: ldpcQuasiCyclicMatrix(4, [[0, 1, -1], [-1, 2, 0]])
    """
    z = _int_scalar(blocksize, "blocksize", 1)
    pm = real(p, "p")
    if pm.ndim != 2 or np.any(pm != np.round(pm)) or np.any(pm < -1):
        raise ValueError("p must be an integer matrix with entries of at least -1")
    h = np.zeros((pm.shape[0] * z, pm.shape[1] * z), dtype=np.int64)
    for i in range(pm.shape[0]):
        for j in range(pm.shape[1]):
            s = int(pm[i, j])
            if s >= 0:
                for r in range(z):
                    h[i * z + r, j * z + (r + s) % z] = 1
    return h


def _pcm(h):
    a = _bit_array(h, "ParityCheckMatrix")
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] <= a.shape[0] - 0:
        raise ValueError("The parity-check matrix must be a binary matrix with more columns than rows")
    return a


def ldpcEncoderConfig(h):
    """Encoder description (dict) for a binary parity-check matrix: information/parity positions and the parity map.

    Pivot columns are chosen from the last column backwards, so a matrix with an invertible right-hand block keeps the
    first columns as information bits. Positions are one-based.

    Example: ldpcEncoderConfig([[1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1]])
    """
    a = _pcm(h)
    m, n = a.shape
    order = list(range(n - 1, -1, -1))
    rref, piv = _gf2_rref(a[:, order])
    parity = sorted(order[p] for p in piv)
    info = [c for c in range(n) if c not in set(parity)]
    # recompute map: parity bit at each pivot column as a function of the information bits
    pmat = np.zeros((len(piv), len(info)), dtype=np.int64)
    pivcols = [order[p] for p in piv]
    for row, pc in enumerate(pivcols):
        for ji, c in enumerate(info):
            pmat[row, ji] = rref[row, order.index(c)]
    return {"ParityCheckMatrix": a, "BlockLength": n, "NumInformationBits": len(info),
            "NumParityCheckBits": len(piv), "InformationIndices": np.array(info) + 1,
            "ParityIndices": np.array(pivcols) + 1, "ParityMap": pmat}


def _enc_cfg(cfg):
    if not isinstance(cfg, dict) or "ParityMap" not in cfg:
        raise TypeError("cfg must come from ldpcEncoderConfig")
    return cfg


def ldpcEncode(bits, cfg):
    """LDPC encoding with a configuration from ldpcEncoderConfig; input is K bits (or a K-by-B matrix of columns).

    Returns N code bits per column, with the information bits at their configured positions.

    Example: ldpcEncode([1, 0, 1], ldpcEncoderConfig([[1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1]]))
    """
    c = _enc_cfg(cfg)
    k, n = int(c["NumInformationBits"]), int(c["BlockLength"])
    b = _bit_array(bits, "bits")
    if b.ndim not in (1, 2) or b.shape[0] != k:
        raise ValueError(f"bits must have {k} rows")
    cols = b.reshape(k, -1)
    out = np.zeros((n, cols.shape[1]), dtype=np.int64)
    out[np.asarray(c["InformationIndices"]) - 1] = cols
    out[np.asarray(c["ParityIndices"]) - 1] = (np.asarray(c["ParityMap"]) @ cols) % 2
    return out[:, 0] if b.ndim == 1 else out


def ldpcDecoderConfig(h, algorithm="normminsum", scale=0.75):
    """Decoder description (dict) for a parity-check matrix; algorithm is 'bp', 'minsum' or 'normminsum' (scaled min-sum).

    Example: ldpcDecoderConfig([[1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1]], 'bp')
    """
    a = _pcm(h)
    key = str(algorithm).lower()
    if key not in ("bp", "minsum", "normminsum"):
        raise ValueError("algorithm must be 'bp', 'minsum' or 'normminsum'")
    sc = scalar(positive(scale, "scale"), "scale")
    cfg = ldpcEncoderConfig(a)
    cfg.update({"Algorithm": key, "Scale": sc})
    return cfg


def ldpcDecode(llr, cfg, maxiter=20):
    """Iterative LDPC decoding of log-likelihood ratios (positive means bit 0).

    Returns (information_bits, iterations, parity_checks) where parity_checks holds the final syndrome per check.
    Input is one codeword (vector) or columns of codewords; for several columns iterations and checks are per column.

    Example: ldpcDecode([-4, 4, -4, 4, 4, 4], ldpcDecoderConfig([[1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1]]), 10)
    """
    if not isinstance(cfg, dict) or "Algorithm" not in cfg:
        raise TypeError("cfg must come from ldpcDecoderConfig")
    h = np.asarray(cfg["ParityCheckMatrix"]).astype(bool)
    m, n = h.shape
    x = real(llr, "llr")
    if x.ndim not in (1, 2) or x.shape[0] != n:
        raise ValueError(f"llr must have {n} rows")
    cols = x.reshape(n, -1)
    iters = _int_scalar(maxiter, "maxiter", 1)
    info = np.asarray(cfg["InformationIndices"]) - 1
    res_bits, res_it, res_syn = [], [], []
    for col in cols.T:
        r = np.zeros((m, n))
        hard = (col < 0).astype(np.int64)
        it = 0
        for it in range(1, iters + 1):
            total = col + r.sum(axis=0)
            hard = (total < 0).astype(np.int64)
            if not ((h @ hard) % 2).any():
                it -= 1
                break
            q = np.where(h, total[None, :] - r, 0.0)
            r = _check_update(q, h, cfg["Algorithm"], cfg["Scale"])
            total = col + r.sum(axis=0)
            hard = (total < 0).astype(np.int64)
            if it == iters:
                break
        res_bits.append(hard[info])
        res_it.append(it)
        res_syn.append((h @ hard) % 2)
    bits, its, syn = np.array(res_bits).T, np.array(res_it), np.array(res_syn).T
    if x.ndim == 1:
        return bits[:, 0], int(its[0]), syn[:, 0]
    return bits, its, syn


def _check_update(q, h, algorithm, scale):
    if algorithm == "bp":
        t = np.where(h, np.tanh(np.clip(q, -30, 30) / 2), 1.0)
        t = np.where(np.abs(t) < 1e-12, 1e-12, t)
        prod = np.prod(t, axis=1, keepdims=True)
        ext = np.clip(prod / t, -1 + 1e-12, 1 - 1e-12)
        return np.where(h, 2 * np.arctanh(ext), 0.0)
    mag = np.where(h, np.abs(q), np.inf)
    idx = mag.argmin(axis=1)
    rows = np.arange(h.shape[0])
    min1 = mag[rows, idx]
    mag2 = mag.copy()
    mag2[rows, idx] = np.inf
    min2 = mag2.min(axis=1)
    out_mag = np.where(np.arange(h.shape[1])[None, :] == idx[:, None], min2[:, None], min1[:, None])
    sgn = np.where(h, np.where(q < 0, -1.0, 1.0), 1.0)
    ext_sign = np.prod(sgn, axis=1, keepdims=True) * sgn
    factor = scale if algorithm == "normminsum" else 1.0
    return np.where(h, factor * ext_sign * out_mag, 0.0)


def numeric_fec_m34_groups():
    return {
        "Source and block coding (M34)": (arithenco, arithdeco, bchenc, bchdec, encode, decode),
        "LDPC codes (M34)": (ldpcQuasiCyclicMatrix, ldpcEncoderConfig, ldpcEncode, ldpcDecoderConfig, ldpcDecode),
    }
