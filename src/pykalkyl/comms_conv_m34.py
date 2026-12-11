"""M34 Reed-Solomon, navigation codes, Viterbi based decoders and sequence detection."""

import numpy as np

from .comms_fec_m34 import _bit_array, _bm, _gf_poly_eval, _int_scalar
from .comms_util_m28 import number, real

# ---------------------------------------------------------------- Reed-Solomon (CCSDS) and GNSS codes

_RS_POLY = 0x187
_RS_STEP = 11


def _rs_field():
    exp = np.zeros(512, dtype=np.int64)
    log = np.zeros(256, dtype=np.int64)
    x = 1
    for i in range(255):
        exp[i], log[x] = x, i
        x <<= 1
        if x & 256:
            x ^= _RS_POLY
    exp[255:510] = exp[:255]
    return exp, log


def _rs_gen(e):
    exp, log = _rs_field()
    g = [1]
    for j in range(128 - e, 128 + e):
        root = int(exp[(_RS_STEP * j) % 255])
        new = [0] * (len(g) + 1)
        for i, c in enumerate(g):
            new[i] ^= int(exp[log[c] + log[root]]) if c else 0
            new[i + 1] ^= c
        g = new
    return g  # ascending degree


def _rs_dims(numerrors, interleaving, length, label):
    e = _int_scalar(numerrors, "numerrors", 1)
    if e not in (8, 16):
        raise ValueError("numerrors must be 8 or 16")
    depth = _int_scalar(interleaving, "interleaving", 1, 8)
    k = 255 - 2 * e
    return e, depth, k


def ccsdsRSEncode(msg, numerrors=16, interleaving=1):
    """CCSDS Reed-Solomon encoding over GF(256) (polynomial 0x187, roots (alpha^11)^j for j = 128-E .. 127+E).

    msg holds byte values (0..255) in conventional representation, K'*interleaving symbols with K' at most 255-2E
    (shorter blocks are zero-padded in front, as for a shortened code). Blocks are symbol-interleaved. Returns the
    interleaved code symbols; parity follows each block's message.

    Example: ccsdsRSEncode([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 8, 2)
    """
    e, depth, k = _rs_dims(numerrors, interleaving, 0, "msg")
    a = real(msg, "msg").reshape(-1)
    if a.size == 0 or np.any(a != np.round(a)) or np.any(a < 0) or np.any(a > 255) or a.size % depth:
        raise ValueError("msg must hold byte values with a length divisible by the interleaving depth")
    kk = a.size // depth
    if kk > k:
        raise ValueError(f"Each block may hold at most {k} symbols")
    exp, log = _rs_field()
    g = _rs_gen(e)
    blocks = a.astype(np.int64).reshape(kk, depth).T
    out = []
    for b in blocks:
        reg = [0] * (2 * e)
        for sym in b:
            fb = int(sym) ^ reg[-1]
            reg = [0] + reg[:-1]
            if fb:
                for i in range(2 * e):
                    if g[i]:
                        reg[i] ^= int(exp[log[fb] + log[g[i]]])
        out.append(list(b) + reg[::-1])
    return np.array(out, dtype=np.int64).T.reshape(-1)


def ccsdsRSDecode(code, numerrors=16, interleaving=1):
    """Decode CCSDS Reed-Solomon blocks produced by ccsdsRSEncode; returns (message, numerr per block).

    numerr is -1 for a block with more errors than the code can correct (that block's message is returned unchanged).

    Example: ccsdsRSDecode(ccsdsRSEncode([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 8, 2), 8, 2)
    """
    e, depth, k = _rs_dims(numerrors, interleaving, 0, "code")
    a = real(code, "code").reshape(-1)
    if a.size == 0 or np.any(a != np.round(a)) or np.any(a < 0) or np.any(a > 255) or a.size % depth:
        raise ValueError("code must hold byte values with a length divisible by the interleaving depth")
    n = a.size // depth
    if n <= 2 * e or n > 255:
        raise ValueError("Block length must lie between 2E+1 and 255")
    exp, log = _rs_field()

    def mul(x, y):
        return int(exp[log[x] + log[y]]) if x and y else 0

    msgs, errs = [], []
    for blk in a.astype(np.int64).reshape(n, depth).T:
        r = blk.copy()
        syn = []
        for j in range(2 * e):
            root_exp = _RS_STEP * (128 - e + j)
            s = 0
            for pos, v in enumerate(r):
                if v:
                    s ^= int(exp[(log[v] + root_exp * (n - 1 - pos)) % 255])
            syn.append(s)
        if not any(syn):
            errs.append(0)
            msgs.append(r[: n - 2 * e])
            continue
        lam, ell = _bm(syn, exp, log, 256)
        found = []
        for d in range(n):
            x_inv = int(exp[(-_RS_STEP * d) % 255])
            if _gf_poly_eval(lam, x_inv, exp, log) == 0:
                found.append(d)
        if ell > e or len(found) != ell:
            errs.append(-1)
            msgs.append(r[: n - 2 * e])
            continue
        omega = [0] * (2 * e)
        for i in range(2 * e):
            for j in range(min(i, len(lam) - 1) + 1):
                omega[i] ^= mul(lam[j], syn[i - j])
        fcr = 128 - e
        for d in found:
            x = int(exp[(_RS_STEP * d) % 255])
            x_inv = int(exp[(-_RS_STEP * d) % 255])
            num = _gf_poly_eval(omega, x_inv, exp, log)
            dl = 0  # formal derivative of lam at x_inv (odd terms only)
            for i in range(1, len(lam), 2):
                dl ^= mul(lam[i], int(exp[(log[x_inv] * (i - 1)) % 255]) if x_inv else 0)
            if dl == 0:
                break
            mag = mul(mul(num, int(exp[(255 - log[dl]) % 255])), int(exp[(log[x] * (1 - fcr)) % 255]))
            r[n - 1 - d] ^= mag
        else:
            errs.append(ell)
            msgs.append(r[: n - 2 * e])
            continue
        errs.append(-1)
        msgs.append(blk[: n - 2 * e])
    return np.array(msgs, dtype=np.int64).T.reshape(-1), np.array(errs)


_CA_TAPS = [(2, 6), (3, 7), (4, 8), (5, 9), (1, 9), (2, 10), (1, 8), (2, 9), (3, 10), (2, 3), (3, 4), (5, 6), (6, 7),
            (7, 8), (8, 9), (9, 10), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (1, 3), (4, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 6), (2, 7), (3, 8), (4, 9)]


def gnssCACode(prn, bipolar=False):
    """1023-chip coarse/acquisition Gold code of GPS satellite prn (1..32); bits 0/1, or +1/-1 with bipolar=True.

    Built from two 10-stage registers (1 + x^3 + x^10 and 1 + x^2 + x^3 + x^6 + x^8 + x^9 + x^10) with the
    satellite specific pair of output taps on the second register.

    Example: gnssCACode(1)
    """
    p = _int_scalar(prn, "prn", 1, 32)
    t1, t2 = _CA_TAPS[p - 1]
    g1, g2 = [1] * 10, [1] * 10
    out = np.zeros(1023, dtype=np.int64)
    for i in range(1023):
        out[i] = g1[9] ^ g2[t1 - 1] ^ g2[t2 - 1]
        f1 = g1[2] ^ g1[9]
        f2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
        g1 = [f1] + g1[:-1]
        g2 = [f2] + g2[:-1]
    return 1 - 2 * out if bipolar else out


# ---------------------------------------------------------------- Viterbi decoders

_PUNCT = {"1/2": [1, 1], "2/3": [1, 1, 1, 0], "3/4": [1, 1, 1, 0, 0, 1], "5/6": [1, 1, 1, 0, 0, 1, 1, 0, 0, 1]}


def _trellis(polys, k=7):
    masks = []
    for p in polys:
        bits = format(int(str(p), 8), "b").zfill(k)
        masks.append(sum(1 << d for d in range(k) if bits[d] == "1"))
    ns = 1 << (k - 1)
    out = np.zeros((ns, 2, len(polys)), dtype=np.int64)
    for s in range(ns):
        for b in (0, 1):
            reg = (s << 1) | b
            for i, mk in enumerate(masks):
                out[s, b, i] = bin(reg & mk).count("1") & 1
    return out, ns


def _viterbi(llr, polys, start=0, end=0, k=7):
    """llr has shape (steps, len(polys)); start/end are forced states (None = free end). Returns bits and path cost."""
    out, ns = _trellis(polys, k)
    steps = llr.shape[0]
    states = np.arange(ns)
    p0 = states >> 1
    p1 = p0 | (ns >> 1)
    bnew = states & 1
    pm = np.full(ns, np.inf)
    pm[start] = 0.0
    dec = np.zeros((steps, ns), dtype=bool)
    for t in range(steps):
        cost = (out * llr[t][None, None, :]).sum(axis=2)  # cost[prev, b]
        c0 = pm[p0] + cost[p0, bnew]
        c1 = pm[p1] + cost[p1, bnew]
        dec[t] = c1 < c0
        pm = np.where(dec[t], c1, c0)
    final = int(pm.argmin()) if end is None else end
    cost_total = pm[final]
    bits = np.zeros(steps, dtype=np.int64)
    s = final
    for t in range(steps - 1, -1, -1):
        bits[t] = s & 1
        s = (s >> 1) | ((ns >> 1) if dec[t, s] else 0)
    return bits, cost_total


def wlanBCCDecode(softbits, rate="1/2", terminated=True):
    """Viterbi decoding of the 802.11 convolutional code (133, 171 octal) after depuncturing to the given rate.

    softbits are log-likelihood ratios (positive means bit 0). With terminated=True the path starts and ends in the
    zero state (six trailing zero bits). Returns all decoded bits including the tail.

    Example: wlanBCCDecode(1 - 2 * wlanBCCEncode([1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0], '3/4'), '3/4')
    """
    key = str(rate)
    if key not in _PUNCT:
        raise ValueError("rate must be '1/2', '2/3', '3/4' or '5/6'")
    x = real(softbits, "softbits").reshape(-1)
    pat = np.array(_PUNCT[key], dtype=bool)
    per = int(pat.sum())
    if x.size % per:
        raise ValueError("softbits length does not match the puncturing period of the rate")
    full = np.zeros(x.size // per * pat.size)
    full[np.resize(pat, full.size)] = x
    bits, _ = _viterbi(full.reshape(-1, 2), (133, 171), 0, 0 if terminated else None)
    return bits


_LTE_POLYS = (133, 171, 165)


def lteConvolutionalEncode(bits):
    """LTE tail-biting rate-1/3 convolutional code (133, 171, 165 octal); output is the three streams one after another.

    Example: lteConvolutionalEncode([1, 0, 1, 1, 0, 0, 1, 0])
    """
    b = _bit_array(bits, "bits").reshape(-1)
    k = b.size
    if k < 6:
        raise ValueError("bits must contain at least six values")
    out, _ = _trellis(_LTE_POLYS)
    state = int("".join(str(int(v)) for v in b[-6:]), 2)
    streams = np.zeros((3, k), dtype=np.int64)
    for i, v in enumerate(b):
        streams[:, i] = out[state, v]
        state = ((state << 1) | int(v)) & 63
    return streams.reshape(-1)


def lteConvolutionalDecode(llr):
    """Maximum-likelihood decoding of the LTE tail-biting code from 3K log-likelihood ratios (positive means bit 0).

    Every starting state is tried and the cheapest path that returns to its starting state wins.

    Example: lteConvolutionalDecode(1 - 2 * lteConvolutionalEncode([1, 0, 1, 1, 0, 0, 1, 0]))
    """
    x = real(llr, "llr").reshape(-1)
    if x.size % 3 or x.size < 18:
        raise ValueError("llr must have 3K entries with K of at least six")
    soft = x.reshape(3, -1).T
    best, best_cost = None, np.inf
    for s in range(64):
        bits, cost = _viterbi(soft, _LTE_POLYS, s, s)
        if cost < best_cost:
            best, best_cost = bits, cost
    return best


# ---------------------------------------------------------------- sequence detection

def mlseeq(x, chcoeffs, const):
    """Maximum-likelihood sequence detection over a known FIR channel (full Viterbi search, zero history before the start).

    x are received samples, chcoeffs the channel taps and const the allowed symbol values. Returns the detected symbols.

    Example: mlseeq(conv([1, -1, -1, 1, 1], [1, 0.5]), [1, 0.5], [-1, 1])
    """
    y = number(x, "x").reshape(-1)
    h = number(chcoeffs, "chcoeffs").reshape(-1)
    c = number(const, "const").reshape(-1)
    if h.size < 1 or c.size < 2:
        raise ValueError("chcoeffs needs a tap and const at least two symbols")
    m, mem = c.size, h.size - 1
    if m ** mem > 65536:
        raise ValueError("The channel memory is too long for the constellation size")
    ext = np.concatenate((c, [0]))  # index m stands for the absent symbol before the start
    nst = (m + 1) ** mem
    digits = np.array([[(s // (m + 1) ** j) % (m + 1) for j in range(mem)] for s in range(nst)]).reshape(nst, mem)
    base = np.zeros(nst, dtype=complex)
    for j in range(mem):
        base += h[j + 1] * ext[digits[:, j]]
    pm = np.full(nst, np.inf)
    pm[nst - 1] = 0.0  # all digits equal to m: no history
    back = []
    nxt = np.zeros((nst, m), dtype=np.int64)
    for s in range(nst):
        for sym in range(m):
            nxt[s, sym] = (sym + (m + 1) * (s % (m + 1) ** (mem - 1))) if mem else 0
    for t in range(y.size):
        new = np.full(nst, np.inf)
        arg = np.zeros((nst, 2), dtype=np.int64)
        for sym in range(m):
            metric = pm + np.abs(y[t] - (h[0] * c[sym] + base)) ** 2
            for s in np.nonzero(np.isfinite(metric))[0]:
                ns = nxt[s, sym]
                if metric[s] < new[ns]:
                    new[ns] = metric[s]
                    arg[ns] = (s, sym)
        back.append(arg)
        pm = new
    s = int(pm.argmin())
    out = np.zeros(y.size, dtype=np.int64)
    for t in range(y.size - 1, -1, -1):
        prev, sym = back[t][s]
        out[t] = sym
        s = int(prev)
    res = c[out]
    return res.real if np.all(res.imag == 0) else res


def numeric_conv_m34_groups():
    return {
        "Satellite and navigation codes (M34)": (ccsdsRSEncode, ccsdsRSDecode, gnssCACode),
        "Convolutional codes and detection (M34)": (wlanBCCDecode, lteConvolutionalEncode, lteConvolutionalDecode,
                                                    mlseeq),
    }
