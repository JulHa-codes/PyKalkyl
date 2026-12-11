"""M34 physical-layer helpers: rate matching and recovery, equalisation, error vector magnitude, offsets, fading BER."""

import math

import numpy as np

from .comms_util_m28 import number, real, ret, scalar

_LARGE = 1e9
_QM = {"BPSK": 1, "PI/2-BPSK": 1, "QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8, "1024QAM": 10}


def _int(value, label, low=None, high=None):
    v = scalar(value, label)
    if v != round(v) or (low is not None and v < low) or (high is not None and v > high):
        raise ValueError(f"{label} must be an integer" + (f" between {low} and {high}" if high is not None else
                                                          (f" of at least {low}" if low is not None else "")))
    return int(v)


def _qm(modulation):
    if isinstance(modulation, str):
        q = _QM.get(modulation.upper())
        if q is None:
            raise ValueError("modulation must be BPSK, pi/2-BPSK, QPSK, 16QAM, 64QAM, 256QAM or 1024QAM")
        return q
    return _int(modulation, "modulation", 1, 10)


def _select(buffer_map, k0, count):
    """Source indices for count transmitted bits read circularly from k0, skipping entries equal to -1."""
    valid = np.nonzero(buffer_map >= 0)[0]
    if valid.size == 0:
        raise ValueError("The circular buffer is empty")
    ring = np.concatenate((valid[valid >= k0], valid[valid < k0]))
    reps = -(-count // ring.size)
    return buffer_map[np.tile(ring, reps)[:count]]


def _interleave_perm(e, qm):
    if e % qm:
        raise ValueError("The output length must be a multiple of the modulation order")
    return np.arange(e).reshape(qm, e // qm).T.reshape(-1)  # f[i] = e[perm[i]]


# ---------------------------------------------------------------- LDPC rate matching

_RV_FRAC = {1: ((0, 17, 33, 56), 66), 2: ((0, 13, 25, 43), 50)}


def _ldpc_dims(n, bgn, label):
    rows = int(n)
    if bgn is None:
        cands = [g for g, d in ((1, 66), (2, 50)) if rows % d == 0 and rows // d >= 2]
        if len(cands) != 1:
            raise ValueError(f"Specify bgn (1 or 2): {label} length {rows} is ambiguous or invalid")
        bgn = cands[0]
    bgn = _int(bgn, "bgn", 1, 2)
    den = _RV_FRAC[bgn][1]
    if rows % den:
        raise ValueError(f"Rows must be a multiple of {den} for base graph {bgn}")
    return bgn, rows // den


def _ldpc_lengths(g, c, qm, layers):
    nl = min(layers, 4)
    gp = g // (nl * qm)
    gamma = gp % c
    return [nl * qm * (gp // c) if r < c - gamma else nl * qm * (-(-gp // c)) for r in range(c)]


def _ldpc_maps(rows, cols, outlen, rv, qm, layers, bgn, zc):
    lens = _ldpc_lengths(outlen, cols, qm, layers)
    num = _RV_FRAC[bgn][0][rv]
    k0 = (num * rows // (_RV_FRAC[bgn][1] * zc)) * zc
    return lens, k0


def nrRateMatchLDPC(cbs, outlen, rv, modulation, nlayers=1, bgn=None):
    """Rate matching of LDPC code blocks (columns of 66*Zc or 50*Zc rows, filler bits marked -1) to outlen bits.

    Reads each block circularly from the redundancy-version start, skips filler, then interleaves by modulation order.
    bgn (1 or 2) is inferred from the row count when possible. Returns one vector of outlen bits.

    Example: nrRateMatchLDPC(mod(colon(0, 131), 2).ravel(), 100, 0, 'QPSK')
    """
    a = np.asarray(cbs)
    if a.dtype.kind not in "biuf":
        raise ValueError("cbs must be numeric")
    a = a.reshape(-1, 1) if a.ndim == 1 else a
    rows, cols = a.shape
    bg, zc = _ldpc_dims(rows, bgn, "cbs")
    r = _int(rv, "rv", 0, 3)
    qm, nl = _qm(modulation), _int(nlayers, "nlayers", 1, 8)
    total = _int(outlen, "outlen", 1)
    if total % qm:
        raise ValueError("outlen must be a multiple of the modulation order")
    lens, k0 = _ldpc_maps(rows, cols, total, r, qm, nl, bg, zc)
    out = []
    for col, e in zip(a.T, lens):
        if e == 0:
            continue
        sel = _select(np.where(col == -1, -1, np.arange(rows)), k0, e)
        bits = col[sel]
        out.append(bits[_interleave_perm(e, qm)])
    return np.concatenate(out).astype(a.dtype)


def nrRateRecoverLDPC(softbits, rows, numcb, rv, modulation, nlayers=1, bgn=None, k=None, numfiller=0):
    """Inverse of nrRateMatchLDPC for soft values: undo the interleaving and place values back into rows-by-numcb buffers.

    Repeated positions are summed. Positions never sent stay 0; filler positions (the last numfiller bits of the
    systematic part of length k, default 22*Zc or 10*Zc, minus the 2*Zc punctured bits) get a large value of 1e9.

    Example: nrRateRecoverLDPC(ones(100), 132, 1, 0, 'QPSK')
    """
    x = real(softbits, "softbits").reshape(-1)
    n, cb = _int(rows, "rows", 2), _int(numcb, "numcb", 1)
    bg, zc = _ldpc_dims(n, bgn, "rows")
    r = _int(rv, "rv", 0, 3)
    qm, nl = _qm(modulation), _int(nlayers, "nlayers", 1, 8)
    lens, k0 = _ldpc_maps(n, cb, x.size, r, qm, nl, bg, zc)
    nf = _int(numfiller, "numfiller", 0)
    buf_map = np.arange(n)
    if nf:
        kk = _int(k, "k", 1) if k is not None else (22 if bg == 1 else 10) * zc
        lo, hi = kk - nf - 2 * zc, kk - 2 * zc
        if lo < 0:
            raise ValueError("numfiller is too large for k")
        buf_map[lo:hi] = -1
    out = np.zeros((n, cb))
    pos = 0
    for c, e in enumerate(lens):
        seg = x[pos:pos + e]
        pos += e
        if e == 0:
            continue
        sel = _select(buf_map, k0, e)
        raw = np.empty(e)
        raw[_interleave_perm(e, qm)] = seg
        np.add.at(out[:, c], sel, raw)
        if nf:
            out[lo:hi, c] = _LARGE
    return out


# ---------------------------------------------------------------- polar rate matching

_POLAR_P = [0, 1, 2, 4, 3, 5, 6, 7, 8, 16, 9, 17, 10, 18, 11, 19, 12, 20, 13, 21, 14, 22, 15, 23, 24, 25, 26, 28, 27, 29,
            30, 31]


def _polar_maps(n, k, e, ibil):
    if n < 32 or n & (n - 1):
        raise ValueError("The polar block length must be a power of two of at least 32")
    nn = np.arange(n)
    jmap = np.array(_POLAR_P)[(32 * nn) // n] * (n // 32) + nn % (n // 32)  # y_n = d[jmap[n]]
    kk = np.arange(e)
    if e >= n:
        mode, sel = "repeat", jmap[kk % n]
    elif k / e <= 7 / 16:
        mode, sel = "puncture", jmap[kk + n - e]
    else:
        mode, sel = "shorten", jmap[kk]
    if ibil:
        t = 1
        while t * (t + 1) // 2 < e:
            t += 1
        cells = [(i, j) for i in range(t) for j in range(t - i)]
        idx = {cell: m for m, cell in enumerate(cells[:e])}
        perm = np.array([idx[(i, j)] for j in range(t) for i in range(t - j) if (i, j) in idx])
    else:
        perm = np.arange(e)
    return mode, sel, perm


def nrRateMatchPolar(cw, k, e, ibil=False):
    """Rate matching of a polar codeword (length N, a power of two): sub-block interleaving, then repetition, puncturing or shortening to e bits.

    Repetition if e >= N; puncturing (keep the last e) if k/e <= 7/16; shortening (keep the first e) otherwise.
    ibil=True adds the triangular channel interleaver used on the uplink.

    Example: nrRateMatchPolar(mod(colon(0, 63), 2).ravel(), 20, 48)
    """
    d = np.asarray(cw)
    if d.dtype.kind not in "biuf":
        raise ValueError("cw must be numeric")
    d = d.reshape(-1)
    ee, kk = _int(e, "e", 1), _int(k, "k", 1)
    _, sel, perm = _polar_maps(d.size, kk, ee, bool(ibil))
    return d[sel][perm]


def nrRateRecoverPolar(softbits, k, n, ibil=False):
    """Inverse of nrRateMatchPolar for soft values: returns n values (repeats summed, punctured 0, shortened large).

    Example: nrRateRecoverPolar(ones(48), 20, 64)
    """
    x = real(softbits, "softbits").reshape(-1)
    nn, kk = _int(n, "n", 32), _int(k, "k", 1)
    mode, sel, perm = _polar_maps(nn, kk, x.size, bool(ibil))
    raw = np.empty(x.size)
    raw[perm] = x
    out = np.zeros(nn)
    np.add.at(out, sel, raw)
    if mode == "shorten":
        covered = np.zeros(nn, dtype=bool)
        covered[sel] = True
        out[~covered] = _LARGE
    return out


# ---------------------------------------------------------------- LTE convolutional rate matching

_SUBBLOCK = [0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27,
             7, 23, 15, 31]


def _conv_map(d):
    r = -(-d // 32)
    nd = 32 * r - d
    streams = []
    for s in range(3):
        order = np.array([row * 32 + _SUBBLOCK[col] for col in range(32) for row in range(r)])
        src = order - nd
        streams.append(np.where(src >= 0, src + s * d, -1))
    return np.concatenate(streams)


def lteRateMatchConvolutional(coded, outlen):
    """LTE rate matching of the three tail-biting convolutional code streams (concatenated, 3D values) to outlen bits.

    Each stream is sub-block interleaved (32 columns, dummy bits in front) and the streams are read circularly from the start.

    Example: lteRateMatchConvolutional(lteConvolutionalEncode([1, 0, 1, 1, 0, 0, 1, 0, 1, 1]), 50)
    """
    a = np.asarray(coded)
    if a.dtype.kind not in "biuf" or a.ndim != 1 and a.size != a.shape[0]:
        raise ValueError("coded must be a numeric vector")
    a = a.reshape(-1)
    if a.size % 3 or a.size < 3:
        raise ValueError("coded must hold three equally long streams")
    sel = _select(_conv_map(a.size // 3), 0, _int(outlen, "outlen", 1))
    return a[sel]


def lteRateRecoverConvolutional(softbits, outlen):
    """Inverse of lteRateMatchConvolutional for soft values: outlen is the total length 3D of the three streams.

    Repeated bits are summed and bits that were not sent stay 0.

    Example: lteRateRecoverConvolutional(ones(50), 30)
    """
    x = real(softbits, "softbits").reshape(-1)
    n = _int(outlen, "outlen", 3)
    if n % 3:
        raise ValueError("outlen must be a multiple of 3")
    out = np.zeros(n)
    np.add.at(out, _select(_conv_map(n // 3), 0, x.size), x)
    return out


def _turbo_map(d):
    r = -(-d // 32)
    kpi = 32 * r
    nd = kpi - d
    base = np.array([row * 32 + _SUBBLOCK[col] for col in range(32) for row in range(r)])
    v0 = base - nd
    v1 = base - nd
    v2 = np.array([(_SUBBLOCK[k // r] + 32 * (k % r) + 1) % kpi for k in range(kpi)]) - nd
    w = np.empty(3 * kpi, dtype=np.int64)
    w[:kpi] = np.where(v0 >= 0, v0, -1)
    w[kpi::2] = np.where(v1 >= 0, v1 + d, -1)
    w[kpi + 1::2] = np.where(v2 >= 0, v2 + 2 * d, -1)
    return w, r


def lteRateMatchTurbo(coded, outlen, rv=0):
    """LTE rate matching of the three turbo code streams (concatenated, systematic and two parity streams of D values).

    The first stream is read directly, the parity streams alternately; reading starts at the redundancy-version offset.

    Example: lteRateMatchTurbo(mod(colon(0, 50), 2).ravel(), 90, 1)
    """
    a = np.asarray(coded)
    if a.dtype.kind not in "biuf":
        raise ValueError("coded must be numeric")
    a = a.reshape(-1)
    if a.size % 3 or a.size < 3:
        raise ValueError("coded must hold three equally long streams")
    w, r = _turbo_map(a.size // 3)
    v = _int(rv, "rv", 0, 3)
    k0 = r * (2 * (-(-w.size // (8 * r))) * v + 2)
    return a[_select(w, k0 % w.size, _int(outlen, "outlen", 1))]


def lteRateRecoverTurbo(softbits, outlen, rv=0):
    """Inverse of lteRateMatchTurbo for soft values; outlen is the total length 3D of the three code streams.

    Example: lteRateRecoverTurbo(ones(90), 51, 1)
    """
    x = real(softbits, "softbits").reshape(-1)
    n = _int(outlen, "outlen", 3)
    if n % 3:
        raise ValueError("outlen must be a multiple of 3")
    w, r = _turbo_map(n // 3)
    v = _int(rv, "rv", 0, 3)
    k0 = r * (2 * (-(-w.size // (8 * r))) * v + 2)
    out = np.zeros(n)
    np.add.at(out, _select(w, k0 % w.size, x.size), x)
    return out


# ---------------------------------------------------------------- error vector magnitude, equalisation, offsets

def _evm(ref, rx):
    a, b = number(ref, "ref").reshape(-1), number(rx, "rx").reshape(-1)
    if a.size != b.size or a.size == 0:
        raise ValueError("ref and rx must be nonempty and equally long")
    p = np.mean(np.abs(a) ** 2)
    if p == 0:
        raise ValueError("ref must have nonzero power")
    err = np.abs(b - a)
    return 100 * math.sqrt(np.mean(err ** 2) / p), 100 * float(err.max()) / math.sqrt(p)


def nrEVM(ref, rx):
    """Error vector magnitude of received symbols against reference symbols; returns (rms, peak) in percent.

    Both are normalised by the root mean square magnitude of the reference.

    Example: nrEVM([1, -1, 1j, -1j], [1.1, -0.9, 1j, -1.05j])
    """
    return _evm(ref, rx)


def _eq(rx, h, noisevar, mmse):
    y, hh = number(rx, "rx"), number(h, "h")
    if y.shape == hh.shape:  # single antenna on both sides
        y, hh = y[..., None], hh[..., None, None]
    elif hh.ndim != y.ndim + 1 or hh.shape[:-1] != y.shape:
        raise ValueError("h must have shape rx.shape + (transmit antennas,), or equal rx.shape for one antenna")
    nv = scalar(noisevar, "noisevar") if mmse else 0.0
    if nv < 0:
        raise ValueError("noisevar must be nonnegative")
    gram = np.conj(np.swapaxes(hh, -1, -2)) @ hh
    nt = hh.shape[-1]
    reg = gram + nv * np.eye(nt)
    rhs = np.conj(np.swapaxes(hh, -1, -2)) @ y[..., None]
    try:
        eq = np.linalg.solve(reg, rhs)[..., 0]
    except np.linalg.LinAlgError as error:
        raise ValueError("The channel is singular at some resource element") from error
    csi = np.real(np.einsum("...ij,...ij->...j", np.conj(hh), hh))
    return (eq[..., 0], csi[..., 0]) if nt == 1 else (eq, csi)


def nrEqualizeMMSE(rx, h, noisevar):
    """Linear MMSE equalisation per resource element: (H'H + noisevar*I)^-1 H' y; returns (equalised symbols, csi).

    rx has shape rx.shape = (..., receive antennas) and h adds a final transmit-antenna axis (for one antenna both may
    have the same shape). csi is the sum of |h|^2 over receive antennas for each transmit stream.

    Example: nrEqualizeMMSE([1 + 1j, 2], [0.5 + 0.5j, 1], 0.01)
    """
    return _eq(rx, h, noisevar, True)


def lteEqualizeZF(rx, h):
    """Zero-forcing equalisation per resource element, (H'H)^-1 H' y, returning (equalised symbols, csi).

    Example: lteEqualizeZF([1 + 1j, 2], [0.5 + 0.5j, 1])
    """
    return _eq(rx, h, 0.0, False)


def ofdmCFOEstimate(waveform, nfft, cplen):
    """Fractional carrier frequency offset, in subcarrier spacings, from the cyclic prefix correlation of OFDM symbols.

    waveform is a vector of whole symbols of cplen + nfft samples. The estimate is angle(sum conj(x[n]) x[n+nfft])/(2 pi)
    over the prefix samples and lies between -0.5 and 0.5.

    Example: ofdmCFOEstimate(exp(2j * pi() * 0.1 * colon(0, 547) / 128), 128, 9)
    """
    x = number(waveform, "waveform").reshape(-1)
    n, c = _int(nfft, "nfft", 2), _int(cplen, "cplen", 1)
    s = n + c
    if x.size < s or x.size % s:
        raise ValueError("waveform must hold a whole number of symbols of nfft + cplen samples")
    sym = x.reshape(-1, s)
    corr = np.sum(np.conj(sym[:, :c]) * sym[:, n:n + c])
    return float(np.angle(corr) / (2 * np.pi))


# ---------------------------------------------------------------- BER in fading

_GL_X, _GL_W = np.polynomial.legendre.leggauss(200)


def _integral(f, a, b):
    t = 0.5 * (b - a) * _GL_X + 0.5 * (b + a)
    return 0.5 * (b - a) * np.sum(_GL_W * f(t))


def berfading(ebno_db, modulation, m, divorder=1, kind="coherent"):
    """Bit error rate over flat Rayleigh fading with maximal-ratio combining of divorder branches (Eb/N0 in dB).

    modulation is 'psk' or 'qam' (M >= 2 for psk, square M >= 4 for qam; M <= 4 is exact with Gray mapping, larger M uses
    symbol error rate / log2(M), an approximation), 'dpsk' (M = 2) or 'fsk' (M = 2, kind 'coherent' or 'noncoherent'); the last two need divorder 1.

    Example: berfading([0, 10, 20], 'psk', 2, 1)
    """
    eb = 10 ** (real(ebno_db, "ebno") / 10)
    mm = _int(m, "m", 2)
    ell = _int(divorder, "divorder", 1)
    key = str(modulation).lower()
    k = math.log2(mm)
    if key in ("dpsk", "fsk") and (mm != 2 or ell != 1):
        raise ValueError(f"{key} is supported for M = 2 and divorder = 1 only")
    if key in ("psk", "qam") and mm & (mm - 1):
        raise ValueError("m must be a power of two")
    out = np.empty(eb.shape)
    for idx in np.ndindex(eb.shape):
        g = float(eb[idx])
        if key == "dpsk":
            out[idx] = 1 / (2 * (1 + g))
        elif key == "fsk":
            kind_key = str(kind).lower()
            if kind_key not in ("coherent", "noncoherent"):
                raise ValueError("kind must be 'coherent' or 'noncoherent'")
            out[idx] = 0.5 * (1 - math.sqrt(g / (2 + g))) if kind_key == "coherent" else 1 / (2 + g)
        elif (key == "psk" and mm <= 4) or (key == "qam" and mm == 4):
            mu = math.sqrt((g / ell) / (1 + g / ell))
            out[idx] = ((1 - mu) / 2) ** ell * sum(math.comb(ell - 1 + j, j) * ((1 + mu) / 2) ** j for j in range(ell))
        elif key == "psk":
            gs, coef = g * k / ell, math.sin(math.pi / mm) ** 2
            ser = _integral(lambda t: (1 + coef * gs / np.sin(t) ** 2) ** (-ell), 0, (mm - 1) * math.pi / mm) / math.pi
            out[idx] = ser / k
        elif key == "qam":
            if mm < 4 or int(round(math.sqrt(mm))) ** 2 != mm:
                raise ValueError("qam needs a square m of at least 4")
            gs, coef, q = g * k / ell, 1.5 / (mm - 1), 1 - 1 / math.sqrt(mm)
            mgf = lambda t: (1 + coef * gs / np.sin(t) ** 2) ** (-ell)
            ser = 4 * q / math.pi * _integral(mgf, 0, math.pi / 2) - 4 * q * q / math.pi * _integral(mgf, 0, math.pi / 4)
            out[idx] = ser / k
        else:
            raise ValueError("modulation must be 'psk', 'qam', 'dpsk' or 'fsk'")
    return ret(out)


def numeric_phy_m34_groups():
    return {
        "Rate matching (M34)": (nrRateMatchLDPC, nrRateRecoverLDPC, nrRateMatchPolar, nrRateRecoverPolar,
                                lteRateMatchConvolutional, lteRateRecoverConvolutional, lteRateMatchTurbo,
                                lteRateRecoverTurbo),
        "Equalisation and EVM (M34)": (nrEVM, nrEqualizeMMSE, lteEqualizeZF, ofdmCFOEstimate),
        "Fading performance (M34)": (berfading,),
    }
