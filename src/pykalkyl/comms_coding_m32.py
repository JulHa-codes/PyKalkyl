"""M32 cellular and WLAN bit-level helpers: scrambling sequences, CRC, segmentation, mapping and codes."""

import math

import numpy as np

from .comms_util_m28 import number, positive, real, ret, scalar
from .statistical_learning import _outputs

# ---------------------------------------------------------------- helpers

_NR_CRC = {"6": (6, 0x21), "11": (11, 0x621), "16": (16, 0x1021), "24A": (24, 0x864CFB),
           "24B": (24, 0x800063), "24C": (24, 0xB2B117)}
_LTE_CRC = {"8": (8, 0x9B), "16": (16, 0x1021), "24A": (24, 0x864CFB), "24B": (24, 0x800063)}


def _bits(value, label="Input"):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isin(a, (0, 1))):
        raise ValueError(f"{label} must contain only 0 and 1")
    return a.astype(np.int64)


def _columns(a):
    """Return (2-D array with one block per column, restore function)."""
    if a.ndim == 1:
        return a.reshape(-1, 1), lambda m: m[:, 0]
    if a.ndim == 2:
        return a, lambda m: m
    raise ValueError("Input must be a vector or a matrix of column blocks")


def _crc_register(col, width, poly):
    reg = 0
    top = 1 << (width - 1)
    mask = (1 << width) - 1
    for b in col:
        feedback = ((reg & top) != 0) ^ bool(b)
        reg = (reg << 1) & mask
        if feedback:
            reg ^= poly
    return reg


def _to_bits(value, width):
    return np.array([(value >> (width - 1 - i)) & 1 for i in range(width)], dtype=np.int64)


def _crc_spec(table, poly, label):
    key = str(poly).upper()
    if key not in table:
        raise ValueError(f"{label} polynomial must be one of {', '.join(table)}")
    return table[key]


def _mask_value(mask, width):
    m = int(scalar(mask, "mask"))
    if m < 0 or m >= (1 << width):
        raise ValueError(f"mask must fit in {width} bits")
    return m


def _crc_encode(blk, spec, mask):
    width, poly = spec
    cols, restore = _columns(_bits(blk, "blk"))
    mk = _mask_value(mask, width)
    out = np.vstack([cols, np.array([_to_bits(_crc_register(c, width, poly) ^ mk, width) for c in cols.T]).T])
    return restore(out)


def _crc_decode(blkcrc, spec, mask):
    width, poly = spec
    raw = _bits(blkcrc, "blkcrc")
    cols, restore = _columns(raw)
    if cols.shape[0] < width:
        raise ValueError("Input is shorter than the CRC")
    mk = _mask_value(mask, width)
    rem = np.array([_crc_register(c[:-width], width, poly) ^ int("".join(map(str, c[-width:])), 2) ^ mk
                    for c in cols.T], dtype=np.int64)
    return restore(cols[:-width]), (int(rem[0]) if raw.ndim == 1 else rem)


# ---------------------------------------------------------------- pseudo-random sequences

def _gold(cinit, start, n):
    cinit = int(scalar(cinit, "cinit"))
    if not 0 <= cinit < 2 ** 31:
        raise ValueError("cinit must be an integer in [0, 2^31)")
    total = 1600 + start + n
    x1 = np.zeros(total + 31, dtype=np.uint8)
    x2 = np.zeros(total + 31, dtype=np.uint8)
    x1[0] = 1
    for i in range(31):
        x2[i] = (cinit >> i) & 1
    for i in range(total):
        x1[i + 31] = x1[i + 3] ^ x1[i]
        x2[i + 31] = x2[i + 3] ^ x2[i + 2] ^ x2[i + 1] ^ x2[i]
    return (x1[1600 + start:total] ^ x2[1600 + start:total]).astype(np.int64)


def _prbs(cinit, n, signed):
    v = real(n, "n").reshape(-1)
    if v.size == 1:
        start, count = 0, int(v[0])
    elif v.size == 2:
        start, count = int(v[0]), int(v[1])
    else:
        raise ValueError("n must be a length or a [start length] pair")
    if start < 0 or count < 0:
        raise ValueError("n must be nonnegative")
    c = _gold(cinit, start, count)
    return 1 - 2 * c if signed else c


def nrPRBS(cinit, n, outtype=None):
    """Length-31 Gold sequence (after the 1600-bit offset) for seed cinit; n is a length or [start length].

    Pass 'signed' as the third argument for +1/-1 values.

    Example: nrPRBS(1234, 16)
    """
    return _prbs(cinit, n, outtype is not None and str(outtype).lower() == "signed")


def ltePRBS(cinit, n, outtype=None):
    """LTE pseudo-random sequence, identical Gold construction to nrPRBS; 'signed' gives +1/-1.

    Example: ltePRBS(10, [4, 8])
    """
    return _prbs(cinit, n, outtype is not None and str(outtype).lower() == "signed")


def _msequence(taps, init, length=127):
    x = list(init) + [0] * (length - len(init))
    for i in range(length - len(init)):
        x[i + len(init)] = sum(x[i + t] for t in taps) % 2
    return np.array(x)


def nrPSS(nid2):
    """Primary synchronisation sequence (127 values of +1/-1) for sector identity nid2 in 0..2.

    Example: nrPSS(1)
    """
    v = scalar(nid2, "NID2")
    if v not in (0, 1, 2):
        raise ValueError("NID2 must be 0, 1 or 2")
    x = _msequence((4, 0), [0, 1, 1, 0, 1, 1, 1])
    return 1 - 2 * x[(np.arange(127) + 43 * int(v)) % 127]


def nrSSS(ncellid):
    """Secondary synchronisation sequence (127 values of +1/-1) for physical cell identity 0..1007.

    Example: nrSSS(100)
    """
    v = scalar(ncellid, "NCellID")
    if v != int(v) or not 0 <= v < 1008:
        raise ValueError("NCellID must be an integer in 0..1007")
    n1, n2 = divmod(int(v), 3)
    x0 = _msequence((4, 0), [1, 0, 0, 0, 0, 0, 0])
    x1 = _msequence((1, 0), [1, 0, 0, 0, 0, 0, 0])
    m0, m1 = 15 * (n1 // 112) + 5 * n2, n1 % 112
    n = np.arange(127)
    return (1 - 2 * x0[(n + m0) % 127]) * (1 - 2 * x1[(n + m1) % 127])


# ---------------------------------------------------------------- CRC

def nrCRCEncode(blk, poly, mask=0):
    """Append the 5G NR CRC (poly '6', '11', '16', '24A', '24B' or '24C') to each column; mask is XORed into the parity.

    Example: nrCRCEncode([1, 0, 1, 1, 0, 0, 1, 0], '16')
    """
    return _crc_encode(blk, _crc_spec(_NR_CRC, poly, "NR CRC"), mask)


def nrCRCDecode(blkcrc, poly, mask=0, *, nargout=2):
    """Strip the NR CRC and return the data bits plus the CRC remainder (0 when the check passes).

    Example: blk, err = nrCRCDecode(nrCRCEncode([1, 0, 1, 1, 0, 0, 1, 0], '16'), '16', nargout=2)
    """
    return _outputs(nargout, *_crc_decode(blkcrc, _crc_spec(_NR_CRC, poly, "NR CRC"), mask))


def lteCRCEncode(blk, poly, mask=0):
    """Append the LTE CRC (poly '8', '16', '24A' or '24B') to each column; mask is XORed into the parity bits.

    Example: lteCRCEncode([1, 1, 0, 1, 0, 0, 1, 1], '24A')
    """
    return _crc_encode(blk, _crc_spec(_LTE_CRC, poly, "LTE CRC"), mask)


def lteCRCDecode(blkcrc, poly, mask=0, *, nargout=2):
    """Strip the LTE CRC and return the data bits plus the CRC remainder (0 when the check passes).

    Example: blk, err = lteCRCDecode(lteCRCEncode([1, 1, 0, 1, 0, 0, 1, 1], '8'), '8', nargout=2)
    """
    return _outputs(nargout, *_crc_decode(blkcrc, _crc_spec(_LTE_CRC, poly, "LTE CRC"), mask))


# ---------------------------------------------------------------- modulation mapping

_BITS = {"BPSK": 1, "PI/2-BPSK": 1, "QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8, "1024QAM": 10}


def _map(bits, modulation, allowed, label):
    mod = str(modulation).upper()
    if mod not in allowed:
        raise ValueError(f"{label} modulation must be one of " + ", ".join(sorted(allowed)))
    b = _bits(bits, "bits").reshape(-1)
    bps = _BITS[mod]
    if b.size % bps:
        raise ValueError(f"The number of bits must be a multiple of {bps}")
    if mod in ("BPSK", "PI/2-BPSK"):
        s = (1 - 2 * b) * (1 + 1j) / np.sqrt(2)
        if mod == "PI/2-BPSK":
            s = s * np.exp(0.5j * np.pi * (np.arange(b.size) % 2))
        return s
    groups = b.reshape(-1, bps)
    levels = bps // 2
    sign = 1 - 2 * groups

    def axis(sig):
        v = sig[:, levels - 1]
        for j in range(levels - 2, -1, -1):
            v = sig[:, j] * (2 ** (levels - 1 - j) - v)
        return v

    scale = np.sqrt(2 * (4 ** levels - 1) / 3)
    return (axis(sign[:, 0::2]) + 1j * axis(sign[:, 1::2])) / scale


def nrSymbolModulate(bits, modulation):
    """Map bits to unit-power constellation points (pi/2-BPSK, BPSK, QPSK, 16QAM, 64QAM, 256QAM, 1024QAM).

    Example: nrSymbolModulate([0, 0, 1, 1, 0, 1, 1, 0], '16QAM')
    """
    return _map(bits, modulation, set(_BITS), "NR")


def lteSymbolModulate(bits, modulation):
    """Map bits to LTE constellation points (BPSK, QPSK, 16QAM, 64QAM, 256QAM) with unit average power.

    Example: lteSymbolModulate([0, 1, 1, 0], 'QPSK')
    """
    return _map(bits, modulation, {"BPSK", "QPSK", "16QAM", "64QAM", "256QAM"}, "LTE")


# ---------------------------------------------------------------- layer mapping

_SPLIT = {5: (2, 3), 6: (3, 3), 7: (3, 4), 8: (4, 4)}


def nrLayerMap(cw, nlayers):
    """Distribute modulation symbols over layers (columns); use a pair of codeword vectors for 5 to 8 layers.

    Example: nrLayerMap([1, 2, 3, 4, 5, 6], 3)
    """
    v = int(scalar(nlayers, "nlayers"))
    if not 1 <= v <= 8:
        raise ValueError("nlayers must be between 1 and 8")
    if v <= 4:
        a = number(cw, "cw").reshape(-1)
        if a.size % v:
            raise ValueError("The number of symbols must be a multiple of nlayers")
        return a.reshape(-1, v)
    if not isinstance(cw, (list, tuple)) or len(cw) != 2:
        raise ValueError("Five or more layers need a list of two codeword vectors")
    parts = []
    for word, n in zip(cw, _SPLIT[v]):
        a = number(word, "cw").reshape(-1)
        if a.size % n:
            raise ValueError("Codeword length must be a multiple of its layer count")
        parts.append(a.reshape(-1, n))
    if parts[0].shape[0] != parts[1].shape[0]:
        raise ValueError("The codewords do not fill the layers evenly")
    return np.hstack(parts)


def nrLayerDemap(layers):
    """Merge layered symbols (rows x layers) back into codeword vectors; two vectors are returned for 5 to 8 layers.

    Example: nrLayerDemap([[1, 2, 3], [4, 5, 6]])
    """
    a = number(layers, "layers")
    if a.ndim != 2 or not 1 <= a.shape[1] <= 8:
        raise ValueError("layers must be a matrix with 1 to 8 columns")
    v = a.shape[1]
    if v <= 4:
        return a.reshape(-1)
    n0 = _SPLIT[v][0]
    return a[:, :n0].reshape(-1), a[:, n0:].reshape(-1)


def nrTransformPrecode(symbols, nrb):
    """DFT-spread blocks of 12*nrb symbols (columns of blocks for matrices) with unit-norm scaling.

    Example: nrTransformPrecode([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 1)
    """
    return _precode(symbols, nrb, False)


def nrTransformDeprecode(symbols, nrb):
    """Undo nrTransformPrecode with an inverse DFT over blocks of 12*nrb symbols.

    Example: nrTransformDeprecode(nrTransformPrecode([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 1), 1)
    """
    return _precode(symbols, nrb, True)


def _precode(symbols, nrb, inverse):
    a = number(symbols, "symbols")
    b = scalar(positive(nrb, "nrb"), "nrb")
    if b != int(b):
        raise ValueError("nrb must be a positive integer")
    m = 12 * int(b)
    cols, restore = _columns(a)
    if cols.shape[0] % m:
        raise ValueError(f"The number of symbols must be a multiple of {m}")
    out = np.empty_like(cols, dtype=complex)
    for j in range(cols.shape[1]):
        blocks = cols[:, j].reshape(m, -1, order="F")
        f = np.fft.ifft(blocks, axis=0) * np.sqrt(m) if inverse else np.fft.fft(blocks, axis=0) / np.sqrt(m)
        out[:, j] = f.reshape(-1, order="F")
    return restore(out)


# ---------------------------------------------------------------- segmentation

_ZC = sorted({a * 2 ** j for a in (2, 3, 5, 7, 9, 11, 13, 15) for j in range(8) if a * 2 ** j <= 384})
_LTE_K = (list(range(40, 513, 8)) + list(range(528, 1025, 16)) + list(range(1056, 2049, 32))
          + list(range(2112, 6145, 64)))


def _ldpc_plan(total, bgn):
    g = int(scalar(bgn, "bgn"))
    if g not in (1, 2):
        raise ValueError("bgn must be 1 or 2")
    kcb = 8448 if g == 1 else 3840
    if total <= kcb:
        c, l = 1, 0
    else:
        l = 24
        c = math.ceil(total / (kcb - l))
    bp = total + c * l
    if bp % c:
        raise ValueError("The block length must be divisible by the number of code blocks")
    kp = bp // c
    kb = 22 if g == 1 else (10 if total > 640 else 9 if total > 560 else 8 if total > 192 else 6)
    zc = next(z for z in _ZC if kb * z >= kp)
    return c, l, kp, (22 if g == 1 else 10) * zc, zc


def nrCodeBlockSegmentLDPC(blk, bgn):
    """Split a transport block into LDPC code blocks (columns), adding CRC-24B when needed; filler bits are -1.

    Example: nrCodeBlockSegmentLDPC([1, 0] * 2500, 1)
    """
    b = _bits(blk, "blk").reshape(-1)
    if b.size == 0:
        raise ValueError("blk must not be empty")
    c, l, kp, k, zc = _ldpc_plan(b.size, bgn)
    out = np.full((k, c), -1, dtype=np.int64)
    data = kp - l
    for r in range(c):
        piece = b[r * data:(r + 1) * data]
        out[:kp, r] = _crc_encode(piece, _NR_CRC["24B"], 0) if c > 1 else piece
    return out


def nrCodeBlockDesegmentLDPC(cbs, bgn, blklen, *, nargout=1):
    """Recombine LDPC code blocks into a block of blklen bits; nargout=2 also returns the per-block CRC remainders.

    Example: nrCodeBlockDesegmentLDPC(nrCodeBlockSegmentLDPC([1, 0] * 2500, 1), 1, 5000)
    """
    a = real(cbs, "cbs")
    a = a.reshape(-1, 1) if a.ndim == 1 else a
    n = int(scalar(positive(blklen, "blklen"), "blklen"))
    c, l, kp, k, zc = _ldpc_plan(n, bgn)
    if a.shape != (k, c):
        raise ValueError(f"cbs must be {k}-by-{c} for this block length")
    pieces, errs = [], []
    for r in range(c):
        col = a[:kp, r].astype(np.int64)
        if c > 1:
            data, e = _crc_decode(col, _NR_CRC["24B"], 0)
            errs.append(int(e))
            pieces.append(data)
        else:
            pieces.append(col)
    return _outputs(nargout, np.concatenate(pieces), np.array(errs if errs else [0]))


def _lte_plan(total):
    if total < 40:
        return 1, 0, [40], 40 - total
    l = 24 if total > 6144 else 0
    c = 1 if l == 0 else math.ceil(total / (6144 - l))
    bp = total + c * l
    kplus = next(k for k in _LTE_K if k * c >= bp)
    if c == 1:
        return 1, l, [kplus], kplus - bp
    kminus = max(k for k in _LTE_K if k < kplus)
    cm = (c * kplus - bp) // (kplus - kminus)
    sizes = [kminus] * cm + [kplus] * (c - cm)
    return c, l, sizes, sum(sizes) - bp


def lteCodeBlockSegment(blk):
    """Segment a bit vector into LTE turbo code blocks (list of vectors); filler bits (-1) lead the first block.

    Example: lteCodeBlockSegment([1, 0, 1] * 3000)
    """
    b = _bits(blk, "blk").reshape(-1)
    if b.size == 0:
        raise ValueError("blk must not be empty")
    c, l, sizes, filler = _lte_plan(b.size)
    pos, blocks = 0, []
    for r, size in enumerate(sizes):
        take = size - l - (filler if r == 0 else 0)
        piece = b[pos:pos + take]
        pos += take
        if c > 1:
            piece = _crc_encode(piece, _LTE_CRC["24B"], 0)
        if r == 0:
            piece = np.concatenate([np.full(filler, -1, dtype=np.int64), piece])
        blocks.append(piece)
    return blocks


def lteCodeBlockDesegment(cbs, blklen, *, nargout=1):
    """Rebuild a block of blklen bits from LTE code blocks; nargout=2 also returns per-block CRC remainders.

    Example: lteCodeBlockDesegment(lteCodeBlockSegment([1, 0, 1] * 3000), 9000)
    """
    n = int(scalar(positive(blklen, "blklen"), "blklen"))
    c, l, sizes, filler = _lte_plan(n)
    if not isinstance(cbs, (list, tuple)):
        cbs = [cbs]
    if len(cbs) != c:
        raise ValueError(f"Expected {c} code blocks for this block length")
    pieces, errs = [], []
    for r, word in enumerate(cbs):
        w = real(word, "code block").reshape(-1).astype(np.int64)
        if w.size != sizes[r]:
            raise ValueError("Code block sizes do not match the block length")
        if r == 0:
            w = w[filler:]
        if c > 1:
            w, e = _crc_decode(w, _LTE_CRC["24B"], 0)
            errs.append(int(e))
        pieces.append(w)
    return _outputs(nargout, np.concatenate(pieces), np.array(errs if errs else [0]))


# ---------------------------------------------------------------- WLAN

def wlanScramble(bits, scraminit):
    """Scramble bits with the 802.11 x^7+x^4+1 generator; scraminit is 1..127 (MSB first) or a 7-bit vector.

    Example: wlanScramble([0, 0, 0, 0, 0, 0, 0, 0], 127)
    """
    a = _bits(bits, "bits")
    init = np.asarray(scraminit)
    if init.size == 1:
        v = int(init.reshape(-1)[0])
        if not 1 <= v <= 127:
            raise ValueError("scraminit must be between 1 and 127")
        state = [(v >> (6 - i)) & 1 for i in range(7)]
    else:
        state = [int(t) for t in _bits(init, "scraminit").reshape(-1)]
        if len(state) != 7 or not any(state):
            raise ValueError("scraminit must be a nonzero 7-bit vector")
    cols, restore = _columns(a)
    seq = np.zeros(cols.shape[0], dtype=np.int64)
    s = state[:]
    for i in range(seq.size):
        out = s[0] ^ s[3]
        seq[i] = out
        s = s[1:] + [out]
    return restore(cols ^ seq[:, None])


def wlanChannelFrequency(channel, band):
    """Channel centre frequency in Hz for 802.11 channel numbers in the 2.4, 5 or 6 GHz band.

    Example: wlanChannelFrequency(6, 2.4)
    """
    ch = real(channel, "channel")
    if np.any(ch != np.round(ch)):
        raise ValueError("channel must contain integers")
    b = np.broadcast_to(real(band, "band"), ch.shape)
    out = np.empty(ch.shape)
    for idx in np.ndindex(ch.shape):
        n, g = int(ch[idx]), float(b[idx])
        if g == 2.4 and 1 <= n <= 14:
            f = 2484 if n == 14 else 2407 + 5 * n
        elif g == 5 and 1 <= n <= 200:
            f = 5000 + 5 * n
        elif g == 6 and 1 <= n <= 233:
            f = 5935 if n == 2 else 5950 + 5 * n
        else:
            raise ValueError("Unsupported band/channel combination")
        out[idx] = f * 1e6
    return ret(out)


_PUNCTURE = {"1/2": [1, 1], "2/3": [1, 1, 1, 0], "3/4": [1, 1, 1, 0, 0, 1], "5/6": [1, 1, 1, 0, 0, 1, 1, 0, 0, 1]}


def wlanBCCEncode(x, rate="1/2"):
    """802.11 rate-1/2 convolutional code (133, 171 octal, zero start state) with optional puncturing to 2/3, 3/4 or 5/6.

    Example: wlanBCCEncode([1, 0, 1, 1, 0, 0], '3/4')
    """
    key = str(rate)
    if key not in _PUNCTURE:
        raise ValueError("rate must be '1/2', '2/3', '3/4' or '5/6'")
    cols, restore = _columns(_bits(x, "x"))
    g0, g1 = (0, 2, 3, 5, 6), (0, 1, 2, 3, 6)
    pat = np.array(_PUNCTURE[key], dtype=bool)
    outs = []
    for col in cols.T:
        padded = np.concatenate([np.zeros(6, dtype=np.int64), col])
        a = np.zeros(col.size, dtype=np.int64)
        b = np.zeros(col.size, dtype=np.int64)
        for d in g0:
            a ^= padded[6 - d:6 - d + col.size]
        for d in g1:
            b ^= padded[6 - d:6 - d + col.size]
        coded = np.empty(2 * col.size, dtype=np.int64)
        coded[0::2], coded[1::2] = a, b
        keep = np.resize(pat, coded.size)
        outs.append(coded[keep])
    if len({o.size for o in outs}) != 1:
        raise ValueError("Columns produce different lengths")
    return restore(np.array(outs).T)


def numeric_coding_m32_groups():
    return {
        "5G NR": (nrPRBS, nrPSS, nrSSS, nrCRCEncode, nrCRCDecode, nrSymbolModulate, nrLayerMap, nrLayerDemap,
                  nrTransformPrecode, nrTransformDeprecode, nrCodeBlockSegmentLDPC, nrCodeBlockDesegmentLDPC),
        "LTE": (ltePRBS, lteCRCEncode, lteCRCDecode, lteSymbolModulate, lteCodeBlockSegment, lteCodeBlockDesegment),
        "WLAN": (wlanScramble, wlanChannelFrequency, wlanBCCEncode),
    }
