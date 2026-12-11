"""M34 wireless LAN and short-range radio helpers: constellation mapping, interleaving, preambles, whitening, GFSK."""

import math

import numpy as np

from .comms_util_m28 import number, positive, real, scalar

_RATE_MHZ = {"CBW5": 5, "CBW10": 10, "CBW20": 20, "CBW40": 40, "CBW80": 80, "CBW160": 160, "CBW320": 320}


def _int(value, label, low=None, high=None):
    v = scalar(value, label)
    if v != round(v) or (low is not None and v < low) or (high is not None and v > high):
        raise ValueError(f"{label} must be an integer" + (f" between {low} and {high}" if high is not None else
                                                          (f" of at least {low}" if low is not None else "")))
    return int(v)


def _bits01(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isin(a, (0, 1))):
        raise ValueError(f"{label} must contain only 0 and 1")
    return a.astype(np.int64)


def _rate(cbw):
    key = str(cbw).upper()
    if key not in _RATE_MHZ:
        raise ValueError("cbw must be one of " + ", ".join(_RATE_MHZ))
    return _RATE_MHZ[key] * 1e6


# ---------------------------------------------------------------- constellations

def _scale(nbpsc):
    n = _int(nbpsc, "nbpsc", 1, 12)
    if n > 2 and n % 2:
        raise ValueError("nbpsc must be 1, 2, 4, 6, 8, 10 or 12")
    return n, (1.0 if n == 1 else 1 / math.sqrt(2 * (4 ** (n // 2) - 1) / 3))


def _levels(group_bits):
    """Pulse amplitude of reflected-Gray groups (rows of bits, first bit most significant)."""
    nb = group_bits.shape[-1]
    gray = np.zeros(group_bits.shape[:-1], dtype=np.int64)
    run = np.zeros_like(gray)
    for i in range(nb):
        run = run ^ group_bits[..., i]
        gray = (gray << 1) | run
    return 2 * gray - (2 ** nb - 1)


def _table(n):
    """All constellation points for nbpsc = n, indexed by the integer value of the bit group (first bit most significant)."""
    count = 1 << n
    idx = np.arange(count)
    bits = (idx[:, None] >> np.arange(n - 1, -1, -1)) & 1
    return _map_bits(bits, n)


def _map_bits(bits, n):
    n, k = _scale(n)
    if n == 1:
        return (2 * bits[..., 0] - 1).astype(complex)
    h = n // 2
    return k * (_levels(bits[..., :h]) + 1j * _levels(bits[..., h:]))


def wlanConstellationMap(bits, nbpsc):
    """Map bits to 802.11 constellation points (Gray labelling, unit average power); nbpsc bits per symbol, 1 to 12.

    BPSK maps 0 to -1 and 1 to +1; otherwise the first half of each group selects the in-phase level, the second half the quadrature level.

    Example: wlanConstellationMap([0, 0, 1, 1, 0, 1, 1, 0], 4)
    """
    b = _bits01(bits, "bits").reshape(-1)
    n, _ = _scale(nbpsc)
    if b.size % n:
        raise ValueError(f"The number of bits must be a multiple of {n}")
    return _map_bits(b.reshape(-1, n), n)


def wlanConstellationDemap(symbols, noisevar, nbpsc):
    """Max-log soft demapping of 802.11 symbols to log-likelihood ratios (positive means bit 0), nbpsc values per symbol.

    Example: wlanConstellationDemap([0.3 + 0.1j, -1.0 + 0.9j], 0.5, 2)
    """
    y = number(symbols, "symbols").reshape(-1)
    nv = scalar(positive(noisevar, "noisevar"), "noisevar")
    n, _ = _scale(nbpsc)
    pts = _table(n)
    dist = np.abs(y[:, None] - pts[None, :]) ** 2
    idx = np.arange(1 << n)
    out = np.empty((y.size, n))
    for i in range(n):
        one = ((idx >> (n - 1 - i)) & 1).astype(bool)
        out[:, i] = (dist[:, one].min(axis=1) - dist[:, ~one].min(axis=1)) / nv
    return out.reshape(-1)


def wlanClosestReferenceSymbol(symbols, nbpsc):
    """Nearest 802.11 constellation point (hard decision) for each received symbol; nbpsc bits per symbol.

    Example: wlanClosestReferenceSymbol([0.2 + 0.9j, -0.8 - 0.1j], 2)
    """
    y = number(symbols, "symbols")
    n, k = _scale(nbpsc)
    if n == 1:
        return np.where(y.real >= 0, 1.0, -1.0).astype(complex)
    h = n // 2
    top = 2 ** h - 1

    def snap(v):
        return np.clip(2 * np.round((v / k + top) / 2) - top, -top, top) * k

    return snap(y.real) + 1j * snap(y.imag)


# ---------------------------------------------------------------- interleaving and stream parsing

_COLS = {"NON-HT": {"CBW20": (48, 16)}, "HT": {"CBW20": (52, 13), "CBW40": (108, 18)},
         "VHT": {"CBW20": (52, 13), "CBW40": (108, 18), "CBW80": (234, 26)}}


def _interleave_map(kind, ncbpssi, cbw):
    key = str(kind).upper()
    if key not in _COLS:
        raise ValueError("type must be 'Non-HT', 'HT' or 'VHT'")
    table = _COLS[key]
    bw = str(cbw).upper()
    if bw not in table:
        raise ValueError(f"cbw for {kind} must be one of " + ", ".join(table))
    nsd, ncol = table[bw]
    n = _int(ncbpssi, "ncbpssi", 1)
    if n % nsd:
        raise ValueError(f"ncbpssi must be a multiple of {nsd} for this bandwidth")
    nbpscs = n // nsd
    s = max(nbpscs // 2, 1)
    nrow = n // ncol
    k = np.arange(n)
    i = nrow * (k % ncol) + k // ncol
    j = s * (i // s) + (i + n - (ncol * i) // n) % s
    return j  # coded bit k goes to position j[k]


def wlanBCCInterleave(bits, type_, ncbpssi, cbw="CBW20"):
    """Two-step 802.11 block interleaver of one spatial stream for convolutional coding (first stream, no frequency rotation).

    type_ is 'Non-HT', 'HT' or 'VHT'; ncbpssi is the number of coded bits per symbol and stream (data tones times bits
    per tone). Vectors or matrices (columns) with a multiple of ncbpssi rows are processed block by block.

    Example: wlanBCCInterleave(mod(colon(0, 95), 2).ravel(), 'Non-HT', 96)
    """
    a = np.asarray(bits)
    if a.dtype.kind not in "biuf":
        raise ValueError("bits must be numeric")
    j = _interleave_map(type_, ncbpssi, cbw)
    n = j.size
    cols = a.reshape(-1, 1) if a.ndim == 1 else a
    if cols.shape[0] % n:
        raise ValueError(f"The number of rows must be a multiple of {n}")
    out = np.empty_like(cols)
    for b in range(cols.shape[0] // n):
        blk = cols[b * n:(b + 1) * n]
        res = np.empty_like(blk)
        res[j] = blk
        out[b * n:(b + 1) * n] = res
    return out[:, 0] if a.ndim == 1 else out


def wlanBCCDeinterleave(values, type_, ncbpssi, cbw="CBW20"):
    """Inverse of wlanBCCInterleave for bits or soft values.

    Example: wlanBCCDeinterleave(wlanBCCInterleave(mod(colon(0, 95), 2).ravel(), 'Non-HT', 96), 'Non-HT', 96)
    """
    a = np.asarray(values)
    if a.dtype.kind not in "biuf":
        raise ValueError("values must be numeric")
    j = _interleave_map(type_, ncbpssi, cbw)
    n = j.size
    cols = a.reshape(-1, 1) if a.ndim == 1 else a
    if cols.shape[0] % n:
        raise ValueError(f"The number of rows must be a multiple of {n}")
    out = np.empty_like(cols)
    for b in range(cols.shape[0] // n):
        out[b * n:(b + 1) * n] = cols[b * n:(b + 1) * n][j]
    return out[:, 0] if a.ndim == 1 else out


def wlanStreamParse(bits, nss, nbpscs):
    """Distribute coded bits over spatial streams in round-robin blocks of max(1, nbpscs/2) bits; one stream per column.

    Example: wlanStreamParse(mod(colon(0, 23), 2).ravel(), 2, 4)
    """
    a = np.asarray(bits)
    if a.dtype.kind not in "biuf":
        raise ValueError("bits must be numeric")
    a = a.reshape(-1)
    ns, nb = _int(nss, "nss", 1, 8), _int(nbpscs, "nbpscs", 1)
    s = max(nb // 2, 1)
    if a.size % (ns * s):
        raise ValueError(f"The number of bits must be a multiple of {ns * s}")
    k = np.arange(a.size)
    out = np.empty((a.size // ns, ns), dtype=a.dtype)
    out[s * (k // (s * ns)) + k % s, (k // s) % ns] = a
    return out


def wlanStreamDeparse(streams, nbpscs):
    """Inverse of wlanStreamParse: merge the columns of a stream matrix back into one sequence.

    Example: wlanStreamDeparse(wlanStreamParse(mod(colon(0, 23), 2).ravel(), 2, 4), 4)
    """
    a = np.asarray(streams)
    if a.dtype.kind not in "biuf" or a.ndim != 2:
        raise ValueError("streams must be a numeric matrix with one stream per column")
    ns = a.shape[1]
    s = max(_int(nbpscs, "nbpscs", 1) // 2, 1)
    if a.shape[0] % s:
        raise ValueError(f"Each stream length must be a multiple of {s}")
    k = np.arange(a.size)
    return a[s * (k // (s * ns)) + k % s, (k // s) % ns]


# ---------------------------------------------------------------- preamble fields and offset estimation

_STF = {-24: 1 + 1j, -20: -1 - 1j, -16: 1 + 1j, -12: -1 - 1j, -8: -1 - 1j, -4: 1 + 1j, 4: -1 - 1j, 8: -1 - 1j,
        12: 1 + 1j, 16: 1 + 1j, 20: 1 + 1j, 24: 1 + 1j}
_LTF = [1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0, 1, -1, -1, 1, 1, -1, 1,
        -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1]


def _symbol(values_by_carrier):
    x = np.zeros(64, dtype=complex)
    for k, v in values_by_carrier.items():
        x[k % 64] = v
    return np.fft.ifft(x) * 8.0  # unitary scaling, sqrt(64)


def wlanLSTF():
    """Legacy short training field at 20 MHz: 160 samples, the 64-point symbol of twelve tones repeated 2.5 times.

    Tone values are sqrt(13/6)(+-1 +-1j) on every fourth carrier from -24 to 24; the IFFT is unitary. The waveform
    repeats every 16 samples.

    Example: wlanLSTF()
    """
    sym = _symbol({k: math.sqrt(13 / 6) * v for k, v in _STF.items()})
    return np.tile(sym, 3)[:160]


def wlanLLTF():
    """Legacy long training field at 20 MHz: 160 samples (a 32-sample guard followed by two copies of the 64-sample symbol).

    The 52 tones are +-1 on carriers -26..26 (DC empty); the IFFT is unitary.

    Example: wlanLLTF()
    """
    sym = _symbol({k - 26: v for k, v in enumerate(_LTF)})
    return np.concatenate((sym[32:], sym, sym))


def wlanCoarseCFOEstimate(rx, cbw="CBW20"):
    """Carrier frequency offset in hertz from the short training field using the 16-sample (at 20 MHz) repetition.

    Unambiguous within +-fs/32 of the sample rate; rx holds at least 33 samples of the field.

    Example: wlanCoarseCFOEstimate(wlanLSTF() * exp(2j * pi() * 50e3 * colon(0, 159).ravel() / 20e6))
    """
    fs = _rate(cbw)
    lag = int(16 * max(fs / 20e6, 1))
    x = number(rx, "rx").reshape(-1)
    if x.size <= lag:
        raise ValueError("rx is too short for the training field repetition")
    corr = np.sum(np.conj(x[:-lag]) * x[lag:])
    return float(np.angle(corr) * fs / (2 * np.pi * lag))


def wlanFineCFOEstimate(rx, cbw="CBW20"):
    """Carrier frequency offset in hertz from the two long training symbols (160 samples at 20 MHz, scaled with bandwidth).

    The two 64-sample symbols (after the 32-sample guard) are correlated; the estimate is unambiguous within +-fs/128.

    Example: wlanFineCFOEstimate(wlanLLTF() * exp(2j * pi() * 5e3 * colon(0, 159).ravel() / 20e6))
    """
    fs = _rate(cbw)
    mult = int(max(fs / 20e6, 1))
    x = number(rx, "rx").reshape(-1)
    if x.size < 160 * mult:
        raise ValueError(f"rx must hold at least {160 * mult} samples")
    a, b = x[32 * mult:96 * mult], x[96 * mult:160 * mult]
    return float(np.angle(np.sum(np.conj(a) * b)) * fs / (2 * np.pi * 64 * mult))


# ---------------------------------------------------------------- Bluetooth

def bluetoothWhiten(bits, channel=None, init=None):
    """Whiten or de-whiten bits with the x^7 + x^4 + 1 generator of Bluetooth (the operation is its own inverse).

    The register starts as [1, six bits of channel (most significant first)] for a channel index 0..39, or as the
    explicit 7-element vector init (position 0 first).

    Example: bluetoothWhiten([0, 1, 1, 0, 1, 0, 0, 1], 37)
    """
    b = _bits01(bits, "bits").reshape(-1)
    if (channel is None) == (init is None):
        raise ValueError("Specify exactly one of channel and init")
    if channel is not None:
        c = _int(channel, "channel", 0, 63)
        reg = [1] + [(c >> (5 - i)) & 1 for i in range(6)]
    else:
        reg = [int(v) for v in _bits01(init, "init").reshape(-1)]
        if len(reg) != 7:
            raise ValueError("init must have seven elements")
    out = np.empty_like(b)
    for i, v in enumerate(b):
        o = reg[6]
        out[i] = v ^ o
        reg = [o] + reg[:6]
        reg[4] ^= o
    return out


def bluetoothPacketDuration(phy, payloadbytes):
    """Air time in microseconds of a low-energy packet whose PDU has a 2-byte header, payloadbytes bytes and a 3-byte CRC.

    phy is 'LE1M', 'LE2M', 'LE500K' or 'LE125K'.

    Example: bluetoothPacketDuration('LE1M', 27)
    """
    n = _int(payloadbytes, "payloadbytes", 0, 255)
    key = str(phy).upper()
    pdu_bits = (2 + n + 3) * 8
    if key == "LE1M":
        return float((1 + 4 + 2 + n + 3) * 8)
    if key == "LE2M":
        return float((2 + 4 + 2 + n + 3) * 4)
    if key == "LE125K":
        return float(80 + 256 + 16 + 24 + 8 * pdu_bits + 24)
    if key == "LE500K":
        return float(80 + 256 + 16 + 24 + 2 * pdu_bits + 6)
    raise ValueError("phy must be 'LE1M', 'LE2M', 'LE500K' or 'LE125K'")


def _perm16(v):
    hi, lo = v >> 8, v & 0xFF
    rev = lambda x: int(format(x, "08b")[::-1], 2)
    return (rev(hi) << 8) | rev(lo)


def bleChannelSelection(usedchannels, algorithm=1, hopincrement=5, lastunmapped=0, eventcounter=0,
                        accessaddress=0x8E89BED6):
    """Next data channel of a low-energy connection; algorithm 1 uses hopincrement/lastunmapped, algorithm 2 the event counter.

    usedchannels lists the usable channel indices (0..36). Returns (channel, unmapped_channel). Algorithm 2 derives its
    identifier from the access address and runs three rounds of byte-wise bit reversal and multiply-add-modulo mixing.

    Example: bleChannelSelection([0, 3, 5, 8, 13, 21, 30], 1, 7, 12)
    """
    used = sorted({int(v) for v in real(usedchannels, "usedchannels").reshape(-1)})
    if len(used) < 2 or used[0] < 0 or used[-1] > 36:
        raise ValueError("usedchannels must list at least two channel indices between 0 and 36")
    alg = _int(algorithm, "algorithm", 1, 2)
    if alg == 1:
        hop = _int(hopincrement, "hopincrement", 5, 16)
        unmapped = (_int(lastunmapped, "lastunmapped", 0, 36) + hop) % 37
        if unmapped in used:
            return unmapped, unmapped
        return used[unmapped % len(used)], unmapped
    aa = _int(accessaddress, "accessaddress", 0, 2 ** 32 - 1)
    chan_id = (aa >> 16) ^ (aa & 0xFFFF)
    prn = _int(eventcounter, "eventcounter", 0, 65535) ^ chan_id
    for _ in range(3):
        prn = (17 * _perm16(prn) + chan_id) % 65536
    prn_e = prn ^ chan_id
    unmapped = prn_e % 37
    if unmapped in used:
        return unmapped, unmapped
    return used[(len(used) * prn_e) // 65536], unmapped


_GFSK = {"LE1M": (0.5, 1e6), "LE2M": (0.5, 2e6), "BR": (0.32, 1e6)}


def _gfsk_params(mode):
    key = str(mode).upper()
    if key not in _GFSK:
        raise ValueError("mode must be 'LE1M', 'LE2M' or 'BR'")
    return _GFSK[key]


def bluetoothWaveformGenerator(bits, mode="LE1M", sps=8):
    """Baseband GFSK waveform (complex, constant envelope) of a bit vector: Gaussian filter BT = 0.5, span of 4 symbols.

    mode sets the modulation index (0.5 for 'LE1M' and 'LE2M', 0.32 for 'BR'); sps is samples per symbol. The output has
    sps*len(bits) samples and starts with zero phase.

    Example: bluetoothWaveformGenerator([1, 0, 1, 1, 0, 0, 1, 0], 'LE1M', 8)
    """
    b = _bits01(bits, "bits").reshape(-1)
    if b.size == 0:
        raise ValueError("bits must not be empty")
    h, _ = _gfsk_params(mode)
    s = _int(sps, "sps", 2)
    bt = 0.5
    t = (np.arange(4 * s + 1) - 2 * s) / s
    g = np.exp(-2 * np.pi ** 2 * bt ** 2 * t ** 2 / math.log(2))
    g /= g.sum()
    freq = np.convolve(np.repeat(2.0 * b - 1, s), g, mode="same")
    phase = np.cumsum(np.pi * h * freq / s)
    return np.exp(1j * phase)


def bleIdealReceiver(waveform, mode="LE1M", sps=8):
    """Noise-free GFSK receiver: sums the instantaneous frequency over each symbol and decides by its sign.

    Inverts bluetoothWaveformGenerator for the same mode and sps; returns the bits.

    Example: bleIdealReceiver(bluetoothWaveformGenerator([1, 0, 1, 1, 0, 0, 1, 0], 'LE1M', 8), 'LE1M', 8)
    """
    w = number(waveform, "waveform").reshape(-1)
    _gfsk_params(mode)
    s = _int(sps, "sps", 2)
    if w.size == 0 or w.size % s:
        raise ValueError("waveform length must be a nonzero multiple of sps")
    d = np.angle(w * np.conj(np.concatenate(([1.0 + 0j], w[:-1]))))
    return (d.reshape(-1, s).sum(axis=1) > 0).astype(np.int64)


def numeric_wlanbt_m34_groups():
    return {
        "WLAN mapping and coding (M34)": (wlanConstellationMap, wlanConstellationDemap, wlanClosestReferenceSymbol,
                                          wlanBCCInterleave, wlanBCCDeinterleave, wlanStreamParse, wlanStreamDeparse),
        "WLAN preamble (M34)": (wlanLSTF, wlanLLTF, wlanCoarseCFOEstimate, wlanFineCFOEstimate),
        "Bluetooth (M34)": (bluetoothWhiten, bluetoothPacketDuration, bleChannelSelection,
                            bluetoothWaveformGenerator, bleIdealReceiver),
    }
