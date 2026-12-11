"""M34 cellular physical-layer parameters: transport block size, MCS/CQI tables, numerology, OFDM, sequences, path loss."""

import math

import numpy as np

from .comms_coding_m32 import nrPRBS
from .comms_util_m28 import number, positive, real, ret, scalar

_QM = {"BPSK": 1, "PI/2-BPSK": 1, "QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8, "1024QAM": 10}


def _int(value, label, low=None, high=None):
    v = scalar(value, label)
    if v != round(v) or (low is not None and v < low) or (high is not None and v > high):
        raise ValueError(f"{label} must be an integer" + (f" between {low} and {high}" if high is not None else
                                                          (f" of at least {low}" if low is not None else "")))
    return int(v)


# ---------------------------------------------------------------- transport block size and tables

_TBS_TABLE = (24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 208,
              224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480, 504, 528, 552, 576, 608, 640,
              672, 704, 736, 768, 808, 848, 888, 928, 984, 1032, 1064, 1128, 1160, 1192, 1224, 1256, 1288, 1320, 1352,
              1416, 1480, 1544, 1608, 1672, 1736, 1800, 1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536,
              2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824)


def nrTBS(modulation, nlayers, nprb, nrepre, tcr, xoh=0, tbscaling=1.0):
    """Transport block size in bits from the intermediate-size rule: Ninfo = NRE * R * Qm * layers * scaling.

    modulation is a name ('QPSK', '16QAM', '64QAM', '256QAM', '1024QAM', 'BPSK', 'pi/2-BPSK') or Qm; nrepre is the number
    of resource elements per PRB and slot, xoh the overhead per PRB (at most 156 elements are counted per PRB), tcr
    the target code rate. Small sizes snap to a 93-entry table, large ones to a multiple of the code block size.

    Example: nrTBS('16QAM', 2, 52, 138, 0.5)
    """
    if isinstance(modulation, str):
        qm = _QM.get(modulation.upper())
        if qm is None:
            raise ValueError("modulation must be BPSK, pi/2-BPSK, QPSK, 16QAM, 64QAM, 256QAM or 1024QAM")
    else:
        qm = _int(modulation, "modulation", 1, 10)
    v = _int(nlayers, "nlayers", 1, 8)
    npr = _int(nprb, "nprb", 1)
    re_prb = scalar(nrepre, "nrepre") - scalar(xoh, "xoh")
    r = scalar(tcr, "tcr")
    scale = scalar(tbscaling, "tbscaling")
    if re_prb <= 0 or not 0 < r < 1 or scale not in (0.25, 0.5, 1.0):
        raise ValueError("Need nrepre > xoh, 0 < tcr < 1 and tbscaling in {0.25, 0.5, 1}")
    nre = min(156, re_prb) * npr
    ninfo = nre * r * qm * v * scale
    if ninfo <= 3824:
        n = max(3, math.floor(math.log2(ninfo)) - 6)
        ninfo_q = max(24, 2 ** n * math.floor(ninfo / 2 ** n))
        return next(t for t in _TBS_TABLE if t >= ninfo_q)
    n = math.floor(math.log2(ninfo - 24)) - 5
    ninfo_q = max(3840, 2 ** n * round((ninfo - 24) / 2 ** n))
    if r <= 0.25:
        c = math.ceil((ninfo_q + 24) / 3816)
        return 8 * c * math.ceil((ninfo_q + 24) / (8 * c)) - 24
    if ninfo_q > 8424:
        c = math.ceil((ninfo_q + 24) / 8424)
        return 8 * c * math.ceil((ninfo_q + 24) / (8 * c)) - 24
    return 8 * math.ceil((ninfo_q + 24) / 8) - 24


_MCS64 = [(2, 120), (2, 157), (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526), (2, 602), (2, 679),
          (4, 340), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616), (4, 658), (6, 438), (6, 466), (6, 517),
          (6, 567), (6, 616), (6, 666), (6, 719), (6, 772), (6, 822), (6, 873), (6, 910), (6, 948)]
_MCS256 = [(2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616),
           (4, 658), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719), (6, 772), (6, 822), (6, 873),
           (8, 682.5), (8, 711), (8, 754), (8, 797), (8, 841), (8, 885), (8, 916.5), (8, 948)]
_MCSLOW = [(2, 30), (2, 40), (2, 50), (2, 64), (2, 78), (2, 99), (2, 120), (2, 157), (2, 193), (2, 251), (2, 308),
           (2, 379), (2, 449), (2, 526), (2, 602), (4, 340), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616),
           (6, 438), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719), (6, 772)]
_CQI1 = [(2, 78), (2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378), (4, 490), (4, 616), (6, 466), (6, 567),
         (6, 666), (6, 772), (6, 873), (6, 948)]
_CQI2 = [(2, 78), (2, 193), (2, 449), (4, 378), (4, 490), (4, 616), (6, 466), (6, 567), (6, 666), (6, 772), (6, 873),
         (8, 711), (8, 797), (8, 885), (8, 948)]
_MOD_NAMES = {1: "BPSK", 2: "QPSK", 4: "16QAM", 6: "64QAM", 8: "256QAM"}


def _table(rows, first_index):
    qm = np.array([r[0] for r in rows])
    rate = np.array([r[1] for r in rows], dtype=float) / 1024.0
    return {"Index": np.arange(first_index, first_index + len(rows)), "Qm": qm, "TargetCodeRate": rate,
            "SpectralEfficiency": qm * rate, "Modulation": [_MOD_NAMES[int(q)] for q in qm]}


def _mcs_tables(name):
    tabs = {"QAM64Table": _table(_MCS64, 0), "QAM256Table": _table(_MCS256, 0), "QAM64LowSETable": _table(_MCSLOW, 0)}
    if name is None:
        return tabs
    if name not in tabs:
        raise ValueError("name must be 'QAM64Table', 'QAM256Table' or 'QAM64LowSETable'")
    return tabs[name]


def nrPDSCHMCSTables(name=None):
    """Downlink modulation and coding scheme tables as dicts (Index, Qm, TargetCodeRate, SpectralEfficiency, Modulation).

    Returns all of 'QAM64Table', 'QAM256Table' and 'QAM64LowSETable' in one dict, or one table if name is given.
    Reserved indices are not listed.

    Example: nrPDSCHMCSTables('QAM256Table')
    """
    return _mcs_tables(name)


def nrCQITables(name=None):
    """Channel quality indicator tables 'CQITable1' (up to 64QAM) and 'CQITable2' (up to 256QAM) for CQI 1..15 as dicts.

    Example: nrCQITables('CQITable1')
    """
    tabs = {"CQITable1": _table(_CQI1, 1), "CQITable2": _table(_CQI2, 1)}
    if name is None:
        return tabs
    if name not in tabs:
        raise ValueError("name must be 'CQITable1' or 'CQITable2'")
    return tabs[name]


def lteMCS(imcs):
    """Modulation name and transport block size index of an LTE MCS index 0..28 (64QAM downlink table).

    Returns (modulation, itbs).

    Example: lteMCS(15)
    """
    i = _int(imcs, "imcs", 0, 28)
    if i <= 10:
        return "QPSK", min(i, 9)
    if i <= 16:
        return "16QAM", i - 1
    if i == 17:
        return "64QAM", 15
    return "64QAM", i - 2


# ---------------------------------------------------------------- OFDM numerology and waveforms

_NR_SCS = {15: 0, 30: 1, 60: 2, 120: 3, 240: 4, 480: 5}
_LTE_NFFT = {6: 128, 15: 256, 25: 512, 50: 1024, 75: 1536, 100: 2048}


def _nr_sizes(nrb, scs, cp, nfft):
    n = _int(nrb, "nrb", 1, 275)
    s = _int(scs, "scs", 1)
    if s not in _NR_SCS:
        raise ValueError("scs must be 15, 30, 60, 120, 240 or 480 (kHz)")
    key = str(cp).lower()
    if key not in ("normal", "extended") or (key == "extended" and s != 60):
        raise ValueError("cp must be 'normal', or 'extended' for 60 kHz only")
    if nfft is None:
        nfft = max(128, 2 ** math.ceil(math.log2(12 * n / 0.85)))
    nfft = _int(nfft, "nfft", 12 * n)
    base = 512 if key == "extended" else 144
    cp_len = nfft * base / 2048
    first_extra = nfft * 16 / 2048 if key == "normal" else 0
    if cp_len != int(cp_len) or first_extra != int(first_extra):
        raise ValueError("nfft is too small for an integer number of cyclic prefix samples")
    return n, s, _NR_SCS[s], key, nfft, int(cp_len), int(first_extra)


def nrOFDMInfo(nrb, scs, cp="normal", nfft=None):
    """Numerology of a carrier: FFT length, sample rate and cyclic prefix lengths of every symbol in one subframe.

    nrb is the carrier width in resource blocks, scs the spacing in kHz. Unless nfft is given, it is the smallest power
    of two (at least 128) for which 12*nrb occupies at most 85 percent of the bins. The first symbol of each half-subframe has a
    prefix longer by 16/2048 of the FFT length. Returns a dict.

    Example: nrOFDMInfo(52, 15)
    """
    n, s, mu, key, nf, cpl, extra = _nr_sizes(nrb, scs, cp, nfft)
    sym = 12 if key == "extended" else 14
    slots = 2 ** mu
    cps = []
    for k in range(sym * slots):
        cps.append(cpl + (extra if k % (sym // 2 * slots) == 0 else 0))
    return {"Nfft": nf, "SampleRate": float(nf * s * 1000), "SymbolsPerSlot": sym, "SlotsPerSubframe": slots,
            "CyclicPrefixLengths": np.array(cps), "SymbolLengths": np.array(cps) + nf, "SubcarrierSpacing": s}


def _grid3(grid):
    g = number(grid, "grid")
    if g.ndim == 2:
        return g[:, :, None], True
    if g.ndim != 3:
        raise ValueError("grid must be a matrix (subcarriers by symbols) or a 3-D array with antennas on the third axis")
    return g, False


def _place(sym_vals, k, nfft, dc_null):
    bins = np.zeros((nfft,) + sym_vals.shape[1:], dtype=complex)
    half = k // 2
    bins[nfft - half:] = sym_vals[:half]
    bins[(1 if dc_null else 0):(1 if dc_null else 0) + half] = sym_vals[half:]
    return bins


def _extract(bins, k, nfft, dc_null):
    half = k // 2
    off = 1 if dc_null else 0
    return np.concatenate((bins[nfft - half:], bins[off:off + half]))


def _modulate(g, nfft, cp_lengths, dc_null):
    k, l, p = g.shape
    pieces = []
    for i in range(l):
        x = np.fft.ifft(_place(g[:, i, :], k, nfft, dc_null), axis=0) * math.sqrt(nfft)
        c = cp_lengths[i]
        pieces.append(np.concatenate((x[nfft - c:], x), axis=0) if c else x)
    return np.concatenate(pieces, axis=0)


def _demodulate(w, k, nfft, cp_lengths, dc_null):
    out = np.zeros((k, len(cp_lengths), w.shape[1]), dtype=complex)
    pos = 0
    for i, c in enumerate(cp_lengths):
        seg = w[pos + c:pos + c + nfft]
        out[:, i, :] = _extract(np.fft.fft(seg, axis=0) / math.sqrt(nfft), k, nfft, dc_null)
        pos += c + nfft
    return out


def _nr_cps(info, initialslot, count):
    sym, slots = info["SymbolsPerSlot"], info["SlotsPerSubframe"]
    half = sym // 2 * slots
    cpl = int(info["CyclicPrefixLengths"][1])
    first = int(info["CyclicPrefixLengths"][0])
    out = []
    for i in range(count):
        idx = (initialslot * sym + i) % (sym * slots)
        out.append(first if idx % half == 0 else cpl)
    return out


def nrOFDMModulate(grid, scs, initialslot=0, nfft=None, cp="normal"):
    """Time-domain waveform of a resource grid (subcarriers by symbols, optionally by antennas) with cyclic prefixes.

    Rows map to bins around DC (lower half to negative frequencies, DC bin used, no half-subcarrier shift). The IFFT is
    unitary (scaled by sqrt(nfft)). Symbols are taken in whole slots starting at slot number initialslot.

    Example: nrOFDMModulate(ones((24, 14)), 15)
    """
    g, _ = _grid3(grid)
    nrb = g.shape[0] // 12
    if g.shape[0] % 12 or nrb < 1:
        raise ValueError("The number of subcarriers must be a multiple of 12")
    info = nrOFDMInfo(nrb, scs, cp, nfft)
    sym = info["SymbolsPerSlot"]
    if g.shape[1] % sym:
        raise ValueError(f"The number of symbols must be a multiple of {sym}")
    cps = _nr_cps(info, _int(initialslot, "initialslot", 0), g.shape[1])
    w = _modulate(g, info["Nfft"], cps, False)
    return w[:, 0] if np.ndim(grid) == 2 else w


def nrOFDMDemodulate(waveform, nrb, scs, initialslot=0, nfft=None, cp="normal"):
    """Recover the resource grid from a waveform made by nrOFDMModulate (whole slots; nrb carrier resource blocks).

    Example: nrOFDMDemodulate(nrOFDMModulate(ones((24, 14)), 15), 2, 15)
    """
    info = nrOFDMInfo(nrb, scs, cp, nfft)
    w = number(waveform, "waveform")
    one = w.ndim == 1
    w = w.reshape(-1, 1) if one else w
    sym = info["SymbolsPerSlot"]
    total, count = w.shape[0], 0
    cps = _nr_cps(info, _int(initialslot, "initialslot", 0), total // info["Nfft"] + 1)
    used = 0
    while count < len(cps) and used + cps[count] + info["Nfft"] <= total:
        used += cps[count] + info["Nfft"]
        count += 1
    count -= count % sym
    if count == 0:
        raise ValueError("waveform is shorter than one slot")
    grid = _demodulate(w, 12 * int(nrb), info["Nfft"], cps[:count], False)
    return grid[:, :, 0] if one else grid


def _lte_sizes(nrb, cp, nfft):
    n = _int(nrb, "nrb", 6, 110)
    key = str(cp).lower()
    if key not in ("normal", "extended"):
        raise ValueError("cp must be 'normal' or 'extended'")
    if nfft is None:
        nfft = next((v for k, v in sorted(_LTE_NFFT.items()) if k >= n), None) or 2 ** math.ceil(math.log2(12 * n / 0.9))
    nfft = _int(nfft, "nfft", 12 * n + 1)
    return n, key, nfft


def lteOFDMInfo(nrb, cp="normal", nfft=None):
    """Numerology of an LTE carrier of nrb resource blocks: FFT length, sample rate and cyclic prefix lengths per slot.

    Returns a dict (Nfft, SampleRate, SymbolsPerSlot, SlotsPerSubframe, CyclicPrefixLengths for one slot, SymbolLengths).

    Example: lteOFDMInfo(25)
    """
    n, key, nf = _lte_sizes(nrb, cp, nfft)
    if key == "normal":
        cps = [round(160 * nf / 2048)] + [round(144 * nf / 2048)] * 6
    else:
        cps = [round(512 * nf / 2048)] * 6
    return {"Nfft": nf, "SampleRate": float(15000 * nf), "SymbolsPerSlot": len(cps), "SlotsPerSubframe": 2,
            "CyclicPrefixLengths": np.array(cps), "SymbolLengths": np.array(cps) + nf}


def lteOFDMModulate(grid, cp="normal", nfft=None):
    """LTE downlink-style OFDM modulation of a grid (12*nrb rows, slots of 7 or 6 symbols) with an empty DC bin.

    The IFFT is unitary (scaled by sqrt(nfft)). Returns samples (one column per antenna for a 3-D grid).

    Example: lteOFDMModulate(ones((72, 14)), 'normal')
    """
    g, _ = _grid3(grid)
    if g.shape[0] % 12:
        raise ValueError("The number of subcarriers must be a multiple of 12")
    info = lteOFDMInfo(g.shape[0] // 12, cp, nfft)
    per = info["SymbolsPerSlot"]
    if g.shape[1] % per:
        raise ValueError(f"The number of symbols must be a multiple of {per}")
    cps = list(info["CyclicPrefixLengths"]) * (g.shape[1] // per)
    w = _modulate(g, info["Nfft"], cps, True)
    return w[:, 0] if np.ndim(grid) == 2 else w


def lteOFDMDemodulate(waveform, nrb, cp="normal", nfft=None):
    """Recover the LTE resource grid (12*nrb rows) from a waveform made by lteOFDMModulate (whole slots).

    Example: lteOFDMDemodulate(lteOFDMModulate(ones((72, 14)), 'normal'), 6, 'normal')
    """
    info = lteOFDMInfo(nrb, cp, nfft)
    w = number(waveform, "waveform")
    one = w.ndim == 1
    w = w.reshape(-1, 1) if one else w
    slot = int(info["SymbolLengths"].sum())
    slots = w.shape[0] // slot
    if slots < 1:
        raise ValueError("waveform is shorter than one slot")
    cps = list(info["CyclicPrefixLengths"]) * slots
    grid = _demodulate(w, 12 * int(nrb), info["Nfft"], cps, True)
    return grid[:, :, 0] if one else grid


_TDD = {0: "DSUUUDSUUU", 1: "DSUUDDSUUD", 2: "DSUDDDSUDD", 3: "DSUUUDDDDD", 4: "DSUUDDDDDD", 5: "DSUDDDDDDD",
        6: "DSUUUDSUUD"}
_SPECIAL = [(3, 10, 1), (9, 4, 1), (10, 3, 1), (11, 2, 1), (12, 1, 1), (3, 9, 2), (9, 3, 2), (10, 2, 2), (11, 1, 2)]


# ---------------------------------------------------------------- scrambling sequences and synchronisation signals

def _check_ids(nid, rnti):
    n = _int(nid, "nid", 0, 1023)
    r = _int(rnti, "rnti", 0, 65535)
    return n, r


def nrPDSCHPRBS(nid, rnti, n):
    """Scrambling sequence of the downlink shared channel: Gold sequence with seed rnti*2^15 + nid; n is a length or [start length].

    Example: nrPDSCHPRBS(1, 17, 12)
    """
    i, r = _check_ids(nid, rnti)
    return nrPRBS(r * 2 ** 15 + i, n)


def nrPUSCHPRBS(nid, rnti, n):
    """Scrambling sequence of the uplink shared channel: Gold sequence with seed rnti*2^15 + nid.

    Example: nrPUSCHPRBS(1, 17, 12)
    """
    i, r = _check_ids(nid, rnti)
    return nrPRBS(r * 2 ** 15 + i, n)


def nrPUSCHScramble(bits, nid, rnti):
    """Scramble uplink shared channel bits by modulo-2 addition of the uplink shared channel Gold sequence (seed rnti*2^15 + nid).

    Example: nrPUSCHScramble([1, 0, 1, 1, 0, 0, 1, 0], 1, 17)
    """
    b = np.asarray(bits)
    if b.dtype.kind not in "biuf" or not np.all(np.isin(b, (0, 1))):
        raise ValueError("bits must contain only 0 and 1")
    seq = nrPUSCHPRBS(nid, rnti, int(b.size)).reshape(b.shape)
    return b.astype(np.int64) ^ seq


def nrPUSCHDescramble(softbits, nid, rnti):
    """Undo the scrambling of soft values (log-likelihood ratios): each value is negated where the sequence is one.

    Example: nrPUSCHDescramble([2.0, -1.0, 0.5, 3.0], 1, 17)
    """
    x = real(softbits, "softbits")
    seq = nrPUSCHPRBS(nid, rnti, int(x.size)).reshape(x.shape)
    return x * (1 - 2 * seq)


def ltePSS(ncellid):
    """Primary synchronisation signal (62 complex values) of an LTE cell: Zadoff-Chu with root 25, 29 or 34 for NID2 = 0..2.

    Example: ltePSS(10)
    """
    cid = _int(ncellid, "ncellid", 0, 503)
    u = (25, 29, 34)[cid % 3]
    n = np.arange(31)
    return np.concatenate((np.exp(-1j * np.pi * u * n * (n + 1) / 63), np.exp(-1j * np.pi * u * (n + 1) * (n + 2) / 63)))


def _msq(taps):
    x = [0, 0, 0, 0, 1]
    for i in range(26):
        x.append(sum(x[i + t] for t in taps) % 2)
    return 1 - 2 * np.array(x)


def lteSSS(ncellid, nsubframe=0):
    """Secondary synchronisation signal (62 values of +1/-1) of an LTE cell in subframe 0 or 5.

    Built from m-sequences shifted by m0 and m1, which follow from the cell group NID1 = ncellid // 3.

    Example: lteSSS(10, 0)
    """
    cid = _int(ncellid, "ncellid", 0, 503)
    sf = _int(nsubframe, "nsubframe", 0, 9)
    if sf not in (0, 5):
        raise ValueError("nsubframe must be 0 or 5")
    n1, n2 = cid // 3, cid % 3
    qp = n1 // 30
    q = (n1 + qp * (qp + 1) // 2) // 30
    mp = n1 + q * (q + 1) // 2
    m0 = mp % 31
    m1 = (m0 + mp // 31 + 1) % 31
    s, c, z = _msq((2, 0)), _msq((3, 0)), _msq((4, 2, 1, 0))
    n = np.arange(31)
    s0, s1 = s[(n + m0) % 31], s[(n + m1) % 31]
    c0, c1 = c[(n + n2) % 31], c[(n + n2 + 3) % 31]
    z0, z1 = z[(n + m0 % 8) % 31], z[(n + m1 % 8) % 31]
    d = np.zeros(62, dtype=np.int64)
    if sf == 0:
        d[0::2], d[1::2] = s0 * c0, s1 * c1 * z0
    else:
        d[0::2], d[1::2] = s1 * c0, s0 * c1 * z1
    return d


def lteCFI(cfi):
    """32-bit codeword that carries the control format indicator 1, 2 or 3 (repeating patterns 011, 101, 110).

    Example: lteCFI(2)
    """
    v = _int(cfi, "cfi", 1, 3)
    pat = [[0, 1, 1], [1, 0, 1], [1, 1, 0]][v - 1]
    return np.array((pat * 11)[:32], dtype=np.int64)


def lteCFIDecode(softbits):
    """Most likely control format indicator (1, 2 or 3) from 32 log-likelihood ratios (positive means bit 0).

    Example: lteCFIDecode(1 - 2 * lteCFI(3))
    """
    x = real(softbits, "softbits").reshape(-1)
    if x.size != 32:
        raise ValueError("softbits must have 32 entries")
    scores = [float(np.sum(x * (1 - 2 * lteCFI(v)))) for v in (1, 2, 3)]
    return int(np.argmax(scores)) + 1


def nrPBCHDMRS(ncellid, ibar_ssb):
    """PBCH demodulation reference sequence: 144 QPSK symbols for cell identity and SS/PBCH block index (mod 4 or 8).

    Seed: 2^11 (ibar+1)(ncellid//4 + 1) + 2^6 (ibar+1) + (ncellid mod 4).

    Example: nrPBCHDMRS(17, 2)
    """
    cid = _int(ncellid, "ncellid", 0, 1007)
    ib = _int(ibar_ssb, "ibar_ssb", 0, 7)
    cinit = 2 ** 11 * (ib + 1) * (cid // 4 + 1) + 2 ** 6 * (ib + 1) + cid % 4
    c = nrPRBS(cinit, 288)
    return ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / math.sqrt(2)


# ---------------------------------------------------------------- path loss

def nrPathLoss(scenario, freq, distance2d, hbs, hut, los=True):
    """Large-scale path loss in dB for the street-canyon, urban-macro and indoor-office scenarios ('UMi', 'UMa', 'InH').

    freq in hertz, distance2d in metres (scalar or vector), antenna heights hbs and hut in metres. The NLOS value is
    the larger of the LOS and NLOS formulas. LOS breakpoints use an effective environment height of 1 m.

    Example: nrPathLoss('UMa', 3.5e9, [50, 200], 25, 1.5, False)
    """
    key = str(scenario)
    if key not in ("UMi", "UMa", "InH"):
        raise ValueError("scenario must be 'UMi', 'UMa' or 'InH'")
    fc = scalar(positive(freq, "freq"), "freq")
    d2 = positive(distance2d, "distance2d")
    hb, hu = scalar(positive(hbs, "hbs"), "hbs"), scalar(positive(hut, "hut"), "hut")
    f = fc / 1e9
    d3 = np.sqrt(d2 ** 2 + (hb - hu) ** 2)
    lg, lf = np.log10(d3), 20 * math.log10(f)
    if key == "InH":
        los_pl = 32.4 + 17.3 * lg + lf
        nlos = 38.3 * lg + 17.30 + 24.9 * math.log10(f)
    else:
        bp = 4 * max(hb - 1.0, 0.0) * max(hu - 1.0, 0.0) * fc / 299792458.0
        if bp <= 0:
            raise ValueError("Antenna heights must exceed the 1 m effective environment height")
        a, b = (28.0, 22.0) if key == "UMa" else (32.4, 21.0)
        c = 9.0 if key == "UMa" else 9.5
        pl1 = a + b * lg + lf
        pl2 = a + 40 * lg + lf - c * math.log10(bp ** 2 + (hb - hu) ** 2)
        los_pl = np.where(d2 <= bp, pl1, pl2)
        if key == "UMa":
            nlos = 13.54 + 39.08 * lg + lf - 0.6 * (hu - 1.5)
        else:
            nlos = 35.3 * lg + 22.4 + 21.3 * math.log10(f) - 0.3 * (hu - 1.5)
    return ret(los_pl if los else np.maximum(los_pl, nlos))


def numeric_cell_m34_groups():
    return {
        "5G NR parameters and tables (M34)": (nrTBS, nrPDSCHMCSTables, nrCQITables, nrPathLoss),
        "5G NR OFDM and sequences (M34)": (nrOFDMInfo, nrOFDMModulate, nrOFDMDemodulate, nrPDSCHPRBS,
                                           nrPUSCHScramble, nrPUSCHDescramble, nrPBCHDMRS),
        "LTE parameters and signals (M34)": (lteMCS, lteOFDMInfo, lteOFDMModulate, lteOFDMDemodulate, ltePSS, lteSSS,
                                             lteCFI, lteCFIDecode),
    }
