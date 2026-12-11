"""Array-based orthogonal frequency division multiplexing."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_single, _numeric, _vector


def _ofdm_grid(nfft, nullidx, pilotidx, factor):
    count = _integer(nfft, 8, "FFT length")
    factor = _real_scalar(factor, "OversamplingFactor")
    if factor < 1:
        raise ValueError("OversamplingFactor must be at least 1")
    padded = _scaled_samples(count, factor, "FFT length")

    reserved = np.zeros(count, dtype=bool)
    for label, value in (("nullidx", nullidx), ("pilotidx", pilotidx)):
        indices = [] if value is None else _vector(value, label, allow_empty=True).ravel()
        if np.iscomplexobj(indices):
            raise ValueError(f"{label} must contain real subcarrier indices")
        selected = [_integer(i, 1, label) - 1 for i in indices]
        if any(i >= count for i in selected) or len(set(selected)) != len(selected) or reserved[selected].any():
            raise ValueError("Null and pilot indices must be distinct and in [1, nfft]")
        reserved[selected] = True
    data = np.flatnonzero(~reserved)
    if not data.size:
        raise ValueError("At least one data subcarrier is required")

    # The original grid is centered at DC, even when padding changes parity.
    pad_left = padded // 2 - count // 2
    return count, padded, data, np.array(selected, dtype=np.intp), pad_left, factor


def _scaled_samples(samples, factor, label):
    result = samples * factor
    if not np.isfinite(result) or result >= np.iinfo(np.intp).max:
        raise ValueError(f"Scaled {label} is too large")
    rounded = round(result)
    if abs(result - rounded) > min(1e-6, 4 * abs(np.spacing(result))):
        raise ValueError(f"{label} multiplied by OversamplingFactor must be an integer")
    return rounded


def _prefix_lengths(cplen, nfft, factor):
    values = _vector(cplen, "Cyclic prefix lengths").ravel()
    prefixes = [_integer(v, 0, "Cyclic prefix length") for v in values]
    if len(prefixes) == 1 and prefixes[0] > nfft:
        raise ValueError("A scalar cyclic prefix length must be at most nfft")
    return [_scaled_samples(v, factor, "cyclic prefix length") for v in prefixes]


def _grid_array(values, label):
    array = _numeric(values, label)
    if array.ndim not in (1, 2, 3) or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a finite array of subcarriers, symbols and streams")
    dimensions = array.shape + (1,) * (3 - array.ndim)
    return array.reshape(dimensions)


def ofdmmod(X, nfft, cplen, nullidx=None, pilotidx=None, pilots=None, *, OversamplingFactor=1):
    """Modulate a centered OFDM subcarrier grid into samples by stream.

    X has data subcarriers on rows, symbols on columns, and optional
    streams along the third dimension. Supply a cyclic prefix length in
    samples, or a vector of lengths matching the symbol count. Null and
    pilot subcarrier locations are distinct 1-based indices. Pilot data
    must match the pilot, symbol, and stream counts. Oversampling inserts
    zero frequency bins while retaining the original signal amplitude.

    Example: y = ofdmmod([1, 1, 1, 1, 1, 1, 1], 8, 2, [5])
    """
    from scipy.fft import ifft, ifftshift

    count, padded, data_bins, pilot_bins, pad_left, factor = _ofdm_grid(
        nfft, nullidx, pilotidx, OversamplingFactor)
    symbols = _grid_array(X, "Data symbols")
    if symbols.shape[0] != data_bins.size:
        raise ValueError("Data rows must equal nfft minus the count of null and pilot subcarriers")
    symbol_count, streams = symbols.shape[1:]
    prefixes = _prefix_lengths(cplen, count, factor)
    if len(prefixes) == 1:
        prefixes *= symbol_count
    if len(prefixes) != symbol_count:
        raise ValueError("Cyclic prefix lengths must match the number of OFDM symbols")

    pilot_values = None
    if pilot_bins.size:
        pilot_values = _grid_array(pilots, "Pilot symbols")
        if pilot_values.shape != (pilot_bins.size, symbol_count, streams):
            raise ValueError("Pilot data must match the pilot, symbol, and stream counts")
    elif pilots is not None and np.size(pilots):
        raise ValueError("Supply pilot indices with pilot symbols")

    dtype = np.complex64 if _is_single(symbols) else np.complex128
    grid = np.zeros((padded, symbol_count, streams), dtype=dtype)
    grid[data_bins + pad_left] = symbols
    if pilot_values is not None:
        grid[pilot_bins + pad_left] = pilot_values
    signal = ifft(ifftshift(grid, axes=0), axis=0) * factor
    if len(set(prefixes)) == 1:
        samples = np.arange(-prefixes[0], padded) % padded
        return signal[samples].reshape(-1, streams, order="F")
    return np.concatenate([signal[np.arange(-prefix, padded) % padded, symbol]
                           for symbol, prefix in enumerate(prefixes)], axis=0)


def ofdmdemod(X, nfft, cplen, symOffset=None, nullidx=None, pilotidx=None, *,
             OversamplingFactor=1, return_pilots=False):
    """Recover OFDM data and optional pilots from a time-domain waveform.

    Samples run down rows and streams run across columns. Use the FFT
    length, cyclic prefix lengths, bins and oversampling from ofdmmod.
    The optional symOffset selects the FFT start within each cyclic
    prefix with phase compensation relative to its end. Supply pilotidx
    to return (data, pilots), or set return_pilots=True for an empty
    pilot array when no pilots were transmitted.

    Example: x = ofdmdemod(ofdmmod(ones(8, 1), 8, 2), 8, 2)
    """
    from scipy.fft import fft, fftshift

    count, padded, data_bins, pilot_bins, pad_left, factor = _ofdm_grid(
        nfft, nullidx, pilotidx, OversamplingFactor)
    waveform = _numeric(X, "OFDM waveform")
    if waveform.ndim not in (1, 2) or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Supply a finite OFDM waveform with samples down rows")
    waveform = waveform.reshape(len(waveform), -1)
    prefixes = _prefix_lengths(cplen, count, factor)
    if len(prefixes) == 1:
        length = padded + prefixes[0]
        symbols, remaining = divmod(len(waveform), length)
        if remaining or symbols == 0:
            raise ValueError("Waveform must contain a whole number of OFDM symbols")
        prefixes *= symbols
    else:
        symbols = len(prefixes)
        if len(waveform) != symbols * padded + sum(prefixes):
            raise ValueError("Waveform length does not match the cyclic prefix lengths")
    if symOffset is None or np.size(symOffset) == 0:
        offsets = prefixes
    else:
        values = _vector(symOffset, "Symbol offsets").ravel()
        offsets = [_scaled_samples(_real_scalar(v, "Symbol offset"), factor, "symbol offset") for v in values]
        if len(offsets) == 1:
            offsets *= symbols
        if len(offsets) != symbols or any(not 0 <= offset <= prefix
                                          for offset, prefix in zip(offsets, prefixes)):
            raise ValueError("Symbol offsets must be within their cyclic prefixes")

    frequency_dtype = _arithmetic_dtype(_is_single(waveform), 1j)
    streams = waveform.shape[1]
    frames = np.empty((padded, symbols, streams), dtype=frequency_dtype)
    cursor = 0
    for symbol, (prefix, offset) in enumerate(zip(prefixes, offsets)):
        segment = waveform[cursor + offset:cursor + offset + padded]
        frames[:, symbol] = np.roll(segment, offset - prefix, axis=0)
        cursor += padded + prefix
    grid = fftshift(fft(frames, axis=0), axes=0) / factor
    if streams == 1:
        grid = grid[:, :, 0]
    data = grid[data_bins + pad_left]
    if pilot_bins.size or return_pilots:
        return data, grid[pilot_bins + pad_left]
    return data
