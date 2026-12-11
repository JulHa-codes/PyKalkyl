"""Digital modulation and hard-decision demodulation."""

from math import pi, sqrt, tau

import numpy as np

from .catalog import _integer


def _qam_parameters(M, symbol_order, unit_average_power, single):
    order = _integer(M[()] if isinstance(M, np.ndarray) and M.ndim == 0 else M,
                     4, "Modulation order M")
    bits = order.bit_length() - 1
    if order != 1 << bits or bits % 2:
        raise ValueError("Modulation order M must be a power of four")
    # All possible hard decisions must be representable as exact integers.
    maximum_bits = 24 if single else 52
    if bits > maximum_bits:
        raise ValueError(f"Modulation order M must be at most 2**{maximum_bits} for this precision")
    if not isinstance(symbol_order, str) or symbol_order not in ("gray", "bin"):
        raise ValueError("Symbol order must be 'gray' or 'bin'")

    unit_power = np.asarray(unit_average_power)
    if unit_power.ndim or unit_power.dtype.kind not in "buif" or unit_power.item() not in (0, 1):
        raise ValueError("unit_average_power must be a logical or numeric 0 or 1")
    per_axis_bits = bits // 2
    side = 1 << per_axis_bits
    scale = sqrt(2 * (order - 1) / 3) if unit_power else 1.0
    return order, per_axis_bits, side, scale


def _gray_to_binary(labels, bits):
    shift = 1
    while shift < bits:
        labels ^= labels >> shift
        shift *= 2
    return labels


def qammod(x, M, symbol_order="gray", *, unit_average_power=False):
    """Modulate integer symbols on a square M-QAM constellation.

    M is a power of four starting at 4. Symbols in [0, M) can be scalar
    or array-valued. Use 'gray' or 'bin' ordering. Constellation spacing
    is 2 by default. Set unit_average_power=True to normalize the mean
    energy over the entire constellation to 1. Float32 inputs return
    complex64 and other supported inputs return complex128. The maximum
    M is 2**24 for single or 2**52 for double precision.

    Example: qammod([0, 1, 2, 3], 4)
    """
    symbols = np.asarray(x)
    single = symbols.dtype == np.float32
    order, bits, side, scale = _qam_parameters(M, symbol_order, unit_average_power, single)
    if symbols.dtype.kind not in "iuf" or not np.all((symbols >= 0) & (symbols < np.int64(order))):
        raise ValueError("QAM symbols must be integers from 0 through M - 1")
    if symbols.dtype.kind == "f" and np.any(symbols != np.trunc(symbols)):
        raise ValueError("QAM symbols must be integers from 0 through M - 1")

    labels = symbols.astype(np.int64, copy=False)
    column = labels >> bits
    row = labels & (side - 1)
    if symbol_order == "gray":
        column = _gray_to_binary(column, bits)
        row = _gray_to_binary(row, bits)
    result = np.empty(symbols.shape, dtype=np.complex64 if single else np.complex128)
    result.real = (2 * column - (side - 1)) / scale
    result.imag = ((side - 1) - 2 * row) / scale
    return result[()] if symbols.ndim == 0 else result


def _axis_index(values, side, scale):
    # Clip before quantization so samples outside the grid choose an edge
    # point and even the largest finite inputs cannot overflow.
    extent = np.float64((side - 1) / scale)
    clipped = np.clip(values, -extent, extent)
    bins = np.floor_divide(clipped, 2 / scale).astype(np.int64)
    if scale != 1.0:
        # Division by a rounded normalized step can shift a boundary by
        # an ULP. Recompute the neighboring thresholds from their unscaled
        # coordinates, just as qammod computes the constellation points.
        lower = (2 * bins) / scale
        upper = (2 * (bins + 1)) / scale
        bins += clipped >= upper
        bins -= clipped < lower
    return bins + side // 2


def qamdemod(y, M, symbol_order="gray", *, unit_average_power=False):
    """Return the nearest square M-QAM symbol for each finite sample.

    Match M, symbol_order and unit_average_power to the modulator. Hard
    decisions preserve the input shape and return integer-valued floats
    in the corresponding single or double precision. A tie at a grid
    decision boundary selects the right or lower point on that axis.
    The maximum M is 2**24 for single or 2**52 for double precision.

    Example: qamdemod([-0.9 + 1.1j, 1.2 - 0.8j], 4)
    """
    signal = np.asarray(y)
    single = signal.dtype in (np.float32, np.complex64)
    _, bits, side, scale = _qam_parameters(M, symbol_order, unit_average_power, single)
    if signal.dtype.kind not in "iufc" or not np.all(np.isfinite(signal)):
        raise ValueError("QAM samples must be finite numeric values")

    column = _axis_index(signal.real, side, scale)
    row = _axis_index(-signal.imag, side, scale)
    if symbol_order == "gray":
        column ^= column >> 1
        row ^= row >> 1
    labels = (column << bits) | row
    return labels.astype(np.float32 if single else np.float64, copy=False)


def _genqam_constellation(const):
    points = np.asarray(const)
    vector = points.ndim == 1 or (points.ndim == 2 and 1 in points.shape)
    if not vector or not points.size or points.dtype.kind not in "iufc":
        raise ValueError("QAM constellation must be a nonempty vector of finite numeric points")
    single = points.dtype in (np.float32, np.complex64)
    with np.errstate(over="ignore"):
        points = points.reshape(-1).astype(np.complex64 if single else np.complex128, copy=False)
    if not np.all(np.isfinite(points)):
        raise ValueError("QAM constellation must be a nonempty vector of finite numeric points")
    return points


def genqammod(x, const):
    """Map zero-based integer symbols to points in a custom QAM constellation.

    The finite constellation may be a flat, row, or column vector of any
    nonzero length. Scalar through 4-D input keeps its shape. Output is
    complex64 for a float32 or complex64 constellation, complex128 otherwise.

    Example: genqammod([2, 0], [-2+1j, 1-2j, 3+0.5j])
    """
    points = _genqam_constellation(const)
    symbols = np.asarray(x)
    if symbols.ndim > 4:
        raise ValueError("General QAM symbols must have at most four dimensions")
    message = "General QAM symbols must be integers from 0 through M - 1"
    if symbols.dtype.kind not in "iuf":
        raise ValueError(message)
    # An untyped Python bound would round to the symbol dtype, e.g. 2049
    # would become 2048 for float16 and exclude the last valid label.
    upper = np.intp(points.size) if symbols.dtype.kind == "f" else points.size
    if not np.all((symbols >= 0) & (symbols < upper)):
        raise ValueError(message)
    if symbols.dtype.kind == "f" and np.any(symbols != np.trunc(symbols)):
        raise ValueError(message)
    return points[symbols.astype(np.intp, copy=False)]


_GENQAM_MAX_DISTANCE_CELLS = 64 * 1024
_GENQAM_POINT_TILE = 256


def _genqam_nearest(samples, points, real_work, imag_work, scale=1.0):
    rows = np.arange(samples.size)
    best = np.full(samples.size, np.inf)
    labels = np.zeros(samples.size, dtype=np.intp)
    width = real_work.shape[1]
    for start in range(0, points.size, width):
        tile = points[start:start + width]
        if scale != 1.0:
            tile = tile * scale
        real = real_work[:samples.size, :tile.size]
        imag = imag_work[:samples.size, :tile.size]
        np.subtract(samples.real[:, None], tile.real, out=real)
        np.subtract(samples.imag[:, None], tile.imag, out=imag)
        np.hypot(real, imag, out=real)
        candidate = np.argmin(real, axis=1)
        distance = real[rows, candidate]
        # Strict comparison preserves the first label across distance tiles.
        closer = distance < best
        best[closer] = distance[closer]
        labels[closer] = start + candidate[closer]
    return labels, best


def genqamdemod(y, const):
    """Return hard decisions for finite samples of a custom QAM constellation.

    Choose the closest point in Euclidean distance, with the first point
    winning a computed tie. Scalar through 4-D input keeps its shape.
    Labels are zero-based and returned as float32 for float32/complex64
    samples, or float64 otherwise. Only integer hard decisions are supported.

    Example: genqamdemod([2.9+0.4j, -2.1+1j], [-2+1j, 1-2j, 3+0.5j])
    """
    points = _genqam_constellation(const).astype(np.complex128, copy=False)
    signal = np.asarray(y)
    if signal.ndim > 4:
        raise ValueError("General QAM samples must have at most four dimensions")
    if signal.dtype.kind not in "iufc":
        raise ValueError("General QAM samples must be finite numeric values")
    single = signal.dtype in (np.float32, np.complex64)
    if single and points.size > (1 << 24) + 1:
        raise ValueError("Constellation labels must be exactly representable in the output precision")
    result = np.empty(signal.shape, dtype=np.float32 if single else np.float64)
    if signal.size:
        width = min(_GENQAM_POINT_TILE, points.size)
        height = min(4096, _GENQAM_MAX_DISTANCE_CELLS // width, signal.size)
        real_work = np.empty((height, width))
        imag_work = np.empty_like(real_work)
        # Buffer bounded slices even for strided input; never flatten
        # a whole view or allocate a signal-by-constellation distance matrix.
        with np.nditer([signal, result], flags=["buffered", "external_loop"],
                       op_flags=[["readonly"], ["writeonly"]], order="C", buffersize=height) as blocks:
            with np.errstate(over="ignore"):
                for source, destination in blocks:
                    samples = source.astype(np.complex128, copy=False)
                    if not np.all(np.isfinite(samples)):
                        raise ValueError("General QAM samples must be finite numeric values")
                    labels, distances = _genqam_nearest(samples, points, real_work, imag_work)
                    overflow = np.isinf(distances)
                    if np.any(overflow):
                        # These rows have no representable unscaled distance.
                        # Scaling both components by 1/4 puts all pairs in range.
                        labels[overflow], _ = _genqam_nearest(
                            samples[overflow] * 0.25, points, real_work, imag_work, scale=0.25)
                    destination[:] = labels
    return result[()] if signal.ndim == 0 else result


def _psk_parameters(M, phase_offset, symbol_order, single=False):
    if isinstance(M, np.ndarray) and M.ndim == 0:
        M = M[()]
    order = _integer(M, 2, "Modulation order M")
    maximum_bits = 24 if single else 49
    if order > 1 << maximum_bits:
        raise ValueError(f"Modulation order M must be at most 2**{maximum_bits} for this precision")
    if not isinstance(symbol_order, str) or symbol_order not in ("gray", "bin"):
        raise ValueError("Symbol order must be 'gray' or 'bin'")
    if symbol_order == "gray" and order & (order - 1):
        raise ValueError("Modulation order M must be a power of two for Gray ordering")

    phase = np.asarray(phase_offset)
    if phase.ndim or phase.dtype.kind not in "iuf" or not np.isfinite(phase):
        raise ValueError("Phase offset must be a finite real scalar in radians")
    if abs(phase.item()) > pi:
        # Keep the rotation of very large offsets without reducing them by
        # an approximate floating-point multiple of 2π.
        phase = phase.astype(np.result_type(phase.dtype, np.float64), copy=False)
        phase = np.arctan2(np.sin(phase), np.cos(phase))
    return order, float(phase)


def pskmod(x, M, phase_offset=0, symbol_order="gray"):
    """Modulate integer symbols on the unit circle and return complex128.

    Scalar, vector and matrix inputs keep their shape. Symbols must be in
    [0, M), with 2 <= M <= 2**49. Gray ordering requires a power-of-two
    M. Binary ordering ('bin') accepts any M in range. Both orderings start
    with symbol 0 at phase_offset radians and progress counterclockwise.

    Example: pskmod([0, 1, 3, 2], 4, 0.7853981633974483)
    """
    order, phase = _psk_parameters(M, phase_offset, symbol_order)
    symbols = np.asarray(x)
    if symbols.ndim > 2:
        raise ValueError("PSK symbols must be a scalar, vector, or matrix")
    if symbols.dtype.kind not in "iuf" or not np.all((symbols >= 0) & (symbols < np.int64(order))):
        raise ValueError("PSK symbols must be integers from 0 through M - 1")
    if symbols.dtype.kind == "f" and np.any(symbols != np.trunc(symbols)):
        raise ValueError("PSK symbols must be integers from 0 through M - 1")

    gray = symbol_order == "gray"
    indices = symbols.astype(np.int64, copy=gray)
    if gray:
        indices = _gray_to_binary(indices, order.bit_length() - 1)
    angles = indices * (tau / order) + phase
    return np.exp(1j * angles)


def pskdemod(y, M, phase_offset=0, symbol_order="gray"):
    """Return the nearest M-PSK symbol for each finite sample.

    Match M, phase_offset in radians, and 'gray' or 'bin' to the modulator.
    M can be at most 2**24 for float32 and complex64 input, or 2**49
    otherwise. Hard decisions keep the input shape and return integer-valued
    floats in the corresponding single or double precision. A computed
    angular tie selects the counterclockwise point. Zero maps to symbol 0.

    Example: pskdemod([1 + 1j, -1 + 1j], 4, 0.7853981633974483)
    """
    signal = np.asarray(y)
    single = signal.dtype in (np.float32, np.complex64)
    order, phase = _psk_parameters(M, phase_offset, symbol_order, single)
    if signal.ndim > 2:
        raise ValueError("PSK samples must be a scalar, vector, or matrix")
    if signal.dtype.kind not in "iufc" or not np.all(np.isfinite(signal)):
        raise ValueError("PSK samples must be finite numeric values")

    angle_dtype = np.result_type(signal.real.dtype, np.float64)
    angles = np.arctan2(signal.imag, signal.real, dtype=angle_dtype) - phase
    indices = _psk_decisions(angles, order, symbol_order)
    labels = np.where(signal == 0, 0, indices)
    result = labels.astype(np.float32 if single else np.float64, copy=False)
    return result[()] if signal.ndim == 0 else result


def _psk_decisions(angles, order, symbol_order):
    step = tau / order
    lower = np.floor(angles / step)
    # Compare to the boundary before rounding, so a value just below a
    # half-sector does not round up when 0.5 is added to the scaled angle.
    lower += angles >= (lower + 0.5) * step
    indices = lower.astype(np.int64) % order
    if symbol_order == "gray":
        indices ^= indices >> 1
    return indices


def _dpsk_parameters(M, phase_offset, symbol_order):
    if np.asarray(phase_offset).size == 0:
        phase_offset = 0
    order, phase = _psk_parameters(M, phase_offset, symbol_order)
    if order & (order - 1):
        raise ValueError("Modulation order M must be a power of two")
    return order, phase


def _time_channels(values):
    # Time is on axis 0. A row vector is one channel, like a column vector.
    return values.T if values.ndim == 2 and values.shape[0] == 1 else np.atleast_1d(values)


def dpskmod(x, M, phase_offset=0, symbol_order="bin"):
    """Modulate integer symbols as differential phase shifts on the unit circle.

    M is a power of two from 2 through 2**49. The increment for a symbol
    includes phase_offset in radians (empty means zero). Use 'bin' (default)
    or 'gray' label ordering. Each vector or matrix column starts at zero
    phase on every call. Scalar, vector and matrix inputs keep their shape.
    The output is complex128.

    Example: dpskmod([0, 1, 2, 3], 4)
    """
    order, phase = _dpsk_parameters(M, phase_offset, symbol_order)
    symbols = np.asarray(x)
    if symbols.ndim > 2:
        raise ValueError("DPSK symbols must be a scalar, vector, or matrix")
    message = "DPSK symbols must be integers from 0 through M - 1"
    if symbols.dtype.kind not in "iuf" or not np.all((symbols >= 0) & (symbols < np.int64(order))):
        raise ValueError(message)
    if symbols.dtype.kind == "f" and np.any(symbols != np.trunc(symbols)):
        raise ValueError(message)

    gray = symbol_order == "gray"
    indices = _time_channels(symbols).astype(np.int64, copy=gray)
    bits = order.bit_length() - 1
    if gray:
        indices = _gray_to_binary(indices, bits)

    # Store one turn in 2**64 units. Unsigned arithmetic wraps each channel's
    # cumulative phase, keeping the angular resolution independent of length.
    turn = 1 << 64
    cumulative = np.cumsum(indices, axis=0, dtype=np.uint64)
    cumulative <<= 64 - bits
    if phase:
        offset = np.uint64(round(phase / tau * turn) % turn)
        ramp = np.arange(1, cumulative.shape[0] + 1, dtype=np.uint64) * offset
        cumulative += ramp[:, None] if cumulative.ndim == 2 else ramp
    angles = cumulative.view(np.int64) * (tau / turn)
    result = np.exp(1j * angles).reshape(symbols.shape)
    return result[()] if symbols.ndim == 0 else result


def dpskdemod(y, M, phase_offset=0, symbol_order="bin"):
    """Demodulate successive phase differences into M-DPSK hard decisions.

    Each vector or matrix column starts with a unit reference at zero phase.
    Match M, the per-symbol phase_offset in radians (empty means zero) and
    'bin' or 'gray' to the modulator. A constant channel rotation can change
    the first decision in each channel. A computed angular tie selects the
    counterclockwise point. A zero sample makes any affected decision 0.
    Output retains the input shape and uses float64 labels.

    Example: dpskdemod([1, 1j, -1j, -1], 4)
    """
    order, phase = _dpsk_parameters(M, phase_offset, symbol_order)
    signal = np.asarray(y)
    if signal.ndim > 2:
        raise ValueError("DPSK samples must be a scalar, vector, or matrix")
    if signal.dtype.kind not in "iufc" or not np.all(np.isfinite(signal)):
        raise ValueError("DPSK samples must be finite numeric values")

    channels = _time_channels(signal)
    angle_dtype = np.result_type(channels.real.dtype, np.float64)
    # Subtract phases so very large or very small finite magnitudes never
    # overflow or underflow an intermediate conjugate product.
    angles = np.arctan2(channels.imag, channels.real, dtype=angle_dtype)
    differences = angles.copy()
    np.subtract(angles[1:], angles[:-1], out=differences[1:])
    differences -= phase
    labels = _psk_decisions(differences, order, symbol_order)
    zero = channels == 0
    zero[1:] |= zero[:-1]
    labels[zero] = 0
    result = labels.astype(np.float64).reshape(signal.shape)
    return result[()] if signal.ndim == 0 else result


def _pam_parameters(M, phase_offset, symbol_order, single):
    if isinstance(M, np.ndarray) and M.ndim == 0:
        M = M[()]
    order = _integer(M, 2, "Modulation order M")
    bits = order.bit_length() - 1
    if order != 1 << bits:
        raise ValueError("Modulation order M must be a power of two")
    # Leave room for rounding during both rotation and projection at the
    # largest amplitude so a noiseless sample stays within its decision bin.
    maximum_bits = 24 if single else 50
    if bits > maximum_bits:
        raise ValueError(f"Modulation order M must be at most 2**{maximum_bits} for this precision")
    if not isinstance(symbol_order, str) or symbol_order not in ("bin", "gray"):
        raise ValueError("Symbol order must be 'bin' or 'gray'")

    phase = np.asarray(phase_offset)
    if phase.size == 0:
        phase = np.asarray(0.0)
    if phase.ndim or phase.dtype.kind not in "iuf" or not np.isfinite(phase):
        raise ValueError("Phase offset must be empty or a finite real scalar in radians")
    phase = phase.astype(np.result_type(phase.dtype, np.float64), copy=False)
    return order, bits, float(np.cos(phase)), float(np.sin(phase))


def pammod(x, M, phase_offset=0, symbol_order="bin"):
    """Modulate integer symbols on a line with spacing 2 and a phase offset in radians.

    Use scalar, vector, or matrix symbols in [0, M) and 'bin' (default) or
    'gray' ordering. M must be a power of two from 2 through 2**24 for
    float32 input or 2**50 otherwise. An empty phase offset uses zero.
    Output preserves input shape and is complex64 for float32 or complex128 otherwise.

    Example: pammod([0, 1, 3, 2], 4, [], 'gray')
    """
    symbols = np.asarray(x)
    single = symbols.dtype == np.float32
    order, bits, cosine, sine = _pam_parameters(M, phase_offset, symbol_order, single)
    if symbols.ndim > 2:
        raise ValueError("PAM symbols must be a scalar, vector, or matrix")
    if symbols.dtype.kind not in "iuf" or not np.all((symbols >= 0) & (symbols < np.int64(order))):
        raise ValueError("PAM symbols must be integers from 0 through M - 1")
    if symbols.dtype.kind == "f" and np.any(symbols != np.trunc(symbols)):
        raise ValueError("PAM symbols must be integers from 0 through M - 1")

    gray = symbol_order == "gray"
    indices = symbols.astype(np.int64, copy=gray)
    if gray:
        indices = _gray_to_binary(indices, bits)
    levels = 2 * indices - (order - 1)
    result = np.empty(symbols.shape, dtype=np.complex64 if single else np.complex128)
    result.real = levels * cosine
    result.imag = levels * sine
    return result[()] if symbols.ndim == 0 else result


def pamdemod(y, M, phase_offset=0, symbol_order="bin"):
    """Return the nearest M-PAM symbol for each finite real or complex sample.

    Match M, the phase offset in radians (empty means zero), and 'bin' or
    'gray' to the modulator. A tie on the projected constellation axis
    selects the greater amplitude. Hard decisions are integer-valued
    floats and retain input shape. The maximum M is 2**24 for float32
    and complex64 input or 2**50 otherwise.

    Example: pamdemod([-3.1, -1, 1.2, 3.1], 4, [], 'gray')
    """
    signal = np.asarray(y)
    single = signal.dtype in (np.float32, np.complex64)
    order, _, cosine, sine = _pam_parameters(M, phase_offset, symbol_order, single)
    if signal.ndim > 2:
        raise ValueError("PAM samples must be a scalar, vector, or matrix")
    if signal.dtype.kind not in "iufc" or not np.all(np.isfinite(signal)):
        raise ValueError("PAM samples must be finite numeric values")

    projected = signal.real
    if cosine != 1 or sine != 0:
        dtype = np.result_type(signal.real.dtype, np.float64)
        # Finite components can overflow only when added with the same sign.
        # _axis_index clips the resulting infinity to the corresponding edge.
        with np.errstate(over="ignore"):
            projected = np.multiply(signal.real, cosine, dtype=dtype)
            projected += np.multiply(signal.imag, sine, dtype=dtype)
    indices = _axis_index(projected, order, 1.0)
    if symbol_order == "gray":
        indices ^= indices >> 1
    result = indices.astype(np.float32 if single else np.float64, copy=False)
    return result[()] if signal.ndim == 0 else result


def _fsk_positive_scalar(value, name):
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in "iuf" or not np.isfinite(scalar) or scalar <= 0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar.item()


def _fsk_parameters(M, freq_sep, nsamp, Fs, symorder):
    order = _integer(M[()] if isinstance(M, np.ndarray) and M.ndim == 0 else M,
                     2, "Modulation order M")
    if order & (order - 1) or order > 2**53:
        raise ValueError("Modulation order M must be a power of two from 2 through 2**53")
    samples = _integer(nsamp[()] if isinstance(nsamp, np.ndarray) and nsamp.ndim == 0 else nsamp,
                       2, "Samples per symbol nsamp")
    frequency_separation = _fsk_positive_scalar(freq_sep, "Frequency separation freq_sep")
    sample_rate = _fsk_positive_scalar(Fs, "Sample rate Fs")
    bandwidth = (order - 1) * frequency_separation
    if bandwidth > sample_rate:
        raise ValueError("Frequency separation must satisfy (M - 1) * freq_sep <= Fs")
    if not isinstance(symorder, str) or symorder not in ("bin", "gray"):
        raise ValueError("Symbol order must be 'bin' or 'gray'")
    return order, samples, float(bandwidth / sample_rate) / 2


def _fsk_tone_rates(indices, order, edge_rate):
    """Return the centered tone frequencies in cycles per sample."""
    # Use the same span as the Nyquist check, so an accepted equality lands
    # exactly at ±0.5 even when the input separation is not a binary fraction.
    return (2 * indices - (order - 1)) / (order - 1) * edge_rate


def _fsk_start_turns(rates, samples):
    # Use the previous symbol's full duration, including the interval after
    # its last sample. Accumulate modulo one turn to keep long signals stable.
    increments = rates[:-1] * samples
    increments -= np.rint(increments)
    increments[increments == 0.5] = -0.5
    turn = 2**64
    steps = np.rint(increments * turn).astype(np.int64).view(np.uint64)
    phase = np.zeros(rates.shape, dtype=np.uint64)
    np.cumsum(steps, axis=0, dtype=np.uint64, out=phase[1:])
    return phase.view(np.int64) / turn


def fskmod(x, M, freq_sep, nsamp, Fs=1, phase_cont="cont", symorder="bin"):
    """Modulate integer symbols on centered M-FSK tones of unit magnitude.

    M is a power of two from 2 through 2**53. Use an integer nsamp >= 2
    and positive freq_sep and Fs in Hz with (M - 1) * freq_sep <= Fs.
    Tones from low to high use binary or reflected Gray labels. Each call
    starts at zero phase per channel. 'cont' carries phase across symbol
    boundaries, and 'discont' starts each symbol at zero phase.
    Scalar input yields a vector. Vectors retain their orientation and
    matrices expand along their independent columns. Float32 symbols yield
    complex64 and other supported inputs yield complex128.

    Example: fskmod([[0, 3], [1, 2]], 4, 8, 8, 32)
    """
    order, samples, edge_rate = _fsk_parameters(M, freq_sep, nsamp, Fs, symorder)
    if not isinstance(phase_cont, str) or phase_cont not in ("cont", "discont"):
        raise ValueError("Phase continuity must be 'cont' or 'discont'")
    symbols = np.asarray(x)
    if symbols.ndim > 2:
        raise ValueError("FSK symbols must be a scalar, vector, or matrix")
    message = "FSK symbols must be integers from 0 through M - 1"
    if symbols.dtype.kind not in "iuf" or not np.all((symbols >= 0) & (symbols < order)):
        raise ValueError(message)
    if symbols.dtype.kind == "f" and np.any(symbols != np.trunc(symbols)):
        raise ValueError(message)

    gray = symorder == "gray"
    indices = _time_channels(symbols).astype(np.int64, copy=gray)
    if gray:
        indices = _gray_to_binary(indices, order.bit_length() - 1)
    output_shape = (indices.shape[0] * samples, *indices.shape[1:])
    dtype = np.complex64 if symbols.dtype == np.float32 else np.complex128
    if indices.size:
        rates = _fsk_tone_rates(indices, order, edge_rate)
        offsets = np.arange(samples).reshape((samples,) + (1,) * (rates.ndim - 1))
        turns = rates[:, None, ...] * offsets
        if phase_cont == "cont":
            turns += _fsk_start_turns(rates, samples)[:, None, ...]
        result = np.exp(1j * tau * turns).reshape(output_shape).astype(dtype, copy=False)
    else:
        result = np.empty(output_shape, dtype=dtype)
    return result.T if symbols.ndim == 2 and symbols.shape[0] == 1 else result


def _fsk_detect(blocks, order, edge_rate):
    symbol_count, channel_count, samples = blocks.shape
    decisions = np.empty(symbol_count * channel_count, dtype=np.int64)
    if not decisions.size:
        return decisions

    # Bound both the reference tones and the correlation matrix as the signal
    # length or modulation order grows.
    elements = 262_144
    tone_batch = max(1, min(order, 256, elements // samples))
    symbol_batch = max(1, elements // max(samples, tone_batch))
    offsets = np.arange(samples)
    dtype = np.result_type(blocks.dtype, np.complex128)
    for start in range(0, decisions.size, symbol_batch):
        stop = min(start + symbol_batch, decisions.size)
        row, channel = np.divmod(np.arange(start, stop), channel_count)
        waveforms = blocks[row, channel].astype(dtype, copy=False)
        # Normalize per symbol to keep the correlations finite and retain
        # their ordering even for extremely large or subnormal samples.
        scale = np.maximum(np.max(np.abs(waveforms.real), axis=1),
                           np.max(np.abs(waveforms.imag), axis=1))
        scale[scale == 0] = 1
        waveforms.real /= scale[:, None]
        waveforms.imag /= scale[:, None]
        best = np.full(stop - start, -1.0, dtype=waveforms.real.dtype)
        labels = decisions[start:stop]
        for first in range(0, order, tone_batch):
            indices = np.arange(first, min(first + tone_batch, order))
            rates = _fsk_tone_rates(indices, order, edge_rate)
            # The two endpoints coincide at the Nyquist limit.
            rates[rates == 0.5] = -0.5
            tones = np.exp((-1j * tau * offsets[:, None]) * rates)
            energies = np.abs(waveforms @ tones)
            local = np.argmax(energies, axis=1)
            strength = energies[np.arange(local.size), local]
            improved = strength > best
            best[improved] = strength[improved]
            labels[improved] = first + local[improved]
    return decisions


def fskdemod(y, M, freq_sep, nsamp, Fs=1, symorder="bin"):
    """Return noncoherent M-FSK hard decisions for groups of nsamp samples.

    Match M, freq_sep, nsamp, Fs and symorder to the modulator. Vectors
    retain their orientation and matrix columns are independent. For each
    symbol, select the tone with the greatest correlation magnitude. An
    exact tie selects the lowest frequency, including label 0 for zero input.
    Labels are integer-valued float64.

    Example: fskdemod(fskmod([0, 1, 1, 0], 2, 10, 8, 16), 2, 10, 8, 16)
    """
    order, samples, edge_rate = _fsk_parameters(M, freq_sep, nsamp, Fs, symorder)
    signal = np.asarray(y)
    if signal.ndim > 2 or signal.dtype.kind not in "iufc" or not np.all(np.isfinite(signal)):
        raise ValueError("FSK samples must be a finite numeric vector or matrix")
    channels = _time_channels(signal)
    symbol_count, remainder = divmod(channels.shape[0], samples)
    if remainder:
        raise ValueError("FSK samples per channel must be a multiple of nsamp")
    channel_count = channels.shape[1] if channels.ndim == 2 else 1
    blocks = channels.reshape(symbol_count, samples, channel_count).transpose(0, 2, 1)
    labels = _fsk_detect(blocks, order, edge_rate)
    if symorder == "gray":
        labels ^= labels >> 1
    result = labels.astype(np.float64).reshape((symbol_count, *channels.shape[1:]))
    return result.T if signal.ndim == 2 and signal.shape[0] == 1 else result


_MSK_PHASORS = np.array([1, 1j, -1, -1j])


def _msk_channels(values, initphase=None):
    if values.ndim < 2:
        return values.reshape(-1, 1)
    # A row vector represents one channel. An explicit phase per column
    # also allows a matrix frame containing only one value per channel.
    if values.shape[0] == 1 and (initphase is None or np.size(initphase) != values.shape[1]):
        return values.T
    return values


def _msk_parameters(nsamp, dataenc, initphase, channel_count):
    samples = _integer(nsamp[()] if isinstance(nsamp, np.ndarray) and nsamp.ndim == 0 else nsamp,
                       1, "Samples per symbol nsamp")
    if not isinstance(dataenc, str) and np.size(dataenc) == 0:
        dataenc = "diff"
    if not isinstance(dataenc, str) or dataenc not in ("diff", "nondiff"):
        raise ValueError("MSK dataenc must be 'diff', 'nondiff', or empty")

    if initphase is None:
        shape = () if channel_count == 1 else (1, channel_count)
        return samples, dataenc, np.zeros(channel_count, dtype=np.int64), shape

    phase = np.asarray(initphase)
    message = "MSK initphase must give one finite multiple of pi/2 per channel in a row vector or scalar"
    if (phase.size != channel_count or phase.ndim > 2 or (phase.ndim == 2 and phase.shape[0] != 1)
            or phase.dtype.kind not in "iuf" or not np.all(np.isfinite(phase))):
        raise ValueError(message)
    dtype = np.result_type(phase.dtype, np.float64)
    quarters = np.divide(phase, pi / 2, dtype=dtype)
    rounded = np.rint(quarters)
    precision = phase.dtype if phase.dtype.kind == "f" else dtype
    # Allow rounding of pi/2 and its product at the supplied precision.
    if np.any(np.abs(quarters - rounded) > np.finfo(precision).eps * np.abs(rounded)):
        raise ValueError(message)
    return samples, dataenc, (rounded % 4).astype(np.int64).reshape(-1), phase.shape


def _msk_phase_output(quarters, phase_shape, dtype):
    phase = (quarters * (pi / 2)).astype(dtype).reshape(phase_shape)
    return phase[()] if phase.ndim == 0 else phase


def _msk_sample_angles(samples):
    # One sample at the boundary would contain no information about the
    # outgoing arc. Use its midpoint for a one-sample symbol.
    if samples == 1:
        return np.array([pi / 4])
    return np.arange(samples) * (pi / (2 * samples))


def mskmod(x, nsamp, dataenc="diff", initphase=None):
    """Return the minimum shift keying waveform and final phase in radians.

    Each binary symbol rotates the unit phasor by a quarter turn. In 'diff'
    mode (also selected by []), bit 1 advances phase and bit 0 decreases it.
    In 'nondiff' mode bit 1 selects the positive end of the next I/Q axis
    and bit 0 selects the negative end. Use a positive integer nsamp and
    one initial multiple of pi/2 per channel. Pass phaseout to the next frame.

    Sample each arc from its start, or at its midpoint if nsamp is 1.
    Matrix columns are independent. Flat inputs return flat samples and
    explicit row and column vectors return column samples. Float32 bits
    give complex64 samples and float32 phases, and other real numeric bits
    give complex128 samples and float64 phases.

    Example: mskmod([0, 1, 1, 0], 8)
    """
    bits = np.asarray(x)
    if bits.ndim > 2 or bits.dtype.kind not in "biuf" or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("MSK input must be a scalar, vector, or matrix of binary values")
    channels = _msk_channels(bits, initphase)
    count, channel_count = channels.shape
    samples, encoding, initial, phase_shape = _msk_parameters(nsamp, dataenc, initphase, channel_count)
    single = bits.dtype == np.float32
    sample_dtype = np.complex64 if single else np.complex128
    phase_dtype = np.float32 if single else np.float64
    output_shape = (count * samples, channel_count)
    if channels.size:
        phases = np.empty((count + 1, channel_count), dtype=np.int64)
        phases[0] = initial
        if encoding == "diff":
            increments = np.where(channels == 1, 1, -1)
            np.cumsum(increments, axis=0, out=phases[1:])
            phases[1:] += initial
            phases[1:] &= 3
        else:
            axes = (initial + np.arange(1, count + 1)[:, None]) & 1
            phases[1:] = axes + 2 * (channels == 0)

        rotation = np.exp(1j * _msk_sample_angles(samples))
        arcs = np.stack([rotation.conj(), rotation]).astype(sample_dtype, copy=False)
        templates = _MSK_PHASORS.astype(sample_dtype)[:, None, None] * arcs
        rising = ((phases[1:] - phases[:-1]) & 3) == 1
        result = templates[phases[:-1], rising.astype(np.intp)].transpose(0, 2, 1).reshape(output_shape)
        final = phases[-1]
    else:
        result = np.empty(output_shape, dtype=sample_dtype)
        final = initial
    phaseout = _msk_phase_output(final, phase_shape, phase_dtype)
    return (result if bits.ndim == 2 else result.ravel()), phaseout


def _msk_state(initstate, samples, channel_count, dtype):
    shape = (samples, channel_count)
    if initstate is None:
        return np.zeros(shape, dtype=dtype)
    state = np.asarray(initstate)
    if state.ndim == 1 and channel_count == 1:
        state = state[:, None]
    if state.shape != shape or state.dtype.kind not in "iufc":
        raise ValueError("MSK initstate must have shape (nsamp, channel count)")
    with np.errstate(over="ignore"):
        state = state.astype(dtype, copy=False)
    if not np.all(np.isfinite(state)):
        raise ValueError("MSK initstate must contain finite samples")
    return state


def _msk_projection(blocks, weights, real_axis):
    real = np.einsum("tsc,s->tc", blocks.real, weights)
    imag = np.einsum("tsc,s->tc", blocks.imag, weights)
    return np.where(real_axis, real, imag)


def mskdemod(y, nsamp, dataenc="diff", initphase=None, initstate=None):
    """Return (bits, phaseout, stateout) for an MSK frame.

    Match nsamp, dataenc and the initial phase to mskmod. Matrix columns
    are independent. Pass phaseout and stateout into the next frame.
    The state is the final nsamp received samples per channel. It defaults
    to zeros and does not share storage with the input. Bits and phase
    are float32 for complex64 or float32 samples, float64 otherwise.

    Example: mskdemod(mskmod([0, 1, 1, 0], 4)[0], 4)
    """
    signal = np.asarray(y)
    if signal.ndim > 2 or signal.dtype.kind not in "iufc":
        raise ValueError("MSK samples must be a finite numeric vector or matrix")
    channels = _msk_channels(signal, initphase)
    channel_count = channels.shape[1]
    samples, encoding, initial, phase_shape = _msk_parameters(
        nsamp, dataenc, initphase, channel_count
    )
    symbol_count, remainder = divmod(channels.shape[0], samples)
    if remainder:
        raise ValueError("MSK samples per channel must be a multiple of nsamp")

    single = signal.dtype in (np.float32, np.complex64)
    sample_dtype = np.complex64 if single else np.complex128
    bit_dtype = np.float32 if single else np.float64
    with np.errstate(over="ignore"):
        channels = channels.astype(sample_dtype, copy=False)
    if not np.all(np.isfinite(channels)):
        raise ValueError("MSK samples must be a finite numeric vector or matrix")
    state = _msk_state(initstate, samples, channel_count, sample_dtype)
    if not symbol_count:
        bits = np.empty((0, channel_count), dtype=bit_dtype)
        if signal.ndim < 2:
            bits = bits.ravel()
        return bits, _msk_phase_output(initial, phase_shape, bit_dtype), state.copy()

    blocks = channels.reshape(symbol_count, samples, channel_count)
    # MSK crosses between the real and imaginary axes at each boundary.
    # Analyze the rising half of the pulse leading to the destination.
    real_start = (np.arange(symbol_count)[:, None] % 2) == (initial % 2)
    angles = _msk_sample_angles(samples)
    # Bound the sum of the weights for the two halves so that even the
    # largest finite input components cannot overflow a projection.
    rise = np.sin(angles) * (0.5 / samples)
    end_projection = _msk_projection(blocks, rise, ~real_start)
    end_positive = end_projection > 0
    final = real_start[-1].astype(np.int64) + 2 * (~end_positive[-1])

    decisions = end_positive
    if encoding == "diff":
        # Refine the starting sign with the falling half of the same
        # pulse. The previous frame's final symbol supplies its rising half.
        previous = np.empty_like(end_projection)
        previous[0] = _msk_projection(state[None, :, :], rise, real_start[:1])[0]
        previous[1:] = end_projection[:-1]
        previous_positive = np.empty_like(end_positive)
        previous_positive[0] = initial < 2
        previous_positive[1:] = end_positive[:-1]
        fall = np.cos(angles) * (0.5 / samples)
        boundary = previous + _msk_projection(blocks, fall, real_start)
        use_boundary = (previous != 0) & (boundary != 0)
        start_positive = np.where(use_boundary, boundary > 0, previous_positive)
        decisions = (start_positive == end_positive) == real_start

    bits = decisions.astype(bit_dtype)
    if signal.ndim < 2:
        bits = bits.ravel()
    return bits, _msk_phase_output(final, phase_shape, bit_dtype), blocks[-1].copy()
