"""Theoretical bit and symbol error probabilities over AWGN channels."""

from functools import lru_cache
from math import isqrt, log, pi

import numpy as np

from .catalog import _integer


# Coefficients of Q(multiplier * distance) beyond the first term in
# the closed-form M-PAM BER sum, before normalization by 2 / (M * log2(M)).
_PAM_BER_CORRECTIONS = {
    2: (),
    4: ((3, 2), (5, -1)),
    8: ((3, 6), (5, -1), (9, 1), (13, -1)),
}

# Each entry is the boundary in units of pi/M, its BER weight before
# division by log2(M), and the number of Gauss-Legendre nodes. The weights
# are differences between successive mean Gray Hamming distances by
# absolute sector offset, starting at the transmitted sector (distance 0).
# For 16-DPSK the mean distances at offsets 1..8 are 1, 2, 2, 2, 2.5, 3,
# 2.5, and 2. Boundaries with no change in distance do not enter the sum.
_DPSK_TAIL_RULES = {
    4: ((1, 1, 64), (3, 1, 64)),
    8: ((1, 1, 96), (3, 1, 96)),
    16: ((1, 1, 128), (3, 1, 48), (9, 0.5, 24), (11, 0.5, 24),
         (13, -0.5, 24), (15, -0.5, 24)),
    32: ((1, 1, 64), (3, 1, 48), (9, 0.5, 24), (11, 0.5, 24),
         (13, -0.5, 24), (15, -0.5, 24), (17, 0.75, 24), (19, 0.75, 24),
         (21, -0.25, 24), (23, -0.25, 24), (25, 0.25, 24), (27, 0.25, 24),
         (29, -0.75, 24), (31, -0.75, 24)),
    64: ((1, 1, 88), (3, 1, 48), (9, 0.5, 24), (11, 0.5, 24),
         (13, -0.5, 24), (15, -0.5, 24), (17, 0.75, 24), (19, 0.75, 24),
         (21, -0.25, 24), (23, -0.25, 24), (25, 0.25, 24), (27, 0.25, 24),
         (29, -0.75, 24), (31, -0.75, 24), (33, 0.875, 24), (35, 0.875, 24),
         (37, -0.125, 24), (39, -0.125, 24), (41, 0.375, 24), (43, 0.375, 24),
         (45, -0.625, 24), (47, -0.625, 24), (49, 0.625, 24), (51, 0.625, 24),
         (53, -0.375, 24), (55, -0.375, 24), (57, 0.125, 24), (59, 0.125, 24),
         (61, -0.875, 24), (63, -0.875, 24)),
}


def _check_scheme(modtype, order_or_precoding, options):
    if not isinstance(modtype, str) or modtype not in ("psk", "oqpsk", "dpsk", "fsk", "msk", "pam", "qam"):
        raise ValueError("Modulation type must be 'psk', 'oqpsk', 'dpsk', 'fsk', 'msk', 'pam', or 'qam'")

    mode = options[0] if options else None
    if modtype == "msk":
        if not isinstance(order_or_precoding, str) or order_or_precoding not in ("on", "off"):
            raise ValueError("MSK precoding must be 'on' or 'off'")
        if options and (len(options) != 1 or not isinstance(mode, str) or mode != "coherent"):
            raise ValueError("MSK only supports coherent detection")
        return 2, order_or_precoding == "off"
    if modtype == "oqpsk":
        if (options or not isinstance(order_or_precoding, str)
                or order_or_precoding not in ("diff", "nondiff")):
            raise ValueError("OQPSK requires 'diff' or 'nondiff' encoding and no additional options")
        return 4, order_or_precoding == "diff"

    order = np.asarray(order_or_precoding)
    order = _integer(order[()] if order.ndim == 0 else order, 2, "Modulation order M")
    if modtype == "pam":
        if order not in _PAM_BER_CORRECTIONS or options:
            raise ValueError("PAM requires modulation order 2, 4, or 8 and no additional options")
    elif modtype == "qam":
        if order not in (4, 8, 16, 32, 64) or options:
            raise ValueError("QAM requires modulation order 4, 8, 16, 32, or 64 and no additional options")
    elif modtype == "dpsk":
        if (order != 2 and order not in _DPSK_TAIL_RULES) or options:
            raise ValueError("DPSK requires modulation order 2, 4, 8, 16, 32, or 64 and no additional options")
    elif modtype == "psk":
        if (order not in (2, 4) or len(options) != 1 or not isinstance(mode, str)
                or mode not in ("diff", "nondiff")):
            raise ValueError("PSK requires modulation order 2 or 4 and 'diff' or 'nondiff' encoding")
        return order, mode == "diff"
    else:
        if order != 2 or len(options) not in (1, 2) or not isinstance(mode, str) or mode != "noncoherent":
            raise ValueError("FSK requires modulation order 2 and 'noncoherent' detection")
        if len(options) == 2:
            rho = np.asarray(options[1])
            if rho.ndim != 0 or rho.dtype.kind not in "uifc" or rho[()] != 0:
                raise ValueError("Only orthogonal FSK is supported, with correlation coefficient rho equal to zero")
    return order, False


def _two_axis_ser(log_axis_ser, axis_ser):
    # Either independent axis may be in error. Evaluate S * (2 - S) in log
    # space so the doubled tail can survive subnormal rounding.
    return np.exp(log_axis_ser + np.log(2.0 - axis_ser))


def _ber_correction(distance, coefficients):
    from scipy.special import ndtr

    # Distant decision boundaries contribute only when their tails are
    # large enough relative to the first term, which is evaluated in log space.
    correction = 0.0
    for multiplier, weight in coefficients:
        correction += weight * ndtr(-multiplier * distance)
    return correction


def _pam_error_rates(ratio, order, outputs, *, square_qam=False):
    from scipy.special import log_ndtr

    bits_per_symbol = order.bit_length() - 1
    distance = np.sqrt((6 * bits_per_symbol / (order**2 - 1)) * ratio)
    log_q = log_ndtr(-distance)
    ber_scale = 2 / (order * bits_per_symbol)
    ber = np.exp(log_q + log(ber_scale * (order - 1)))
    ber += ber_scale * _ber_correction(distance, _PAM_BER_CORRECTIONS[order])
    if outputs == 2:
        log_ser = log_q + log(2 * (order - 1) / order)
        ser = np.exp(log_ser)
        if square_qam:
            ser = _two_axis_ser(log_ser, ser)
        return ber, ser
    return ber


def _rectangular_qam_error_rates(ratio, order, outputs):
    from scipy.special import log_ndtr

    bits_per_symbol = order.bit_length() - 1
    short_axis = 1 << (bits_per_symbol // 2)
    long_axis = order // short_axis
    distance = np.sqrt((6 * bits_per_symbol / (short_axis**2 + long_axis**2 - 2)) * ratio)
    log_q = log_ndtr(-distance)
    short_scale = 2 * (short_axis - 1) / short_axis
    long_scale = 2 * (long_axis - 1) / long_axis

    # Each axis contributes its mean number of bit errors at the same noise
    # variance. Combine terms at shared distances before evaluating the tails.
    coefficients = {}
    for axis in (short_axis, long_axis):
        for multiplier, weight in _PAM_BER_CORRECTIONS[axis]:
            coefficients[multiplier] = coefficients.get(multiplier, 0.0) + weight / axis
    ber = np.exp(log_q + log((short_scale + long_scale) / bits_per_symbol))
    ber += (2 / bits_per_symbol) * _ber_correction(distance, coefficients.items())

    if outputs == 2:
        # The union of independent axis errors is (a + b)Q - a*b*Q².
        # Combine the leading terms before rounding a subnormal Q value.
        ser = np.exp(log_q + np.log(short_scale + long_scale - short_scale * long_scale * np.exp(log_q)))
        return ber, ser
    return ber


@lru_cache(maxsize=len(_DPSK_TAIL_RULES))
def _dpsk_quadrature(order):
    from scipy.special import roots_legendre

    rules = _DPSK_TAIL_RULES[order]
    quadratures = {count: roots_legendre(count) for count in {count for _, _, count in rules}}
    bits_per_symbol = order.bit_length() - 1
    boundary_step = pi / order
    minimum = 2 * np.sin(boundary_step / 2)**2
    slopes = []
    coefficients = []
    for multiple, weight, count in rules:
        nodes, weights = quadratures[count]
        boundary = multiple * boundary_step
        if order >= 32:
            # With tan(angle/2) = tan(boundary/2)*tan(phi), the rational
            # factor becomes constant and the narrow first tail is resolved
            # with fewer nodes. Phi ranges from 0 to (pi - boundary)/2.
            phi = ((pi - boundary) / 4) * (nodes + 1)
            angles = 2 * np.arctan(np.tan(boundary / 2) * np.tan(phi))
        else:
            # The integrand is even. Map the rule to [0, pi/2].
            angles = (pi / 4) * (nodes + 1)
        # Evaluate 1 - cos(boundary)*cos(angle) without cancellation.
        offset = 2 * np.sin(boundary / 2)**2 - minimum
        offsets = offset + 2 * np.cos(boundary) * np.sin(angles / 2)**2
        slopes.append(-bits_per_symbol * offsets)
        if order >= 32:
            coefficients.append((weight * (pi - boundary) / (2 * pi)) * weights)
        else:
            coefficients.append((weight * np.sin(boundary) / 4) * weights / (minimum + offsets))
    ser_nodes = rules[0][2]
    return bits_per_symbol * minimum, np.concatenate(slopes), np.concatenate(coefficients), ser_nodes


def _dpsk_error_rates(ratio, order, outputs):
    decay, slopes, weights, ser_nodes = _dpsk_quadrature(order)
    values = np.asarray(ratio).ravel()
    ber = np.empty_like(values)
    ser = np.empty_like(values) if outputs == 2 else None
    block_size = 2048
    bits_per_symbol = order.bit_length() - 1
    random_ser = 1 - 1 / order

    # The first tail is the SER. Sum the weighted tails for the BER
    # before restoring the shared exponential in log space.
    with np.errstate(divide="ignore"):
        for start in range(0, values.size, block_size):
            block = slice(start, start + block_size)
            batch = values[block]
            integrands = batch[:, None] * slopes
            np.exp(integrands, out=integrands)
            integrands *= weights
            near = integrands[:, :ser_nodes].sum(axis=-1)
            correction = integrands[:, ser_nodes:].sum(axis=-1)
            log_scale = -decay * batch
            zero_energy = batch == 0
            bit_rates = np.exp(log_scale + np.log((near + correction) / bits_per_symbol))
            ber[block] = np.where(zero_energy, 0.5, np.minimum(0.5, bit_rates))
            if ser is not None:
                symbol_rates = np.exp(log_scale + np.log(near))
                ser[block] = np.where(zero_energy, random_ser, np.minimum(random_ser, symbol_rates))

    shape = np.shape(ratio)
    bit_rate = ber.reshape(shape)[()]
    return (bit_rate, ser.reshape(shape)[()]) if ser is not None else bit_rate


def berawgn(ebno, modtype, order_or_precoding, *options, nargout=1):
    """Return theoretical error rates for uncoded Gray-coded data in AWGN.

    Eb/N0 in dB is a real scalar or nonempty flat, row, or column vector.
    Positive and negative infinity select the corresponding probability limits.
    Supported calls are (ebno, 'pam', M) for Gray 2-, 4-, or 8-PAM,
    (ebno, 'qam', M) for square Gray 4-, 16-, or 64-QAM or rectangular
    Gray 8- or 32-QAM,
    (ebno, 'psk', M, dataenc) for coherent BPSK or Gray QPSK (M=2 or 4),
    (ebno, 'oqpsk', dataenc) for offset QPSK,
    (ebno, 'dpsk', M) for binary DPSK or Gray 4-DPSK, 8-DPSK, 16-DPSK,
    32-DPSK, or 64-DPSK,
    (ebno, 'fsk', 2, 'noncoherent') with optional zero correlation,
    and (ebno, 'msk', 'on' or 'off') with optional 'coherent' detection.
    PSK and OQPSK accept 'diff' for differential encoding or 'nondiff'
    for nondifferential encoding.
    Returns BER by default or (BER, SER) with nargout=2. Outputs preserve
    the input shape and use double precision.

    Example: berawgn([0, 5, 10], 'dpsk', 64, nargout=2)
    """
    outputs = _integer(nargout, 1, "nargout")
    if outputs > 2:
        raise ValueError("nargout must be 1 or 2")
    order, differential = _check_scheme(modtype, order_or_precoding, options)
    values = np.asarray(ebno)
    vector = values.ndim < 2 or (values.ndim == 2 and 1 in values.shape)
    if not vector or not values.size or values.dtype.kind not in "uif" or np.isnan(values).any():
        raise ValueError("Eb/N0 must be a real scalar or nonempty vector in dB without NaN")

    # Work in log probability before exponentiating to retain subnormal tails.
    with np.errstate(over="ignore", under="ignore"):
        ratio = np.power(10.0, values.astype(np.float64, copy=False) / 10.0)
        if modtype == "pam":
            return _pam_error_rates(ratio, order, outputs)
        if modtype == "qam":
            if order in (8, 32):
                return _rectangular_qam_error_rates(ratio, order, outputs)
            # Square QAM has two PAM axes with equal energy and bit counts.
            return _pam_error_rates(ratio, isqrt(order), outputs, square_qam=True)
        if modtype == "fsk":
            ber = np.exp(-0.5 * ratio - log(2))
        elif modtype == "dpsk":
            if order != 2:
                return _dpsk_error_rates(ratio, order, outputs)
            ber = np.exp(-ratio - log(2))
        else:
            from scipy.special import log_ndtr

            log_ber = log_ndtr(-np.sqrt(2.0 * ratio))
            ber = np.exp(log_ber)
            if differential:
                # A decoded bit is wrong if exactly one of two successive
                # decisions is wrong. Keep its log probability for the SER.
                log_ber = log_ber + log(2) + np.log1p(-ber)
                ber = np.exp(log_ber)
            if order == 4 and outputs == 2:
                return ber, _two_axis_ser(log_ber, ber)

    return (ber, ber.copy()) if outputs == 2 else ber
