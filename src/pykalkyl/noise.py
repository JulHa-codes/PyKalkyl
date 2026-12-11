"""Signal-to-noise ratio conversion and additive white Gaussian noise."""

from math import isfinite, log10, sqrt

import numpy as np

from .catalog import _integer


def _real_scalar(value, label):
    value = np.asarray(value)
    if value.ndim != 0 or value.dtype.kind not in "uif":
        raise ValueError(f"{label} must be a finite real scalar")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite real scalar")
    return number


def convertSNR(x, inputmode, outputmode="snr", *, SamplesPerSymbol=1, BitsPerSymbol=1,
               CodingRate=1, FFTLength=64, NumActiveSubcarriers=64):
    """Convert dB values between Eb/N0, Es/N0, SNR and SNR per OFDM subcarrier.

    Supported mode pairs in both directions are 'ebno' and 'snr', 'ebno'
    and 'esno', 'esno' and 'snr', and 'snrsc' and 'snr'. Mode names are
    case-insensitive. The output mode defaults to 'snr'.

    SamplesPerSymbol and BitsPerSymbol are positive integers. CodingRate
    is in (0, 1]. FFTLength and NumActiveSubcarriers are positive integers.
    The OFDM conversion requires NumActiveSubcarriers <= FFTLength.
    Only the options used by the selected formula affect the result.
    Returns double precision with the input scalar, flat or row-vector shape.

    Example: convertSNR(6, 'ebno', BitsPerSymbol=3)
    """
    if not isinstance(inputmode, str) or not isinstance(outputmode, str):
        raise ValueError("Input and output modes must be 'ebno', 'esno', 'snr', or 'snrsc'")
    inputmode = inputmode.casefold()
    modes = {inputmode, outputmode.casefold()}
    ofdm = modes == {"snrsc", "snr"}
    if not ofdm and (len(modes) != 2 or not modes <= {"ebno", "esno", "snr"}):
        raise ValueError("Conversion requires ebno/snr, ebno/esno, esno/snr, or snrsc/snr")

    values = np.asarray(x)
    if values.dtype.kind not in "uif" or not (values.ndim < 2 or (values.ndim == 2 and values.shape[0] == 1)):
        raise ValueError("Input in dB must be a real numeric scalar or row vector")

    samples = _integer(SamplesPerSymbol, 1, "SamplesPerSymbol")
    bits = _integer(BitsPerSymbol, 1, "BitsPerSymbol")
    rate = _real_scalar(CodingRate, "CodingRate")
    if not 0 < rate <= 1:
        raise ValueError("CodingRate must be in (0, 1]")
    fft_length = _integer(FFTLength, 1, "FFTLength")
    active = _integer(NumActiveSubcarriers, 1, "NumActiveSubcarriers")

    if ofdm:
        if active > fft_length:
            raise ValueError("NumActiveSubcarriers must be at most FFTLength")
        forward_input = "snrsc"
        log_ratio = log10(active) - log10(fft_length)
    else:
        uses_ebno = "ebno" in modes
        forward_input = "ebno" if uses_ebno else "esno"
        # Add logarithms so a very small coding rate remains representable.
        bit_ratio = log10(bits) + log10(rate) if uses_ebno else 0.0
        sample_ratio = log10(samples) if "snr" in modes else 0.0
        log_ratio = bit_ratio - sample_ratio
    offset = (10 if inputmode == forward_input else -10) * log_ratio
    return values.astype(np.float64, copy=False) + offset


def _measured_power_db(values):
    scale = float(np.max(np.abs(values.real)))
    if np.iscomplexobj(values):
        scale = max(scale, float(np.max(np.abs(values.imag))))
    if scale == 0:
        return -np.inf

    # Normalize real and imaginary parts before squaring to keep the power finite.
    squares = np.square(values.real / scale)
    if np.iscomplexobj(values):
        squares += np.square(values.imag / scale)
    return 20 * log10(scale) + 10 * log10(float(squares.mean()))


def awgn(x, snr, signalpower=0, seed=None, *, return_variance=False):
    """Add white Gaussian noise to a real or complex scalar, vector or channel matrix.

    SNR is in dB. Signal power defaults to 0 dBW. Pass a finite dBW value
    or 'measured' to average the power across all samples and channels.
    A seed from 0 to 2**32 - 1 reproduces the NumPy noise stream in PyKalkyl.
    Set return_variance=True to also return the theoretical total noise variance.

    Example: awgn([1, -1, 1, -1], 10, 'measured', 42)
    """
    values = np.asarray(x)
    if values.ndim > 2 or not values.size or values.dtype.kind not in "uifc":
        raise ValueError("Signal must be a nonempty numeric scalar, vector or channel matrix")
    is_complex = np.iscomplexobj(values)
    with np.errstate(over="ignore"):
        values = values.astype(np.complex128 if is_complex else np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Signal must contain finite double-precision values")

    ratio_db = _real_scalar(snr, "SNR in dB")
    if seed is not None:
        seed = _integer(seed, 0, "Seed")
        if seed >= 2**32:
            raise ValueError("Seed must be smaller than 2**32")
    if isinstance(signalpower, str) and signalpower == "measured":
        power_db = _measured_power_db(values)
    else:
        power_db = _real_scalar(signalpower, "Signal power in dBW")

    try:
        deviation = 10.0 ** ((power_db - ratio_db) / 20)
    except OverflowError:
        raise ValueError("Noise standard deviation exceeds double-precision range") from None
    variance = deviation * deviation
    if not isfinite(deviation) or (return_variance and not isfinite(variance)):
        raise ValueError("Requested noise exceeds double-precision range")

    if deviation == 0:
        result = values.copy()
    else:
        rng = np.random.default_rng(seed)
        try:
            with np.errstate(over="raise", invalid="raise"):
                if is_complex:
                    component_deviation = deviation / sqrt(2)
                    result = np.empty_like(values)
                    result.real = values.real + component_deviation * rng.standard_normal(values.shape)
                    result.imag = values.imag + component_deviation * rng.standard_normal(values.shape)
                else:
                    result = values + deviation * rng.standard_normal(values.shape)
        except FloatingPointError:
            raise ValueError("Noisy signal exceeds double-precision range") from None
    return (result[()], variance) if return_variance else result[()]
