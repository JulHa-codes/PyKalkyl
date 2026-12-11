"""Uniform PCM quantization and reconstruction."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _numeric


def _quantizer(n, v):
    bits = _integer(n, 2, "Bit count")
    magnitude = _real_scalar(v, "Peak magnitude")
    if bits > 32 or magnitude <= 0:
        raise ValueError("Use 2 to 32 bits and a positive peak magnitude")
    return bits, 1 << bits, magnitude


def uencode(x, n, v=1, output_sign="unsigned"):
    """Uniformly quantize a signal to 2**n signed or unsigned PCM codes.

    Real codes use the smallest storage width of 8, 16 or 32 bits.
    Values outside [-v, v] saturate. Complex parts are encoded separately.

    Example: uencode([-1, -.5, 0, .5, 1], 3)
    """
    bits, levels, peak = _quantizer(n, v)
    values = _numeric(x, "Signal")
    if np.any(np.isnan(values)) or not isinstance(output_sign, str) or output_sign not in ("signed", "unsigned"):
        raise ValueError("Use 'signed' or 'unsigned' with values other than NaN")
    offset = levels // 2 if output_sign == "signed" else 0
    integer_type = np.dtype(("int" if offset else "uint") + str(8 if bits <= 8 else 16 if bits <= 16 else 32))

    def encode(part):
        normalized = np.clip(part, -peak, peak).astype(np.float64) / peak
        codes = np.minimum(np.floor((normalized + 1) * (levels // 2)), levels - 1)
        return (codes - offset).astype(integer_type)

    real = encode(values.real)
    return real.astype(np.float64) + 1j * encode(values.imag) if np.iscomplexobj(values) else real


def udecode(y, n, v=1, OFM="saturate", *, OutputDataType="double", InputSign=None):
    """Decode signed or unsigned PCM codes to a uniformly spaced signal.

    Use 'wrap' or 'saturate' overflow behavior. InputSign can explicitly
    identify signedness for untyped JSON lists or complex code arrays.

    Example: udecode(uencode([-1, -.5, 0, .5, 1], 3), 3, InputSign='unsigned')
    """
    bits, levels, peak = _quantizer(n, v)
    values = _numeric(y, "Codes")
    if (not isinstance(OFM, str) or OFM not in ("saturate", "wrap")
            or OutputDataType not in ("single", "double") or InputSign not in (None, "unsigned", "signed")):
        raise ValueError("Choose overflow method 'saturate' or 'wrap', a precision and optional code signedness")
    if OutputDataType == "single" and bits > 24:
        raise ValueError("Single-precision decoding supports at most 24 bits")
    if not np.all(np.isfinite(values)) or np.any(values.real != np.rint(values.real)) or np.any(values.imag != np.rint(values.imag)):
        raise ValueError("Quantized codes must be finite integers")
    signed = ((values.dtype.kind != "u" and (not np.iscomplexobj(values) or np.any(values.real < 0) or np.any(values.imag < 0)))
              if InputSign is None else InputSign == "signed")
    offset = levels // 2 if signed else 0

    def decode(part):
        if OFM == "saturate":
            mapped = np.clip(part, -offset, levels - 1 - offset)
        else:
            mapped = np.mod(part + offset, levels) - offset
        center = 0 if signed else levels // 2
        return ((mapped.astype(np.float64) - center) / (levels // 2)) * peak

    result = decode(values.real)
    if np.iscomplexobj(values):
        result = result + 1j * decode(values.imag)
    return result.astype(np.complex64 if np.iscomplexobj(result) else np.float32) if OutputDataType == "single" else result
