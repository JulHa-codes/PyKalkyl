"""Binary cyclic redundancy checks over independent frame columns."""

import re

import numpy as np

from .bit_conversions import _flag
from .catalog import _integer
from .control import _vector


def _bits(data, label):
    a = np.asarray(data)
    if a.dtype.kind not in "biuf" or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{label} must contain only binary values")
    return a


def _polynomial(values):
    if isinstance(values, str):
        terms = "".join(values.lower().split())
        if re.fullmatch(r"0x[0-9a-f]+", terms):
            poly = int(terms, 16)
            exponents = [i for i in range(poly.bit_length() - 1, -1, -1) if (poly >> i) & 1]
        else:
            exponents = []
            for term in terms.split("+"):
                match = re.fullmatch(r"z(?:\^([0-9]+))?", term)
                if match:
                    exponents.append(int(match[1]) if match[1] else 1)
                elif term == "1":
                    exponents.append(0)
                else:
                    raise ValueError("Use a polynomial such as 'z^8 + z^2 + 1' or its hexadecimal form")
            exponents.sort(reverse=True)
    else:
        a = _vector(values, "Polynomial", kinds="biuf")
        if a.size >= 2 and a[0] == a[-1] == 1 and np.all((a == 0) | (a == 1)):
            exponents = (a.size - 1 - np.flatnonzero(a)).tolist()
        else:
            exponents = [_integer(x, 0, "Polynomial term") for x in a]
    if (len(exponents) < 2 or exponents[-1] != 0 or exponents[0] > 64
            or any(a <= b for a, b in zip(exponents, exponents[1:]))):
        raise ValueError("Supply distinct descending polynomial terms of degree 1 to 64 with constant term 1")
    return exponents


def _bit_register(values, width, label):
    bits = _bits(_vector(values, label, kinds="biuf"), label).astype(int)
    if bits.size == 1:
        bits = np.repeat(bits, width)
    if bits.size != width:
        raise ValueError(f"{label} must have one bit per register position or be a scalar")
    return bits.tolist()


def crcConfig(*, Polynomial="z^16 + z^12 + z^5 + 1", InitialConditions=0, DirectMethod=False,
              ReflectInputBytes=False, ReflectChecksums=False, FinalXOR=0, ChecksumsPerFrame=1):
    """Build a JSON-compatible configuration for CRC generation and detection.

    Supply polynomial exponents, binary coefficients, hex or a polynomial
    string of degree 1 to 64. Reflection reverses the bit order of input
    bytes or computed checksums. InitialConditions and FinalXOR can be
    scalars or register-length bit vectors.

    Example: config = crcConfig(Polynomial=[8, 2, 1, 0], DirectMethod=True)
    """
    polynomial = _polynomial(Polynomial)
    width = polynomial[0]
    return {"Polynomial": polynomial,
            "InitialConditions": _bit_register(InitialConditions, width, "InitialConditions"),
            "DirectMethod": _flag(DirectMethod, "DirectMethod"),
            "ReflectInputBytes": _flag(ReflectInputBytes, "ReflectInputBytes"),
            "ReflectChecksums": _flag(ReflectChecksums, "ReflectChecksums"),
            "FinalXOR": _bit_register(FinalXOR, width, "FinalXOR"),
            "ChecksumsPerFrame": _integer(ChecksumsPerFrame, 1, "ChecksumsPerFrame")}


def _frame(data, cfg, decode):
    if not isinstance(cfg, dict):
        raise ValueError("Supply a CRC configuration from crcConfig")
    config = crcConfig(**cfg)
    a = _bits(data, "CRC frame")
    if a.ndim not in (1, 2) or not a.size:
        raise ValueError("Supply a nonempty bit vector or matrix of frame columns")
    frames = a.reshape(a.shape[0], -1)
    chunks = config["ChecksumsPerFrame"]
    width = config["Polynomial"][0]
    size, remainder = divmod(frames.shape[0], chunks)
    payload = size - width if decode else size
    if remainder or payload <= 0:
        raise ValueError("Split the frame into equal nonempty payload blocks")
    if config["ReflectInputBytes"] and payload % 8:
        raise ValueError("Reflected input requires whole bytes in every payload block")
    return a, frames.reshape(chunks, size, frames.shape[1]), config, payload


def _pack(bits):
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _checksum(data, cfg):
    from itertools import chain, repeat

    width, *indices = cfg["Polynomial"]
    initial = _pack(cfg["InitialConditions"])
    poly = sum(1 << i for i in indices)
    mask = (1 << width) - 1
    payload = data.reshape(-1, 8)[..., ::-1].ravel() if cfg["ReflectInputBytes"] else data
    reg = initial
    if cfg["DirectMethod"]:
        for bit in payload:
            feedback = (reg >> (width - 1)) ^ int(bit)
            reg = (reg << 1) & mask
            if feedback:
                reg ^= poly
    else:
        for bit in chain(payload, repeat(0, width)):
            feedback = reg >> (width - 1)
            reg = ((reg << 1) | int(bit)) & mask
            if feedback:
                reg ^= poly
    checksum = np.array([(reg >> i) & 1 for i in range(width - 1, -1, -1)])
    if cfg["ReflectChecksums"]:
        checksum = checksum[::-1]
    return np.bitwise_xor(checksum, cfg["FinalXOR"])


def _checksums(payload, config):
    count, _, channels = payload.shape
    width = config["Polynomial"][0]
    checks = np.empty((count, width, channels), dtype=payload.dtype)
    for i in range(count):
        for j in range(channels):
            checks[i, :, j] = _checksum(payload[i, :, j], config)
    return checks


def crcGenerate(msg, crcCfg):
    """Append a CRC to each equal-sized payload block in every input column.

    Example: frame = crcGenerate([1, 0, 1, 1], crcConfig(Polynomial=[3, 1, 0]))
    """
    original, payload, config, _ = _frame(msg, crcCfg, False)
    data = np.concatenate((payload, _checksums(payload, config)), axis=1)
    return data.reshape((-1,) + original.shape[1:])


def crcDetect(codeword, crcCfg):
    """Remove per-block CRC bits and return payload and logical error flags.

    Example: msg, errors = crcDetect(crcGenerate([1, 0, 1, 1], crcConfig()), crcConfig())
    """
    original, blocks, config, width = _frame(codeword, crcCfg, True)
    payload, transmitted = blocks[:, :width], blocks[:, width:]
    errors = (_checksums(payload, config) != transmitted).any(axis=1)
    channels = original.shape[1:]
    return payload.reshape((-1,) + channels), errors.reshape((-1,) + channels)
