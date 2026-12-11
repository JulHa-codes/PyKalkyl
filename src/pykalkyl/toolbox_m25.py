"""Core commands introduced in M25."""

from . import bitwise_m25 as bits, numeric_algorithms_m25 as numeric
from . import numeric_limits_m25 as limits, random_m25 as random
from .calendar_m25 import numeric_calendar_m25_groups
from .geometry_m25 import numeric_geometry_m25_groups
from .text_m25 import numeric_text_m25_groups


def numeric_m25_groups():
    return {
        "Random numbers": (random.rng, random.rand, random.randn, random.randi, random.randperm),
        "Numeric types and bit operations": (
            bits.bitand, bits.bitor, bits.bitxor, bits.bitcmp, bits.bitget, bits.bitset, bits.bitshift,
            bits.int64, bits.uint64, limits.eps, limits.realmin, limits.realmax, limits.flintmax,
            limits.intmin, limits.intmax,
        ),
        "Elementary math": (numeric.gamma, numeric.gammaln, numeric.psi, numeric.factorial,
                            numeric.gcd, numeric.lcm, numeric.perms),
        "Linear algebra": (numeric.magic,),
        "Signal processing": (numeric.ifft, numeric.residue),
        **numeric_text_m25_groups(),
        **numeric_calendar_m25_groups(),
        **numeric_geometry_m25_groups(),
    }
