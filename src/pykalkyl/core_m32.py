"""M32 core additions: special functions, number theory, matrix operators and vector calculus."""

from . import core_linalg_m32 as linalg_m32
from . import core_number_m32 as number_m32
from . import core_special_m32 as special_m32


def numeric_core_m32_groups():
    return {
        "Special functions": special_m32.numeric_special_m32_functions(),
        "Number theory and pulses": number_m32.numeric_number_m32_functions(),
        "Matrices and operators": linalg_m32.numeric_linalg_m32_functions(),
    }
