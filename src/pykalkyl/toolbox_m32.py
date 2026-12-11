"""Numeric and core commands introduced in M32."""

from .bio_m32 import numeric_bio_m32_groups
from .comms_m32 import numeric_comms_m32_groups
from .control_m32 import numeric_control_m32_groups
from .core_m32 import numeric_core_m32_groups
from .geo_m32 import numeric_geo_m32_groups
from .image_m32 import numeric_image_m32_groups
from .signal_m32 import numeric_signal_m32_groups
from .stats_m32 import numeric_stats_m32_groups


def numeric_m32_groups():
    groups = {}
    for package in (numeric_stats_m32_groups(), numeric_image_m32_groups(),
                    numeric_signal_m32_groups(), numeric_control_m32_groups(),
                    numeric_comms_m32_groups(), numeric_geo_m32_groups(),
                    numeric_bio_m32_groups(), numeric_core_m32_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
