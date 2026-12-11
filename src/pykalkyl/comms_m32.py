"""M32 communications, radar, RF and coding commands."""

from .comms_coding_m32 import numeric_coding_m32_groups
from .comms_gfcode_m32 import numeric_gfcode_m32_groups
from .comms_radar_m32 import numeric_radar_m32_groups
from .comms_rf_m32 import numeric_rf_m32_groups


def numeric_comms_m32_groups():
    groups = {}
    for package in (numeric_radar_m32_groups(), numeric_rf_m32_groups(), numeric_coding_m32_groups(),
                    numeric_gfcode_m32_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
