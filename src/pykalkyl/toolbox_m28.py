"""Numeric commands introduced in M28."""

from .comms_m28 import numeric_comms_m28_groups
from .control_m28 import numeric_control_m28_groups
from .finance_m28 import numeric_finance_m28_groups
from .image_m28 import numeric_image_m28_groups
from .optimization_m28 import numeric_optimization_m28_groups
from .signal_m28 import numeric_signal_m28_groups
from .statistics_m28 import numeric_statistics_m28_groups


def numeric_m28_groups():
    groups = {}
    for package in (numeric_statistics_m28_groups(), numeric_signal_m28_groups(),
                    numeric_control_m28_groups(), numeric_image_m28_groups(),
                    numeric_optimization_m28_groups(), numeric_finance_m28_groups(),
                    numeric_comms_m28_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
