"""Core commands introduced in M27."""

from .algorithms_m27 import numeric_algorithms_m27_groups
from .core_tools_m27 import numeric_core_m27_groups
from .geometry_m27 import numeric_geometry_m27_groups
from .tables_m27 import numeric_tables_m27_groups


def numeric_m27_groups():
    groups = {}
    for package in (numeric_core_m27_groups(), numeric_tables_m27_groups(),
                    numeric_geometry_m27_groups(), numeric_algorithms_m27_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
