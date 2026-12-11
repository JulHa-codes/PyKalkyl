"""M28 statistics, econometrics and machine-learning commands."""

from .statistics_dist_m28 import numeric_statistics_dist_m28_groups
from .statistics_ml_m28 import numeric_statistics_ml_m28_groups
from .statistics_reg_m28 import numeric_statistics_reg_m28_groups


def numeric_statistics_m28_groups():
    groups = {}
    for package in (numeric_statistics_dist_m28_groups(), numeric_statistics_reg_m28_groups(),
                    numeric_statistics_ml_m28_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
