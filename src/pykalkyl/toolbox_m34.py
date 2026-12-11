"""Commands for the specialist packages introduced in M34."""

from .bio_m34 import numeric_bio_m34_groups
from .comms_m34 import numeric_comms_m34_groups
from .control_m34 import numeric_control_m34_groups
from .finance_m34 import numeric_finance_m34_groups
from .geo_m34 import numeric_geo_m34_groups
from .image_m34 import numeric_image_m34_groups
from .optim_m34 import numeric_optim_m34_groups
from .signal_m34 import numeric_signal_m34_groups
from .stats_m34 import numeric_stats_m34_groups
from .track_m34 import numeric_track_m34_groups


def numeric_m34_groups():
    groups = {}
    for package in (numeric_stats_m34_groups(), numeric_image_m34_groups(),
                    numeric_signal_m34_groups(), numeric_control_m34_groups(),
                    numeric_optim_m34_groups(), numeric_comms_m34_groups(),
                    numeric_track_m34_groups(), numeric_finance_m34_groups(),
                    numeric_geo_m34_groups(), numeric_bio_m34_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
