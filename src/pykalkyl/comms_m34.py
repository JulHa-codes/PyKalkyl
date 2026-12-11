"""M34 communications, cellular, WLAN, Bluetooth, RF, antenna and satellite commands."""

from .comms_ant_m34 import numeric_ant_m34_groups
from .comms_cell_m34 import numeric_cell_m34_groups
from .comms_conv_m34 import numeric_conv_m34_groups
from .comms_fec_m34 import numeric_fec_m34_groups
from .comms_phy_m34 import numeric_phy_m34_groups
from .comms_rf_m34 import numeric_rf_m34_groups
from .comms_wlanbt_m34 import numeric_wlanbt_m34_groups


def numeric_comms_m34_groups():
    groups = {}
    for package in (numeric_rf_m34_groups(), numeric_ant_m34_groups(), numeric_fec_m34_groups(),
                    numeric_conv_m34_groups(), numeric_cell_m34_groups(), numeric_phy_m34_groups(),
                    numeric_wlanbt_m34_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
