"""M32 control, robust control, model predictive control and system identification commands."""

from .control_models_m32 import MODEL_COMMANDS
from .control_pid_m32 import PID_COMMANDS
from .control_robust_m32 import ROBUST_COMMANDS
from .control_sysid_data_m32 import DATA_COMMANDS
from .control_sysid_est_m32 import EST_COMMANDS


def numeric_control_m32_groups():
    return {
        "Control system (M32)": MODEL_COMMANDS + PID_COMMANDS,
        "Robust control (M32)": tuple(c for c in ROBUST_COMMANDS if c.__name__ != "mpcInteriorPointSolver"),
        "Model predictive control (M32)": tuple(c for c in ROBUST_COMMANDS if c.__name__ == "mpcInteriorPointSolver"),
        "System identification (M32)": DATA_COMMANDS + EST_COMMANDS,
    }
