"""M34 control: model reduction, estimators, identification, predictive control, LMI tools and robust helpers."""

from .control_estimators_m34 import correct, extendedKalmanFilter, particleFilter, predict, unscentedKalmanFilter
from .control_lmi_m34 import LMI_COMMANDS
from .control_models_m34 import (BalancedTruncation, ModalTruncation, NCFBalancedTruncation, bodemag, chgTimeUnit,
                                 connect, getrom, lqgtrack, reducespec)
from .control_mpc_m34 import MPC_COMMANDS
from .control_robust_m34 import ROBUST_COMMANDS
from .control_sysid_m34 import (arxRegul, findstates, getpvec, idtf, noise2meas, selstruc, setpvec, spectrum,
                                spectrumest, ssregest)

MODEL_COMMANDS = (chgTimeUnit, bodemag, BalancedTruncation, ModalTruncation, NCFBalancedTruncation, reducespec,
                  getrom, connect, lqgtrack)
ESTIMATOR_COMMANDS = (extendedKalmanFilter, unscentedKalmanFilter, particleFilter, predict, correct)
SYSID_COMMANDS = (selstruc, arxRegul, ssregest, spectrumest, spectrum, noise2meas, idtf, getpvec, setpvec,
                  findstates)


def numeric_control_m34_groups():
    return {
        "Model reduction and interconnection (M34)": MODEL_COMMANDS,
        "State estimation filters (M34)": ESTIMATOR_COMMANDS,
        "System identification (M34)": SYSID_COMMANDS,
        "Model predictive control (M34)": MPC_COMMANDS,
        "Linear matrix inequalities (M34)": LMI_COMMANDS,
        "Robust control (M34)": ROBUST_COMMANDS,
    }
