"""M32 aggregator: DSP, Signal Processing, Audio, Wavelet and Predictive Maintenance commands."""

from . import signal_analysis_m32 as ana, signal_filters_m32 as flt, signal_pm_m32 as pm


def numeric_signal_m32_groups():
    return {
        "Filter design (M32)": (
            flt.designNotchPeakIIR, flt.designShelvingEQ, flt.designParamEQ, flt.iircomb, flt.designHalfbandFIR,
            flt.designLowpassFIR, flt.designHighpassFIR, flt.designBandpassFIR, flt.designBandstopFIR,
            flt.designLowpassIIR, flt.designHighpassIIR, flt.designBandpassIIR, flt.designBandstopIIR,
            flt.firminphase),
        "Signal analysis (M32)": (
            ana.envspectrum, ana.refinepeaks, ana.tfridge, ana.vco, ana.isdouble, ana.issingle),
        "Wavelet (M32)": (ana.dwpt, ana.idwpt, ana.wfbm, ana.modwtcorr),
        "Predictive maintenance (M32)": (
            pm.bearingFaultBands, pm.gearMeshFaultBands, pm.faultBandMetrics, pm.convertVibration,
            pm.bhattacharyyaDistance, pm.relativeEntropy, pm.mcc),
    }
