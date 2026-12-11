"""Communications, signal, and imaging commands introduced in M24."""

from . import (
    communications_codes_m24 as codes,
    communications_waveforms_m24 as waveforms,
    image_color_layout_m24 as color,
    image_projection_m24 as projection,
    signal_pulses_m24 as pulses,
)


def numeric_signal_imaging_m24_groups():
    return {
        "Communications": (
            waveforms.ammod, waveforms.amdemod, waveforms.fmmod, waveforms.fmdemod,
            waveforms.pmmod, waveforms.pmdemod, waveforms.bsc, waveforms.wgn,
            waveforms.randsrc, waveforms.randerr, waveforms.modnorm, waveforms.frequencyOffset,
            waveforms.zadoffChuSeq, waveforms.quantiz, waveforms.iqimbal, waveforms.iqcoef2imbal,
            waveforms.iqimbal2coef, codes.hex2poly, codes.oct2dec, codes.oct2poly, codes.distspec,
            codes.iscatastrophic, codes.mask2shift, codes.shift2mask, waveforms.noisebw,
        ),
        "Signal processing": (
            pulses.filter2, pulses.pulstran, pulses.statelevels, pulses.risetime, pulses.falltime,
            pulses.midcross, pulses.pulsewidth, pulses.pulseperiod, pulses.pulsesep, pulses.dutycycle,
            pulses.overshoot, pulses.undershoot, pulses.slewrate, pulses.isfir,
        ),
        "Image processing": (
            projection.hough, projection.houghpeaks, projection.radon, projection.iradon,
            color.colorangle, color.deltaE, color.axes2pix, color.jitterColorHSV,
            color.spaceToDepth, color.depthToSpace, color.bfscore,
        ),
    }
