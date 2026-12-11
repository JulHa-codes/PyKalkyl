"""M22 signal, image, wavelet, and audio command groups."""

from . import audio_analysis, image_region_tools_m22, image_sampling
from . import signal_alignment, signal_models, spectral_bandwidth
from . import wavelet_coefficient_tools_m22, wavelet_filter_tools_m22


def numeric_signal_image_groups():
    return {
        "Signal processing": (
            signal_alignment.alignsignals, signal_alignment.dtw, signal_alignment.shiftdata,
            signal_alignment.unshiftdata, signal_alignment.seqperiod,
            signal_alignment.binmask2sigroi, signal_alignment.sigroi2binmask,
            signal_models.arcov, signal_models.armcov, signal_models.corrmtx,
            signal_models.firtype, signal_models.gmonopuls, signal_models.interp,
            signal_models.latcfilt, signal_models.lsf2poly, signal_models.poly2lsf,
            signal_models.residuez, signal_models.sos2cell, signal_models.cell2sos,
            signal_models.tf2zpk, spectral_bandwidth.meanfreq, spectral_bandwidth.medfreq,
            spectral_bandwidth.obw, spectral_bandwidth.powerbw, spectral_bandwidth.freqoctspace,
        ),
        "Image processing": (
            image_region_tools_m22.boundarymask, image_region_tools_m22.circles2mask,
            image_region_tools_m22.grayconnected, image_region_tools_m22.imkeepborder,
            image_region_tools_m22.modefilt, image_region_tools_m22.imhistmatch,
            image_region_tools_m22.imhistmatchn, image_region_tools_m22.lab2double,
            image_region_tools_m22.lab2uint16, image_region_tools_m22.lab2uint8,
            image_region_tools_m22.whitepoint, image_sampling.impixel,
            image_sampling.improfile, image_sampling.impyramid, image_sampling.reducepoly,
            image_sampling.phantom,
        ),
        "Wavelet": (
            wavelet_filter_tools_m22.wextend, wavelet_coefficient_tools_m22.wentropy,
            wavelet_coefficient_tools_m22.wnoisest, wavelet_coefficient_tools_m22.wthcoef,
            wavelet_coefficient_tools_m22.wthcoef2, wavelet_coefficient_tools_m22.thselect,
            wavelet_filter_tools_m22.orthfilt, wavelet_filter_tools_m22.dbaux,
            wavelet_filter_tools_m22.dbwavf, wavelet_filter_tools_m22.symwavf,
            wavelet_filter_tools_m22.coifwavf, wavelet_filter_tools_m22.dyaddown,
            wavelet_filter_tools_m22.dyadup, wavelet_filter_tools_m22.biorfilt,
            wavelet_filter_tools_m22.isorthwfb, wavelet_filter_tools_m22.isbiorthwfb,
        ),
        "Audio": (
            audio_analysis.bw2octavebw, audio_analysis.octavebw2bw, audio_analysis.octavebw2q,
            audio_analysis.q2octavebw, audio_analysis.phon2sone, audio_analysis.sone2phon,
            audio_analysis.sisnr, audio_analysis.audioresample,
        ),
    }
