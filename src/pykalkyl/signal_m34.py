"""M34 aggregator: spectra, wavelets, filters, audio, rotating machinery and predictive maintenance commands."""

from . import (signal_audio_m34 as aud, signal_filters_m34 as flt, signal_machinery_m34 as mach,
               signal_pm_m34 as pm, signal_spectral_m34 as spec, signal_wavelet_m34 as wav)


def numeric_signal_m34_groups():
    return {
        "Spectral and time-frequency analysis (M34)": (
            spec.pspectrum, spec.poctave, spec.xspectrogram, spec.modalfrf, spec.fsst, spec.ifsst, spec.hht,
            spec.tfmoment, spec.tfsmoment, spec.tftmoment, spec.cqt, spec.findsignal, spec.settlingtime,
            spec.srs, spec.toi),
        "Wavelet transforms (M34)": (
            wav.cwtfreqbounds, wav.cwt, wav.icwt, wav.wcoherence, wav.wsst, wav.iwsst, wav.lwt, wav.ilwt,
            wav.wpdec, wav.wpcoef, wav.wprcoef, wav.wprec, wav.besttree, wav.wdecenergy, wav.wfbmesti,
            wav.modwpt, wav.imodwpt, wav.matchingPursuit, wav.basisPursuit),
        "Filter design and application (M34)": (
            flt.sos2ctf, flt.zp2ctf, flt.ctf2zp, flt.ctffilt, flt.yulewalk, flt.designHalfbandIIR,
            flt.designMultirateFIR, flt.designFracDelayFIR, flt.firlp2hp, flt.iirpowcomp, flt.weightingFilter,
            flt.crossoverFilter, flt.octaveFilter, flt.octaveFilterBank, flt.gammatoneFilterBank),
        "Dynamic range processing (M34)": (flt.compressor, flt.limiter, flt.noiseGate),
        "Audio features and measurement (M34)": (
            aud.designAuditoryFilterBank, aud.cepstralCoefficients, aud.gtcc, aud.acousticSharpness,
            aud.splMeter, aud.loudnessMeter, aud.pitch, aud.harmonicRatio, aud.mnru, aud.rt60,
            aud.stretchAudio, aud.shiftPitch, aud.permutationInvariantSISNR, aud.underwaterSoundSpeed,
            aud.ambisonicEncoderMatrix, aud.ambisonicDecoderMatrix, aud.platonicSolidLoudspeakerLayout),
        "Rotating machinery (M34)": (
            mach.tachorpm, mach.orderspectrum, mach.tsa, mach.tsaregular, mach.tsaresidual, mach.tsadifference,
            mach.gearConditionMetrics),
        "Condition monitoring and recursive estimation (M34)": (
            pm.linearDegradationModel, pm.exponentialDegradationModel, pm.reliabilitySurvivalModel, pm.predictRUL,
            pm.findDiscord, pm.findMotif, pm.correlationDimension, pm.rocmetrics, pm.recursiveLS,
            pm.recursiveAR, pm.recursiveARX, pm.recursiveARMAX),
    }
