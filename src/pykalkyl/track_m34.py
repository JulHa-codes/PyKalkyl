"""M34 aggregator: radar, SAR, array processing, polarization, rotation, tracking and trajectory commands."""

from . import (track_array_m34 as arr, track_assign_m34 as asg, track_motion_m34 as mot, track_radar_m34 as rad,
               track_sar_m34 as sar)


def numeric_track_m34_groups():
    return {
        "Radar equations and detection (M34)": (
            rad.radareqsearchsnr, rad.radareqsearchrng, rad.radareqsearchpap, sar.radareqsarsnr, sar.radareqsarrng,
            sar.radareqsarpow, rad.solidangle, rad.beamloss, rad.matchinggain, rad.stcfactor, rad.beamdwellfactor,
            rad.detectability, rad.binaryintloss, rad.rocinterp),
        "Radar propagation geometry (M34)": (
            rad.depressionang, rad.grazingang, rad.effearthradius, rad.horizonrange, rad.height2range,
            rad.range2height, rad.height2el, rad.el2height, rad.height2grndrange, rad.grnd2slantrange,
            rad.slant2grndrange, rad.grnd2slantrngres, rad.slant2grndrngres, rad.refractionexp, rad.surfclutterrcs),
        "SAR imaging geometry (M34)": (
            sar.sarazres, sar.sarintang, sar.sarinttime, sar.sarlen, sar.sarprf, sar.sarmaxswath, sar.sarminaperture,
            sar.sarchirprate, sar.sarbeamwidth, sar.sarpointdopbw, sar.sarscenedopbw),
        "Beamforming and array analysis (M34)": (
            arr.cbfweights, arr.mvdrweights, arr.lcmvweights, arr.nullweights, arr.slcweights, arr.taylortaperc,
            arr.sensorcov, arr.whiteningmat, arr.ap2beamwidth, arr.beamwidth2ap, arr.beamwidth2gain, arr.musicdoa,
            arr.gccphat, arr.ambgfun, arr.radialspeed, arr.noisefigure),
        "Polarization (M34)": (arr.polratio, arr.pol2circpol, arr.circpol2pol, arr.polellip, arr.stokes, arr.polloss),
        "Quaternion rotation helpers (M34)": (
            mot.rotatepoint, mot.rotateframe, mot.rotmat, mot.rotvec, mot.rotvecd, mot.eulerd, mot.meanrot, mot.slerp),
        "Tracking motion models (M34)": (
            mot.ctrv, mot.ctrvjac, mot.ctrvmeas, mot.ctrvmeasjac, mot.singer, mot.singerjac, mot.singermeas,
            mot.singermeasjac, mot.singerProcessNoise),
        "Track fusion and assignment (M34)": (
            asg.fusecovint, asg.assignmunkres, asg.assignjv, asg.assignauction, asg.assignkbest),
        "Polynomial trajectories (M34)": (asg.minjerkpolytraj, asg.minsnappolytraj),
    }
