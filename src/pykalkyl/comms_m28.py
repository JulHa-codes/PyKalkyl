"""M28 communications, aerospace, RF, phased-array, robotics and navigation commands."""

from . import comms_aero_m28 as aero
from . import comms_array_m28 as array
from . import comms_gf_m28 as gf
from . import comms_rf_m28 as rf


def numeric_comms_m28_groups():
    return {
        "Communications": (
            gf.gfadd, gf.gfsub, gf.gfmul, gf.gfdiv, gf.gfconv, gf.gfdeconv, gf.gftrunc, gf.gfrank,
            gf.gflineq, gf.gffilter, gf.gfweight, gf.primpoly, gf.isprimitive, gf.gfprimdf, gf.bchnumerr,
            gf.lloyds, gf.dpcmenco, gf.dpcmdeco, gf.ssbmod, gf.ssbdemod, gf.apskmod, gf.apskdemod,
            gf.convintrlv, gf.convdeintrlv, array.cart2sphvec, array.sph2cartvec, array.fspl),
        "Aerospace": (
            aero.convlength, aero.convmass, aero.convtemp, aero.convpres, aero.convforce, aero.convvel,
            aero.convacc, aero.convang, aero.convangvel, aero.convangacc, aero.convdensity,
            aero.atmosisa, aero.atmoscoesa, aero.geocradius, aero.geod2geoc, aero.geoc2geod,
            aero.lla2ecef, aero.ecef2lla, aero.lla2flat, aero.flat2lla, aero.leapyear, aero.mjuliandate,
            aero.flowisentropic, aero.flownormalshock, aero.flowfanno, aero.flowrayleigh,
            aero.flowprandtlmeyer, aero.dcmbody2wind, aero.dcmbody2stability, aero.dcm2alphabeta,
            aero.quatinterp),
        "RF": (rf.gammain, rf.gammaout, rf.gammams, rf.gammaml, rf.cascadesparams, rf.deembedsparams,
               rf.passivity, rf.rlgc2s),
        "Phased array": (
            array.physconst, array.freq2wavelen, array.wavelen2freq, array.dop2speed, array.speed2dop,
            array.noisepow, array.systemp, array.range2time, array.time2range, array.bw2rangeres,
            array.rangeres2bw, array.range2beat, array.beat2range, array.fraunhoferdist,
            array.aperture2gain, array.gain2aperture, array.albersheim, array.val2ind, array.unigrid,
            array.azel2uv, array.uv2azel, array.phitheta2uv, array.uv2phitheta, array.azel2phitheta,
            array.phitheta2azel, array.steervec, array.rotx, array.roty, array.rotz),
        "Robotics system": (
            array.angdiff, array.axang2tform, array.eul2tform, array.quat2tform, array.tform2axang,
            array.tform2eul, array.tform2quat, array.cart2hom, array.hom2cart),
        "Navigation": (array.lla2enu, array.enu2lla, array.lla2ned, array.ned2lla),
    }
