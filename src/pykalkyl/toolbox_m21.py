"""Additional numerical commands for M21."""

from . import aerospace_rotations
from . import audio_descriptors
from . import image_texture
from . import image_volume_tools
from . import mapping_angles
from . import rf_networks
from . import signal_matrix_transforms
from . import signal_prediction
from . import statistical_extended_distributions


def numeric_m21_groups():
    return {
        "Statistics": (
            statistical_extended_distributions.gevcdf, statistical_extended_distributions.gevpdf,
            statistical_extended_distributions.gevinv, statistical_extended_distributions.gevrnd,
            statistical_extended_distributions.gevstat, statistical_extended_distributions.gpcdf,
            statistical_extended_distributions.gppdf, statistical_extended_distributions.gpinv,
            statistical_extended_distributions.gprnd, statistical_extended_distributions.gpstat,
            statistical_extended_distributions.unidcdf, statistical_extended_distributions.unidpdf,
            statistical_extended_distributions.unidinv, statistical_extended_distributions.unidrnd,
            statistical_extended_distributions.unidstat,
            statistical_extended_distributions.chi2stat, statistical_extended_distributions.fstat,
            statistical_extended_distributions.tstat, statistical_extended_distributions.evstat,
            statistical_extended_distributions.ncx2stat, statistical_extended_distributions.nctstat,
            statistical_extended_distributions.ncfstat, statistical_extended_distributions.ncx2rnd,
            statistical_extended_distributions.nctrnd, statistical_extended_distributions.ncfrnd,
            statistical_extended_distributions.evfit, statistical_extended_distributions.raylfit,
            statistical_extended_distributions.gamfit, statistical_extended_distributions.betafit,
            statistical_extended_distributions.normlike,
            statistical_extended_distributions.lognlike, statistical_extended_distributions.explike,
            statistical_extended_distributions.gamlike, statistical_extended_distributions.betalike,
            statistical_extended_distributions.evlike, statistical_extended_distributions.wbllike,
            statistical_extended_distributions.gevlike, statistical_extended_distributions.gplike,
        ),
        "RF": (
            rf_networks.abcd2h, rf_networks.abcd2s, rf_networks.abcd2y, rf_networks.abcd2z,
            rf_networks.h2abcd, rf_networks.h2g, rf_networks.h2s, rf_networks.h2y, rf_networks.h2z,
            rf_networks.g2h, rf_networks.s2abcd, rf_networks.s2h, rf_networks.s2s, rf_networks.s2t,
            rf_networks.s2y, rf_networks.s2z, rf_networks.t2s, rf_networks.y2abcd, rf_networks.y2h,
            rf_networks.y2s, rf_networks.y2z, rf_networks.z2abcd, rf_networks.z2h, rf_networks.z2s,
            rf_networks.z2y, rf_networks.z2gamma, rf_networks.gamma2z, rf_networks.vswr,
            rf_networks.stabilityk, rf_networks.stabilitymu, rf_networks.powergain,
            rf_networks.ispassive,
        ),
        "Mapping": (
            mapping_angles.deg2km, mapping_angles.deg2nm, mapping_angles.deg2sm,
            mapping_angles.km2deg, mapping_angles.km2nm, mapping_angles.km2rad,
            mapping_angles.km2sm, mapping_angles.nm2deg, mapping_angles.nm2km,
            mapping_angles.nm2rad, mapping_angles.nm2sm, mapping_angles.rad2km,
            mapping_angles.rad2nm, mapping_angles.rad2sm, mapping_angles.sm2deg,
            mapping_angles.sm2km, mapping_angles.sm2nm, mapping_angles.sm2rad,
            mapping_angles.wrapTo180, mapping_angles.wrapTo2Pi, mapping_angles.wrapTo360,
            mapping_angles.wrapToPi, mapping_angles.earthRadius, mapping_angles.axes2ecc,
            mapping_angles.ecc2flat, mapping_angles.ecc2n, mapping_angles.flat2ecc,
            mapping_angles.n2ecc, mapping_angles.geocentricLatitude,
            mapping_angles.geodeticLatitudeFromGeocentric, mapping_angles.parametricLatitude,
            mapping_angles.geodeticLatitudeFromParametric, mapping_angles.degrees2dm,
            mapping_angles.degrees2dms, mapping_angles.dm2degrees, mapping_angles.dms2degrees,
            mapping_angles.antipode, mapping_angles.distance, mapping_angles.azimuth,
            mapping_angles.reckon,
        ),
        "Aerospace": (
            aerospace_rotations.angle2dcm, aerospace_rotations.angle2quat,
            aerospace_rotations.angle2rod, aerospace_rotations.dcm2angle,
            aerospace_rotations.dcm2quat, aerospace_rotations.dcm2rod,
            aerospace_rotations.quat2angle, aerospace_rotations.quat2dcm,
            aerospace_rotations.quat2rod, aerospace_rotations.quatconj,
            aerospace_rotations.quatdivide, aerospace_rotations.quatexp,
            aerospace_rotations.quatinv, aerospace_rotations.quatlog, aerospace_rotations.quatmod,
            aerospace_rotations.quatmultiply, aerospace_rotations.quatnorm,
            aerospace_rotations.quatnormalize, aerospace_rotations.quatpower,
            aerospace_rotations.quatrotate, aerospace_rotations.rod2angle,
            aerospace_rotations.rod2dcm, aerospace_rotations.rod2quat,
            aerospace_rotations.dcmecef2ned,
        ),
        "Signal processing": (
            signal_matrix_transforms.cceps, signal_matrix_transforms.cconv,
            signal_matrix_transforms.convmtx, signal_matrix_transforms.czt,
            signal_matrix_transforms.db, signal_matrix_transforms.dftmtx,
            signal_matrix_transforms.digitrevorder, signal_matrix_transforms.bitrevorder,
            signal_matrix_transforms.fwht, signal_matrix_transforms.ifwht,
            signal_matrix_transforms.icceps, signal_matrix_transforms.medfilt1,
            signal_matrix_transforms.rceps, signal_matrix_transforms.rectpuls,
            signal_matrix_transforms.tripuls, signal_matrix_transforms.xcorr2,
            signal_prediction.eqtflength, signal_prediction.filternorm,
            signal_prediction.gaussdesign, signal_prediction.freqs, signal_prediction.sos2ss,
            signal_prediction.polyscale, signal_prediction.polystab, signal_prediction.ac2poly,
            signal_prediction.ac2rc, signal_prediction.poly2ac, signal_prediction.poly2rc,
            signal_prediction.rc2ac, signal_prediction.rc2poly, signal_prediction.rc2lar,
            signal_prediction.lar2rc, signal_prediction.is2rc, signal_prediction.rc2is,
            signal_prediction.schurrc, signal_prediction.rlevinson, signal_prediction.ss2sos,
        ),
        "Audio": (
            audio_descriptors.spectralCrest, audio_descriptors.spectralDecrease,
            audio_descriptors.spectralEntropy, audio_descriptors.spectralFlux,
            audio_descriptors.spectralKurtosis, audio_descriptors.spectralSkewness,
            audio_descriptors.spectralSlope, audio_descriptors.spectralSpread,
            audio_descriptors.audioDelta, audio_descriptors.dBov,
        ),
        "Image processing": (
            image_texture.checkerboard, image_texture.col2im, image_texture.im2col,
            image_texture.grayslice, image_texture.graycomatrix, image_texture.graycoprops,
            image_texture.imapplymatrix, image_texture.intlut, image_texture.convmtx2,
            image_texture.imsplit, image_texture.roicolor,
            image_volume_tools.bwarea, image_volume_tools.bwhitmiss, image_volume_tools.bwselect3,
            image_volume_tools.bwvolumefilt, image_volume_tools.cc2bw, image_volume_tools.edge3,
            image_volume_tools.label2idx, image_volume_tools.medfilt3,
            image_volume_tools.imtranslate,
        ),
    }
