"""Registration of additional numeric toolbox workflows."""

from . import communications_crc
from . import communications_interleave
from . import communications_trellis
from . import control_design_extensions
from . import control_stepinfo
from . import curve_models
from . import curve_spline_extensions
from . import image_binary
from . import image_registration
from . import image_restoration
from . import robotics_transforms
from . import signal_ar
from . import signal_band_filters
from . import signal_measurements
from . import signal_response
from . import statistical_count_inference
from . import statistical_descriptive
from . import statistical_glm
from . import statistical_groups
from . import statistical_moments
from . import statistical_multivariate
from . import statistical_neighbors
from . import statistical_noncentral
from . import statistical_sampling
from . import vision_geometry
from . import wavelet
from . import wavelet_image


def numeric_workflow_groups():
    return {
        "Signal processing": (
            signal_band_filters.lowpass, signal_band_filters.highpass, signal_band_filters.bandpass,
            signal_band_filters.bandstop, signal_band_filters.kaiserord,
            signal_ar.levinson, signal_ar.lpc, signal_ar.aryule, signal_ar.arburg, signal_ar.pyulear,
            signal_ar.pburg, signal_ar.pmcov, signal_ar.pcov,
            signal_measurements.db2pow, signal_measurements.pow2db, signal_measurements.peak2peak,
            signal_measurements.peak2rms, signal_measurements.rssq, signal_measurements.enbw,
            signal_measurements.iscola, signal_measurements.buffer, signal_measurements.fftfilt,
            signal_response.impz, signal_response.stepz, signal_response.impzlength,
            signal_response.phasez, signal_response.phasedelay, signal_response.zerophase,
        ),
        "Wavelet": (
            wavelet.wfilters, wavelet.qmf, wavelet.wmaxlev, wavelet.dwt, wavelet.idwt, wavelet.wavedec,
            wavelet.waverec, wavelet.appcoef, wavelet.detcoef, wavelet.wrcoef, wavelet.wenergy,
            wavelet.wthresh, wavelet.wkeep, wavelet.wcodemat,
            wavelet_image.dwt2, wavelet_image.idwt2, wavelet_image.wavedec2, wavelet_image.waverec2,
            wavelet_image.appcoef2, wavelet_image.detcoef2, wavelet_image.wrcoef2, wavelet_image.wenergy2,
        ),
        "Image processing": (
            image_registration.imref2d, image_registration.imref3d, image_registration.affinetform2d,
            image_registration.affinetform3d, image_registration.projtform2d,
            image_registration.rigidtform2d, image_registration.rigidtform3d,
            image_registration.simtform2d, image_registration.simtform3d,
            image_registration.fitgeotform2d, image_registration.transformPointsForward,
            image_registration.transformPointsInverse, image_registration.invert,
            image_registration.imwarp, image_registration.imregcorr,
            image_restoration.dct2, image_restoration.idct2, image_restoration.dctmtx,
            image_restoration.psf2otf, image_restoration.otf2psf, image_restoration.deconvwnr,
            image_restoration.imnoise, image_restoration.imflatfield, image_restoration.mean2,
            image_restoration.std2, image_restoration.corr2, image_restoration.fspecial3,
            image_restoration.edgetaper,
            image_binary.conndef, image_binary.bweuler, image_binary.bwpropfilt, image_binary.bwareafilt,
            image_binary.bwdistgeodesic, image_binary.labelmatrix, image_binary.bwlabeln,
            image_binary.bwlookup, image_binary.makelut, image_binary.imgradient3,
            image_binary.imgradientxyz, image_binary.bwmorph3, image_binary.bwpack, image_binary.bwunpack,
        ),
        "Computer vision": (
            vision_geometry.bboxOverlapRatio, vision_geometry.bbox2points, vision_geometry.bboxresize,
            vision_geometry.bboxcrop, vision_geometry.bboxwarp, vision_geometry.selectStrongestBbox,
            vision_geometry.selectStrongestBboxMulticlass, vision_geometry.estimateFundamentalMatrix,
        ),
        "Statistics": (
            statistical_descriptive.geomean, statistical_descriptive.harmmean,
            statistical_descriptive.trimmean, statistical_descriptive.moment,
            statistical_descriptive.skewness, statistical_descriptive.kurtosis,
            statistical_descriptive.corr, statistical_descriptive.partialcorr,
            statistical_descriptive.corrcov, statistical_descriptive.cholcov,
            statistical_descriptive.nearcorr,
            statistical_multivariate.mvnpdf, statistical_multivariate.mvncdf,
            statistical_multivariate.mvnrnd, statistical_multivariate.mvtpdf,
            statistical_multivariate.mvtcdf, statistical_multivariate.mvtrnd,
            statistical_noncentral.ncx2pdf, statistical_noncentral.ncx2cdf,
            statistical_noncentral.ncx2inv, statistical_noncentral.nctpdf, statistical_noncentral.nctcdf,
            statistical_noncentral.nctinv, statistical_noncentral.ncfpdf, statistical_noncentral.ncfcdf,
            statistical_noncentral.ncfinv,
            statistical_moments.betastat, statistical_moments.gamstat, statistical_moments.normstat,
            statistical_moments.expstat, statistical_moments.binostat, statistical_moments.poisstat,
            statistical_neighbors.pdist2, statistical_neighbors.knnsearch,
            statistical_neighbors.rangesearch, statistical_neighbors.mahal,
            statistical_groups.grp2idx, statistical_groups.dummyvar, statistical_groups.tabulate,
            statistical_groups.grpstats, statistical_groups.confusionmat, statistical_groups.perfcurve,
            statistical_sampling.randsample, statistical_sampling.datasample,
            statistical_count_inference.binofit, statistical_count_inference.poissfit,
            statistical_count_inference.ztest, statistical_count_inference.fishertest,
            statistical_glm.glmfit, statistical_glm.glmval,
        ),
        "Communications": (
            communications_crc.crcConfig, communications_crc.crcGenerate, communications_crc.crcDetect,
            communications_interleave.intrlv, communications_interleave.deintrlv,
            communications_interleave.matintrlv, communications_interleave.matdeintrlv,
            communications_interleave.randintrlv, communications_interleave.randdeintrlv,
            communications_interleave.de2bi, communications_interleave.bi2de,
            communications_trellis.poly2trellis, communications_trellis.istrellis,
            communications_trellis.convenc, communications_trellis.vitdec,
        ),
        "Control system": (
            control_design_extensions.d2d, control_design_extensions.hsvd,
            control_design_extensions.covar, control_design_extensions.esort,
            control_design_extensions.dsort, control_design_extensions.estim,
            control_design_extensions.reg, control_design_extensions.xelim,
            control_design_extensions.tzero,
            control_stepinfo.lsiminfo, control_stepinfo.stepinfo,
        ),
        "Curve fitting": (
            curve_models.fittype, curve_models.fit, curve_models.coeffnames, curve_models.coeffvalues,
            curve_models.confint, curve_models.predint,
            curve_spline_extensions.fn2fm, curve_spline_extensions.fntlr, curve_spline_extensions.fnmin,
            curve_spline_extensions.spaps,
        ),
        "Robotics system": (
            robotics_transforms.axang2quat, robotics_transforms.axang2rotm, robotics_transforms.eul2quat,
            robotics_transforms.eul2rotm, robotics_transforms.quat2axang, robotics_transforms.quat2eul,
            robotics_transforms.quat2rotm, robotics_transforms.rotm2axang, robotics_transforms.rotm2eul,
            robotics_transforms.rotm2quat, robotics_transforms.rotm2tform, robotics_transforms.tform2rotm,
            robotics_transforms.trvec2tform, robotics_transforms.tform2trvec,
        ),
    }
