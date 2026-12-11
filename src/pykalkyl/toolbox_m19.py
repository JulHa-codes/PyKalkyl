"""Additional numeric commands for M19."""

from . import audio_features
from . import audio_scales
from . import communications_block_codes
from . import communications_pulses
from . import control_estimation
from . import control_realizations
from . import econometric_covariance
from . import econometric_filters
from . import econometric_series
from . import econometric_stationarity
from . import econometric_tests
from . import financial_cashflows
from . import financial_options
from . import image_regions
from . import image_spatial
from . import mapping_geodesy
from . import point_cloud
from . import robotics_trajectories
from . import signal_advanced_spectra
from . import signal_distortion
from . import signal_identification
from . import signal_quantization
from . import statistical_additional_moments
from . import statistical_classification
from . import statistical_feature_selection
from . import statistical_group_tests
from . import statistical_multinomial
from . import statistical_resampling
from . import vision_camera
from . import wavelet_haar
from . import wavelet_samples
from . import wavelet_stationary


def numeric_m19_groups():
    return {
        "Signal processing": (
            signal_identification.prony, signal_identification.stmcb, signal_identification.invfreqz,
            signal_identification.invfreqs, signal_identification.tf2latc, signal_identification.latc2tf,
            signal_advanced_spectra.dpss, signal_advanced_spectra.pmtm, signal_advanced_spectra.plomb,
            signal_distortion.snr, signal_distortion.sinad, signal_distortion.thd, signal_distortion.sfdr,
            signal_distortion.instfreq, signal_distortion.zerocrossrate,
            signal_quantization.uencode, signal_quantization.udecode,
            audio_features.spectralFlatness,
        ),
        "Wavelet": (
            wavelet_haar.haart, wavelet_haar.ihaart, wavelet_haar.haart2, wavelet_haar.ihaart2,
            wavelet_stationary.modwt, wavelet_stationary.imodwt, wavelet_stationary.modwtmra,
            wavelet_stationary.swt, wavelet_stationary.iswt, wavelet_stationary.swt2,
            wavelet_stationary.iswt2,
            wavelet_samples.wnoise,
        ),
        "Communications": (
            communications_pulses.compand, communications_pulses.helintrlv,
            communications_pulses.heldeintrlv, communications_pulses.rectpulse,
            communications_pulses.intdump,
            communications_block_codes.hammgen, communications_block_codes.gen2par,
            communications_block_codes.syndtable, communications_block_codes.cyclpoly,
            communications_block_codes.cyclgen,
        ),
        "Audio": (
            audio_scales.hz2mel, audio_scales.mel2hz, audio_scales.hz2bark, audio_scales.bark2hz,
            audio_scales.hz2erb, audio_scales.erb2hz,
            audio_features.melSpectrogram, audio_features.mfcc, audio_features.spectralCentroid,
            audio_features.spectralRolloffPoint,
        ),
        "Image processing": (
            image_spatial.transltform2d, image_spatial.transltform3d, image_spatial.outputLimits,
            image_spatial.affineOutputView, image_spatial.worldToIntrinsic,
            image_spatial.intrinsicToWorld, image_spatial.contains, image_spatial.worldToSubscript,
            image_spatial.centerCropWindow2d, image_spatial.centerCropWindow3d, image_spatial.imcrop3,
            image_spatial.imresize3,
            image_regions.poly2mask, image_regions.regionfill, image_regions.roifilt2,
            image_regions.bwconvhull, image_regions.regionprops3, image_regions.imoverlay,
            image_regions.deconvlucy, image_regions.deconvreg, image_regions.rgb2ntsc,
            image_regions.ntsc2rgb,
        ),
        "Computer vision": (
            vision_camera.cameraIntrinsics, vision_camera.cameraProjection,
            vision_camera.estimateCameraProjection, vision_camera.world2img, vision_camera.img2world2d,
            vision_camera.undistortPoints, vision_camera.triangulate, vision_camera.extr2pose,
            vision_camera.pose2extr, vision_camera.cameraIntrinsicsFromOpenCV,
            vision_camera.stereoAnaglyph, vision_camera.epipolarLine, vision_camera.lineToBorderPoints,
            point_cloud.pcfromdepth,
        ),
        "Point cloud": (
            point_cloud.pointCloud, point_cloud.select, point_cloud.removeInvalidPoints,
            point_cloud.findNearestNeighbors, point_cloud.findNeighborsInRadius,
            point_cloud.findPointsInROI, point_cloud.pcdownsample, point_cloud.pctransform,
            point_cloud.pcmerge, point_cloud.pcnormals, point_cloud.pcdenoise, point_cloud.pcsegdist,
            point_cloud.pcfitplane, point_cloud.pcfitsphere,
        ),
        "Statistics": (
            statistical_multinomial.mnpdf, statistical_multinomial.mnrnd, statistical_multinomial.hygepdf,
            statistical_multinomial.hygecdf, statistical_multinomial.hygeinv,
            statistical_multinomial.hygernd, statistical_multinomial.hygestat,
            statistical_additional_moments.lognstat, statistical_additional_moments.wblstat,
            statistical_additional_moments.unifstat, statistical_additional_moments.raylstat,
            statistical_additional_moments.geostat, statistical_additional_moments.nbinstat,
            statistical_group_tests.chi2gof, statistical_group_tests.runstest,
            statistical_group_tests.vartestn, statistical_group_tests.ansaribradley,
            statistical_group_tests.friedman, statistical_group_tests.anova2,
            statistical_resampling.bootstrp, statistical_resampling.bootci,
            statistical_resampling.jackknife, statistical_resampling.cvpartition,
            statistical_resampling.crossval,
            statistical_classification.fitcknn, statistical_classification.fitcnb,
            statistical_classification.fitcdiscr,
            statistical_feature_selection.sequentialfs, statistical_feature_selection.pcares,
        ),
        "Econometrics": (
            econometric_series.autocorr, econometric_series.parcorr, econometric_series.crosscorr,
            econometric_series.lagmatrix, econometric_series.price2ret, econometric_series.ret2price,
            econometric_tests.lbqtest, econometric_tests.archtest, econometric_tests.lratiotest,
            econometric_tests.lmtest, econometric_tests.waldtest, econometric_tests.aicbic,
            econometric_stationarity.adftest, econometric_stationarity.kpsstest,
            econometric_stationarity.vratiotest,
            econometric_filters.arma2ma, econometric_filters.arma2ar, econometric_filters.hpfilter,
            econometric_filters.bkfilter, econometric_filters.cffilter,
            econometric_covariance.hac,
        ),
        "Mapping": (
            mapping_geodesy.wgs84Ellipsoid, mapping_geodesy.referenceEllipsoid,
            mapping_geodesy.referenceSphere, mapping_geodesy.ecef2geodetic, mapping_geodesy.geodetic2ecef,
            mapping_geodesy.ecef2enu, mapping_geodesy.enu2ecef, mapping_geodesy.ecef2ned,
            mapping_geodesy.ned2ecef, mapping_geodesy.enu2aer, mapping_geodesy.aer2enu,
            mapping_geodesy.ned2aer, mapping_geodesy.aer2ned, mapping_geodesy.geodetic2enu,
            mapping_geodesy.enu2geodetic, mapping_geodesy.geodetic2ned, mapping_geodesy.ned2geodetic,
            mapping_geodesy.geodetic2aer, mapping_geodesy.aer2geodetic, mapping_geodesy.ecef2enuv,
            mapping_geodesy.enu2ecefv, mapping_geodesy.ecefOffset,
        ),
        "Control system": (
            control_estimation.kalman, control_estimation.lqgreg, control_estimation.lqi,
            control_realizations.augstate, control_realizations.xperm, control_realizations.balred,
            control_realizations.rss, control_realizations.drss, control_realizations.sminreal,
            control_realizations.modred, control_realizations.gensig,
        ),
        "Robotics system": (
            robotics_trajectories.cubicpolytraj, robotics_trajectories.quinticpolytraj,
            robotics_trajectories.trapveltraj, robotics_trajectories.rottraj,
            robotics_trajectories.transformtraj, robotics_trajectories.bsplinepolytraj,
        ),
        "Financial": (
            financial_options.blsprice, financial_options.blsdelta, financial_options.blsgamma,
            financial_options.blsvega, financial_options.blstheta, financial_options.blsrho,
            financial_options.blslambda, financial_options.blsimpv,
            financial_cashflows.pvvar, financial_cashflows.fvvar, financial_cashflows.irr,
        ),
    }
