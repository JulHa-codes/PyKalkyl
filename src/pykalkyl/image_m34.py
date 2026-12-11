"""M34 image processing, computer vision, point-cloud and medical-imaging commands."""

from .image_cloud_m34 import (clusterConnectedFaces, detectISSFeatures, eigenFeature, extractEigenFeatures,
                              extractFPFHFeatures, findPointsInCylinder, pcclusterprops, pcfitcuboid, pcmatchfeatures,
                              pcregisterfgr, pcsegplanes, segmentGroundSMRF, smoothSurfaceMesh, surfaceMesh)
from .image_enhance_m34 import (activecontour, blendexposure, deconvblind, fibermetric, fwind1, fwind2, imattributes,
                                imfuse, imlocalbrighten, imreducehaze, inpaintCoherent, localcontrast, locallapfilt,
                                maxhessiannorm, montage, rgbwide2ycbcr, tonemap, ycbcr2rgbwide)
from .image_features_m34 import (BRISKPoints, KAZEPoints, ORBPoints, SIFTPoints, SURFPoints, binaryFeatures,
                                 cornerPoints, detectBRISKFeatures, detectKAZEFeatures, detectMSERFeatures,
                                 detectORBFeatures, detectSIFTFeatures, detectSURFFeatures, extractFeatures)
from .image_medical_m34 import (anomalyDetectionMetrics, caliper, densityMap, extractpatches, fitangle, fitcircle,
                                intensityFeatures, jitterIntensity, matchshape, percentileNormalizer, radiomics,
                                shapeFeatures, textureFeatures)
from .image_register_m34 import (MattesMutualInformation, MeanSquares, OnePlusOneEvolutionary,
                                 RegularStepGradientDescent, cpcorr, empiricalLine, flatField, iarr, imregconfig,
                                 imregdemons, imregister, imregmoment, imregmtb, imregtform, ppi, randomAffine2d,
                                 randomAffine3d, subtractDarkPixel)
from .image_vision_m34 import (compareTrajectories, disparitySGM, estimateStereoRectification, fisheyeIntrinsics,
                               imfindcircles, mAPObjectDetectionMetric, opticalFlowFarneback, opticalFlowHS,
                               opticalFlowLK, randrot, roialign, semanticSegmentationMetrics, undistortFisheyePoints)


def numeric_image_m34_groups():
    return {
        "Image filters and enhancement (M34)": (
            fibermetric, maxhessiannorm, fwind1, fwind2, locallapfilt, localcontrast, blendexposure, imreducehaze,
            imlocalbrighten, tonemap, deconvblind, inpaintCoherent, activecontour),
        "Image composition and conversion (M34)": (montage, imfuse, imattributes, rgbwide2ycbcr, ycbcr2rgbwide),
        "Image registration (M34)": (
            cpcorr, imregmtb, imregdemons, imregconfig, MeanSquares, MattesMutualInformation,
            RegularStepGradientDescent, OnePlusOneEvolutionary, imregtform, imregister, imregmoment, randomAffine2d,
            randomAffine3d),
        "Spectral cube preprocessing (M34)": (subtractDarkPixel, iarr, flatField, empiricalLine, ppi),
        "Feature detection and description (M34)": (
            detectSURFFeatures, detectSIFTFeatures, detectORBFeatures, detectBRISKFeatures, detectKAZEFeatures,
            detectMSERFeatures, extractFeatures, cornerPoints, SURFPoints, SIFTPoints, BRISKPoints, KAZEPoints,
            ORBPoints, binaryFeatures),
        "Motion, stereo and camera geometry (M34)": (
            imfindcircles, opticalFlowHS, opticalFlowLK, opticalFlowFarneback, disparitySGM,
            estimateStereoRectification, randrot, fisheyeIntrinsics, undistortFisheyePoints, roialign),
        "Vision evaluation metrics (M34)": (compareTrajectories, semanticSegmentationMetrics, mAPObjectDetectionMetric),
        "Point cloud features and registration (M34)": (
            eigenFeature, extractEigenFeatures, detectISSFeatures, extractFPFHFeatures, pcmatchfeatures,
            pcregisterfgr, findPointsInCylinder, pcsegplanes, pcclusterprops, pcfitcuboid, segmentGroundSMRF),
        "Triangle meshes (M34)": (surfaceMesh, smoothSurfaceMesh, clusterConnectedFaces),
        "Medical volume features (M34)": (
            intensityFeatures, shapeFeatures, textureFeatures, radiomics, jitterIntensity),
        "Visual inspection measurements (M34)": (
            fitcircle, fitangle, caliper, matchshape, percentileNormalizer, extractpatches, densityMap,
            anomalyDetectionMetrics),
    }
