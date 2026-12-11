"""M32 image processing, computer vision, point-cloud and medical-imaging commands."""

from .image_cloud_m32 import (cuboidModel, cylinderModel, pc2dem, pcbin, pcdistance, pcfitcylinder, pcmedian,
                              planeModel, scanContextDescriptor, sphereModel, transformScan)
from .image_color_m32 import (chromadapt, decorrstretch, demosaic, illumgray, illumpca, illumwhite, imblend,
                              planar2raw, raw2planar, rgb2ind, rgbwide2xyz, xyz2rgbwide)
from .image_filter_m32 import fsamp2, gabor, imgaborfilt, imrotate3, multissim, multissim3, obliqueslice, specklefilt
from .image_seg_m32 import (bwferet, bwpropfilt3, bwskel, bwtraceboundary, gradientweight, graydiffweight, graydist,
                            imsegfmm, imsegkmeans, imsegkmeans3, superpixels)
from .image_spectral_m32 import anomalyRX, hypermnf, hyperpca, nfindr
from .image_vision_m32 import (bboxPrecisionRecall, cameraIntrinsicsToOpenCV, disparityBM, estgeotform3d,
                               estimateAnchorBoxes, estimateEssentialMatrix, estimateExtrinsics, estrelpose,
                               estworldpose, fitgeotform3d, isEpipoleInImage, matchFeaturesInRadius,
                               patternWorldPoints, projectLidarPointsOnImage, segmentationConfusionMatrix,
                               triangulateMultiview)


def numeric_image_m32_groups():
    return {
        "Image segmentation and regions": (
            bwtraceboundary, bwferet, bwskel, bwpropfilt3, graydist, gradientweight, graydiffweight, imsegfmm,
            imsegkmeans, imsegkmeans3, superpixels),
        "Image color and sensor": (
            illumgray, illumwhite, illumpca, chromadapt, rgbwide2xyz, xyz2rgbwide, decorrstretch, rgb2ind,
            demosaic, raw2planar, planar2raw, imblend),
        "Image filters and volumes": (
            gabor, imgaborfilt, fsamp2, imrotate3, obliqueslice, specklefilt, multissim, multissim3),
        "Hyperspectral": (anomalyRX, hyperpca, hypermnf, nfindr),
        "Computer vision geometry": (
            estimateEssentialMatrix, estrelpose, triangulateMultiview, estimateExtrinsics, estworldpose,
            fitgeotform3d, estgeotform3d, isEpipoleInImage, patternWorldPoints, cameraIntrinsicsToOpenCV,
            projectLidarPointsOnImage),
        "Computer vision matching and metrics": (
            disparityBM, matchFeaturesInRadius, bboxPrecisionRecall, estimateAnchorBoxes,
            segmentationConfusionMatrix),
        "Point cloud": (
            scanContextDescriptor, pcfitcylinder, pc2dem, pcdistance, pcbin, pcmedian, transformScan, cylinderModel, planeModel, sphereModel,
            cuboidModel),
    }
