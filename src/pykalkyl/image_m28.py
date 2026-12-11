"""M28 image processing, computer vision, medical-imaging and point-cloud commands."""

from .image_filters_m28 import (adapthisteq, applycform, applylut, bestblk, blockproc, bwulterode, colfilt,
                                freqz2, ftrans2, houghlines, imadjustn, imbilatfilt, imcolordiff,
                                imdiffusefilt, imguidedfilter, imnlmfilt, iptgetpref, iptsetpref, makecform,
                                ndvi, nlfilter, qtdecomp, qtgetblk, qtsetblk, rgb2lightness, roipoly,
                                watershed, xyz2double, xyz2uint16)
from .image_vision_m28 import (assignDetectionsToTracks, countEndmembersHFC, detectFASTFeatures,
                               detectHarrisFeatures, detectMinEigenFeatures, estgeotform2d,
                               estimateAbundanceLS, extractHOGFeatures, extractLBPFeatures, findbounds,
                               fliptform, generalizedDice, maketform, matchFeatures, pccat, pcregistericp,
                               removeContinuum, removeHiddenPoints, rotmat2vec3d, rotvec2mat3d, sam,
                               scanContextDistance, sid, sidsam, tformfwd, tforminv)


def numeric_image_m28_groups():
    return {
        "Image processing": (
            ndvi, rgb2lightness, xyz2double, xyz2uint16, imcolordiff, makecform, applycform, bestblk,
            qtdecomp, qtgetblk, qtsetblk, applylut, nlfilter, colfilt, blockproc, freqz2, ftrans2,
            imbilatfilt, imdiffusefilt, imguidedfilter, imnlmfilt, adapthisteq, imadjustn, watershed,
            houghlines, roipoly, bwulterode, iptgetpref, iptsetpref, maketform, tformfwd, tforminv,
            fliptform, findbounds, sam, sid, sidsam, estimateAbundanceLS, countEndmembersHFC,
            removeContinuum),
        "Computer vision": (
            detectHarrisFeatures, detectMinEigenFeatures, detectFASTFeatures, extractHOGFeatures,
            extractLBPFeatures, matchFeatures, assignDetectionsToTracks, generalizedDice, rotmat2vec3d,
            rotvec2mat3d, estgeotform2d),
        "Point cloud": (pcregistericp, pccat, scanContextDistance, removeHiddenPoints),
    }
