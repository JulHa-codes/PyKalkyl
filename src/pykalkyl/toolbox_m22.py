"""Numerical commands introduced in M22."""

from . import array_tools, elementary_math, matrix_algebra
from .toolbox_m22_signal_image import numeric_signal_image_groups
from .toolbox_m22_statistics import numeric_statistics_groups


def numeric_m22_groups():
    return {
        "Elementary math": (
            elementary_math.sind, elementary_math.cosd, elementary_math.tand,
            elementary_math.asind, elementary_math.acosd, elementary_math.atand, elementary_math.atan2d,
            elementary_math.sinpi, elementary_math.cospi, elementary_math.deg2rad, elementary_math.rad2deg,
            elementary_math.hypot, elementary_math.pow2, elementary_math.nextpow2, elementary_math.nthroot,
            elementary_math.reallog, elementary_math.realsqrt, elementary_math.realpow,
            elementary_math.expm1, elementary_math.log1p,
        ),
        "Arrays": (
            array_tools.length, array_tools.ndims, array_tools.isempty, array_tools.isscalar,
            array_tools.isvector, array_tools.isrow, array_tools.iscolumn, array_tools.ismatrix,
            array_tools.allfinite, array_tools.anynan, array_tools.squeeze, array_tools.permute,
            array_tools.ipermute, array_tools.shiftdim, array_tools.circshift, array_tools.flip,
            array_tools.fliplr, array_tools.flipud, array_tools.rot90, array_tools.repelem,
            array_tools.repmat, array_tools.sub2ind, array_tools.ind2sub, array_tools.find,
            array_tools.nnz, array_tools.nonzeros,
        ),
        "Linear algebra": (
            matrix_algebra.chol, matrix_algebra.lu, matrix_algebra.qr, matrix_algebra.eig,
            matrix_algebra.svd, matrix_algebra.pinv, matrix_algebra.inv, matrix_algebra.det,
            matrix_algebra.rank, matrix_algebra.norm, matrix_algebra.cond, matrix_algebra.rcond,
            matrix_algebra.trace, matrix_algebra.null, matrix_algebra.orth, matrix_algebra.rref,
            matrix_algebra.tril, matrix_algebra.triu, matrix_algebra.blkdiag, matrix_algebra.cross,
            matrix_algebra.dot, matrix_algebra.vecnorm, matrix_algebra.kron, matrix_algebra.diag,
        ),
        **numeric_signal_image_groups(),
        **numeric_statistics_groups(),
    }
