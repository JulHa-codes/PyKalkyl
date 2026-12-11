"""Numerical commands introduced in M24."""

from . import interpolation_m24 as interpolation
from . import iterative_m24 as iterative
from . import matrix_decompositions_m24 as matrices
from . import sparse_m24 as sparse
from .arrays_m24 import numeric_arrays_m24_groups
from .elementary_m24 import numeric_elementary_m24_groups
from .signal_imaging_m24 import numeric_signal_imaging_m24_groups


def numeric_m24_groups():
    groups = {
        "Interpolation": (
            interpolation.interp1, interpolation.interp2, interpolation.interp3,
            interpolation.interpn, interpolation.interpft, interpolation.pchip,
            interpolation.makima, interpolation.spline, interpolation.ppval,
            interpolation.mkpp, interpolation.unmkpp, interpolation.griddata,
            interpolation.griddatan, interpolation.scatteredInterpolant,
            interpolation.griddedInterpolant,
        ),
        "Sparse matrices": (
            sparse.sparse, sparse.full, sparse.issparse, sparse.speye,
            sparse.spdiags, sparse.spalloc, sparse.spconvert, sparse.spones,
            sparse.spfun, sparse.sprank, sparse.symrcm, sparse.colperm,
            sparse.normest, sparse.nzmax, sparse.spaugment,
        ),
        "Linear algebra": (
            iterative.eigs, iterative.svds, iterative.pcg, iterative.gmres,
            iterative.bicg, iterative.bicgstab, iterative.cgs, iterative.minres,
            iterative.qmr, iterative.tfqmr, iterative.lsqr, matrices.pageeig,
            matrices.pageinv, matrices.pagenorm, matrices.pagepinv, matrices.pagesvd,
            matrices.lsqminnorm, matrices.lsqnonneg, matrices.lscov, matrices.subspace,
        ),
    }
    for package in (numeric_elementary_m24_groups(), numeric_arrays_m24_groups(),
                    numeric_signal_imaging_m24_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
