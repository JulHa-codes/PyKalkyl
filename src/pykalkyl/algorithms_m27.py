"""Numerical algorithms introduced in M27."""

from . import numeric_intervals_m27 as intervals
from . import numeric_matrix_m27 as matrix
from . import numeric_odes_m27 as odes
from . import numeric_quad_m27 as quad
from . import numeric_sets_m27 as sets
from . import numeric_smoothing_m27 as smoothing
from . import numeric_sparse_m27 as sparse
from . import numeric_transforms_m27 as transforms


def numeric_algorithms_m27_groups():
    return {
        "Numeric arrays and tolerances": (
            sets.acotd, sets.cplxpair, sets.cast, sets.bsxfun, sets.colon, sets.isapprox,
            sets.uniquetol, sets.numunique, sets.rat, sets.rats, sets.matchpairs,
        ),
        "Ranges and calendar differences": (
            intervals.allbetween, intervals.between, intervals.isbetween, intervals.withinrange,
            intervals.containsrange, intervals.overlapsrange,
        ),
        "Data cleaning and smoothing": (
            smoothing.ischange, smoothing.isoutlier, smoothing.rmoutliers, smoothing.filloutliers,
            smoothing.smoothdata, smoothing.smoothdata2, smoothing.smooth3, smoothing.trenddecomp,
            smoothing.fillmissing2, smoothing.islocalmax2, smoothing.islocalmin2,
        ),
        "Matrix functions and polynomial algebra": (
            matrix.padecoef, matrix.polydiv, matrix.polyeig, matrix.funm, matrix.gsvd,
            matrix.svdappend, matrix.svdsketch, matrix.rosser, matrix.gallery,
        ),
        "Sparse matrix algorithms": (
            sparse.equilibrate, sparse.decomposition, sparse.colamd, sparse.symbfact,
            sparse.ichol, sparse.ilu, sparse.dissect, sparse.dmperm, sparse.etree, sparse.sprandsym,
        ),
        "Transforms, filtering and streamlines": (
            transforms.lin2mu, transforms.mu2lin, transforms.nufft, transforms.nufftn,
            transforms.freqspace, transforms.idealfilter, transforms.stream2,
        ),
        "Quadrature and density estimation": (
            quad.integral, quad.integral2, quad.integral3, quad.quadgk, quad.quad2d,
            quad.integralInterpolant, quad.kde,
        ),
        "Differential equations": (
            odes.ode23, odes.ode113, odes.odeset, odes.odeget, odes.deval, odes.decic,
            odes.bvpinit, odes.bvpget, odes.bvpset, odes.bvpxtend, odes.bvp4c, odes.ddeset,
            odes.dde23, odes.ddeget,
        ),
    }
