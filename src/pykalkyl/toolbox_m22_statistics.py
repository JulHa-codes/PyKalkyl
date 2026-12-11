"""Statistics, econometrics and financial command groups for M22."""

from .econometric_dynamics import armafevd, armairf, isergodic, isreducible
from .econometric_regression_tests import chowtest, collintest, pptest
from .financial_annuity import (
    annurate, annuterm, depfixdb, depgendb, deprdv, depsoyd, depstln, effrr, fvfix, mirr, nomrr, pvfix,
)
from .financial_portfolios import arith2geom, corr2cov, cov2corr, geom2arith, inforatio, maxdrawdown, portstats, sharpe
from .financial_rate_curves import disc2zero, discrate, fwd2zero, zero2disc, zero2fwd
from .statistical_clusters_extra import clusterdata, cophenet, dbscan, inconsistent
from .statistical_distribution_fits import gevfit, gpfit, iwishrnd, nbinfit, randg, wishrnd
from .statistical_experimental_design import bbdesign, ccdesign, ff2n, fullfact, lhsdesign, lhsnorm, x2fx
from .statistical_fit_diagnostics import adtest, barttest, dwtest, lillietest, rjtest
from .statistical_hidden_markov import hmmdecode, hmmestimate, hmmgenerate, hmmviterbi
from .statistical_kernel_density import ksdensity, mvksdensity
from .statistical_multivariable import canoncorr, cmdscale, pcacov, procrustes, ridge


def numeric_statistics_groups():
    return {
        "Statistics": (
            adtest, barttest, lillietest, rjtest, dwtest, wishrnd, iwishrnd, gevfit, gpfit, nbinfit,
            ksdensity, mvksdensity, randg, cophenet, inconsistent, clusterdata, dbscan, cmdscale,
            procrustes, pcacov, ff2n, fullfact, bbdesign, ccdesign, lhsdesign, lhsnorm, x2fx,
            hmmdecode, hmmestimate, hmmgenerate, hmmviterbi, canoncorr, ridge,
        ),
        "Econometrics": (armairf, armafevd, collintest, chowtest, pptest, isergodic, isreducible),
        "Financial": (
            corr2cov, cov2corr, arith2geom, geom2arith, maxdrawdown, sharpe, inforatio, portstats,
            mirr, effrr, nomrr, discrate, disc2zero, zero2disc, fwd2zero, zero2fwd,
            depstln, depsoyd, depfixdb, depgendb, deprdv, pvfix, fvfix, annurate, annuterm,
        ),
    }
