"""M28 optimization, global optimization and curve fitting commands."""

from .optimization_curve_m28 import (
    argnames, category, cfit, datastats, dependnames, differentiate, excludedata, fitoptions,
    fnjmp, formula, franke, indepnames, integrate, islinear, knt2mlt, numargs, numcoeffs,
    prepareCurveData, prepareSurfaceData, probnames, probvalues,
)
from .optimization_global_m28 import createOptimProblem, gamultiobj, paretosearch, surrogateopt
from .optimization_solvers_m28 import (
    checkGradients, coneprog, fseminf, mpsread, optimoptions, optimset, resetoptions,
    secondordercone,
)


def numeric_optimization_m28_groups():
    return {
        "Optimization": (optimset, optimoptions, resetoptions, checkGradients, fseminf, coneprog,
                         secondordercone, mpsread),
        "Global optimization": (gamultiobj, paretosearch, surrogateopt, createOptimProblem),
        "Curve fitting": (prepareCurveData, prepareSurfaceData, excludedata, datastats, franke,
                          knt2mlt, fnjmp, fitoptions, cfit, argnames, indepnames, dependnames,
                          numargs, numcoeffs, islinear, category, probnames, probvalues, formula,
                          differentiate, integrate),
    }
