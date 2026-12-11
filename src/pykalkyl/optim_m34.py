"""M34 aggregator: optimization problems, global search, fuzzy logic, curve fitting and PDE commands."""

from . import (optim_curve_m34 as cur, optim_fuzzy_eval_m34 as fze, optim_fuzzy_m34 as fzy,
               optim_global_m34 as glo, optim_pde_mesh_m34 as msh, optim_pde_solve_m34 as pde,
               optim_problem_m34 as prb)


def numeric_optim_m34_groups():
    return {
        "Curve and surface fitting (M34)": (
            cur.smooth, cur.tpaps, cur.sfit, cur.feval, cur.cscvn, cur.chbpnt, cur.newknt),
        "Problem description (M34)": (
            prb.optimvar, prb.optimexpr, prb.optimconstr, prb.optimineq, prb.optimeq, prb.optimproblem,
            prb.varindex, prb.prob2struct, prb.infeasibility, prb.issatisfied, prb.findiis),
        "Global search (M34)": (
            glo.CustomStartPointSet, glo.RandomStartPointSet, glo.GlobalOptimSolution, glo.MultiStart,
            glo.GlobalSearch),
        "Fuzzy system construction (M34)": (
            fzy.mamfis, fzy.sugfis, fzy.fismf, fzy.fisvar, fzy.fisrule, fzy.addInput, fzy.addOutput,
            fzy.addMF, fzy.removeInput, fzy.removeOutput, fzy.removeMF, fzy.addRule, fzy.showrule),
        "Fuzzy inference and generation (M34)": (
            fze.evalfisOptions, fze.evalfis, fze.gensurfOptions, fze.gensurf, fze.comparefis,
            fze.convertToSugeno, fze.genfisOptions, fze.genfis),
        "Geometry and meshes (M34)": (
            msh.pderect, msh.pdepoly, msh.pdecirc, msh.pdeellip, msh.initmesh, msh.refinemesh,
            msh.jigglemesh, msh.meshQuality, msh.createpde, msh.geometryFromEdges, msh.generateMesh),
        "Finite element PDE solutions (M34)": (
            pde.specifyCoefficients, pde.applyBoundaryCondition, pde.setInitialConditions,
            pde.assembleFEMatrices, pde.solvepde, pde.solvepdeeig, pde.interpolateSolution,
            pde.evaluateGradient, pde.evaluateCGradient, pde.findNodes, pde.findElements),
    }
