"""M34 aggregator: probability distribution objects, regression and survival models, clustering, sampling, econometrics."""

from . import stats_cluster_m34 as cluster
from . import stats_dist_m34 as dist
from . import stats_econ_m34 as econ
from . import stats_econ_models_m34 as models
from . import stats_reg_m34 as reg
from . import stats_sample_m34 as sample
from . import stats_surv_m34 as surv


def numeric_stats_m34_groups():
    return {
        "Distribution objects (M34)": (dist.makedist, dist.fitdist, dist.truncate, dist.paramci, dist.negloglik,
                                       dist.mlecov),
        "Distribution families (M34)": dist.CONSTRUCTORS,
        "Regression and model inference (M34)": (
            reg.fitglm, reg.coefCI, reg.coefTest, reg.devianceTest, reg.coefci, reg.coeftest, reg.fgls,
            reg.multcompare, reg.mauchly, reg.epsilon),
        "Survival analysis (M34)": (surv.fitcox, surv.hazardratio, surv.fitacclife, surv.accelfactor),
        "Clustering, anomalies and comparison tests (M34)": (
            cluster.evalclusters, cluster.optimalleaforder, cluster.fitgmdist, cluster.gmdistribution, cluster.lof,
            cluster.iforest, cluster.mmdtest, cluster.compareHoldout),
        "Interpretation, fairness and sampling (M34)": (
            sample.permutationImportance, sample.partialDependence, sample.shapley, sample.fairnessMetrics,
            sample.fairnessWeights, sample.mhsample, sample.slicesample, sample.haltonset, sample.sobolset,
            sample.randomizeRunOrder, sample.tspartition),
        "Econometrics: dates, tests, lag polynomials (M34)": (
            econ.convert2annual, econ.convert2semiannual, econ.convert2quarterly, econ.convert2monthly,
            econ.convert2weekly, econ.convert2daily, econ.cusumtest, econ.LagOp, econ.isStable, econ.isNonZero,
            econ.isEqLagOp, econ.toCellArray),
        "Econometrics: time-series models (M34)": (
            models.arima, models.garch, models.gjr, models.egarch, models.varm, models.estimate, models.infer,
            models.forecast, models.irf, models.fevd, models.conjugateblm, models.diffuseblm),
    }
