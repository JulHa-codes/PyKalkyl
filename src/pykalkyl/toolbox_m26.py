"""Core commands introduced in M26."""

from . import factor_updates_m26 as factors, numeric_storage_m26 as storage
from . import page_solvers_m26 as pages, sparse_actions_m26 as sparse, summary_stats_m26 as stats
from .containers_m26 import numeric_containers_m26_groups
from .graphs_m26 import numeric_graphs_m26_groups
from .text_formats_m26 import numeric_text_formats_m26_groups


def numeric_m26_groups():
    return {
        "Linear algebra": (
            factors.condeig, factors.planerot, factors.rsf2csf, factors.ordschur, factors.ordqz,
            factors.cholupdate, factors.qrupdate, factors.qrinsert, factors.qrdelete,
            pages.pagemldivide, pages.pagemrdivide, pages.pagelsqminnorm, pages.tensorprod,
        ),
        "Sparse matrices": (sparse.expmv, sparse.condest, sparse.sprand, sparse.sprandn),
        "Numeric types and bit operations": (storage.idivide, storage.swapbytes, storage.typecast),
        "Statistics": (storage.clip, stats.cov, stats.iqr, stats.mode, stats.quantile),
        **numeric_graphs_m26_groups(),
        **numeric_containers_m26_groups(),
        **numeric_text_formats_m26_groups(),
    }
