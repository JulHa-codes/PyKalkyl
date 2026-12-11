"""Array and data processing commands contributed to M24."""

from . import (
    array_grouping_m24 as groups,
    array_missing_m24 as missing,
    array_predicates_m24 as predicates,
    array_reductions_m24 as reductions,
    array_transforms_m24 as transforms,
    array_windows_m24 as windows,
)


def numeric_arrays_m24_groups():
    return {
        "Arrays": (
            reductions.all, reductions.any, reductions.allunique, reductions.prod, reductions.max,
            reductions.min, reductions.maxk, reductions.mink, reductions.sort, reductions.topkrows,
            reductions.bounds, predicates.isequal, predicates.isequaln, predicates.isfloat,
            predicates.isinteger, predicates.islogical, predicates.isuniform, transforms.trimdata,
            transforms.paddata, transforms.resize,
        ),
        "Linear algebra": (
            predicates.isbanded, predicates.isdiag, predicates.ishermitian, predicates.issymmetric,
            predicates.istril, predicates.istriu,
        ),
        "Data preprocessing": (
            missing.fillmissing, missing.rmmissing, missing.ismissing, missing.anymissing,
            missing.standardizeMissing, transforms.normalize, transforms.rescale, transforms.detrend,
            windows.islocalmax, windows.islocalmin,
        ),
        "Statistics": (
            windows.movmad, windows.movmax, windows.movmean, windows.movmedian, windows.movmin,
            windows.movprod, windows.movstd, windows.movsum, windows.movvar, transforms.mape,
            transforms.rmse, groups.findgroups, groups.splitapply, groups.groupcounts,
        ),
    }
