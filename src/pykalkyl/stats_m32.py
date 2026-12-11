"""M32 statistics package: Pearson/Johnson systems, DOE, quality control, models, feature ranking, Markov chains."""

from . import statistics_doe_m32 as doe
from . import statistics_markov_m32 as markov
from . import statistics_models_m32 as models
from . import statistics_pearson_m32 as pearson
from . import statistics_quality_m32 as quality
from . import statistics_select_m32 as select


def numeric_stats_m32_groups():
    groups = {}
    for package in (pearson.numeric_stats_m32_pearson_groups(), doe.numeric_stats_m32_doe_groups(),
                    quality.numeric_stats_m32_quality_groups(), models.numeric_stats_m32_models_groups(),
                    select.numeric_stats_m32_select_groups(), markov.numeric_stats_m32_markov_groups()):
        for category, commands in package.items():
            groups[category] = (*groups.get(category, ()), *commands)
    return groups
