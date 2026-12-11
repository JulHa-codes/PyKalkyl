"""M34 aggregator: sequence/structure, statistics, deep-learning, fixed-point, text and symbolic additions."""

from . import bio_dl_m34 as dl, bio_fixed_m34 as fixed, bio_seq_m34 as seq, bio_stat_m34 as stat
from . import bio_sym_m34 as sym, bio_text_m34 as text


def numeric_bio_m34_groups():
    return {
        "Bioinformatics sequences and structure (M34)": seq.numeric_bio_seq_m34_functions(),
        "Bioinformatics statistics and structure fitting (M34)": stat.numeric_bio_stat_m34_functions(),
        "Deep learning building blocks (M34)": dl.numeric_bio_dl_m34_functions(),
        "Fixed-point formats and CORDIC (M34)": fixed.numeric_bio_fixed_m34_functions(),
        "Text analytics (M34)": text.numeric_bio_text_m34_functions(),
        "Symbolic algebra (M34)": sym.numeric_bio_sym_m34_functions(),
    }
