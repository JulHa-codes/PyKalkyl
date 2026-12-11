"""M32 aggregator: bioinformatics, fixed-point helpers, deep-learning array functions and text analytics."""

from . import bio_align_m32 as align, bio_dl_m32 as dl, bio_fixed_m32 as fixed, bio_ms_m32 as ms
from . import bio_seq_m32 as seq, bio_text_m32 as text


def numeric_bio_m32_groups():
    return {
        "Bioinformatics sequences": seq.numeric_bio_seq_functions(),
        "Bioinformatics alignment": align.numeric_bio_align_functions(),
        "Bioinformatics spectra and arrays": ms.numeric_bio_ms_functions(),
        "Fixed-point helpers": fixed.numeric_bio_fixed_functions(),
        "Deep learning arrays": dl.numeric_bio_dl_functions(),
        "Text analytics": text.numeric_bio_text_functions(),
    }
