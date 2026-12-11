"""Sequence conversion, counting and property helpers (bioinformatics, M32)."""

import re

import numpy as np

_AA = "ARNDCQEGHILKMFPSTWYV"
_AA_INT = _AA + "BZX*-"
_NT_INT = "ACGTRYKMSWBDHVN-"
_BASES = "TCAG"
_STD = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_THREE = {"A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "Q": "Gln", "E": "Glu", "G": "Gly",
          "H": "His", "I": "Ile", "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro", "S": "Ser",
          "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val", "B": "Asx", "Z": "Glx", "X": "Xaa", "*": "Ter",
          "-": "Gap", "?": "Unk"}
_START = {1: ("TTG", "CTG", "ATG"), 2: ("ATT", "ATC", "ATA", "ATG", "GTG"),
          4: ("TTA", "TTG", "CTG", "ATT", "ATC", "ATA", "ATG", "GTG"),
          5: ("TTG", "ATT", "ATC", "ATA", "ATG", "GTG"),
          11: ("TTG", "CTG", "ATT", "ATC", "ATA", "ATG", "GTG")}
_IUPAC_NT = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "K": "GT", "M": "AC", "S": "CG",
             "W": "AT", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}
_COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "K": "M", "M": "K", "S": "S", "W": "W",
         "B": "V", "V": "B", "D": "H", "H": "D", "N": "N", "-": "-", "*": "*", "?": "?"}
_AVG = dict(zip(_AA, (71.0788, 156.1875, 114.1038, 115.0886, 103.1388, 128.1307, 129.1155, 57.0519, 137.1411,
                      113.1594, 113.1594, 128.1741, 131.1926, 147.1766, 97.1167, 87.0782, 101.1051, 186.2132,
                      163.1760, 99.1326)))
_MONO = dict(zip(_AA, (71.03711, 156.10111, 114.04293, 115.02694, 103.00919, 128.05858, 129.04259, 57.02146,
                       137.05891, 113.08406, 113.08406, 128.09496, 131.04049, 147.06841, 97.05276, 87.03203,
                       101.04768, 186.07931, 163.06333, 99.06841)))
_FORMULA = {"A": (3, 5, 1, 1, 0), "R": (6, 12, 4, 1, 0), "N": (4, 6, 2, 2, 0), "D": (4, 5, 1, 3, 0),
            "C": (3, 5, 1, 1, 1), "E": (5, 7, 1, 3, 0), "Q": (5, 8, 2, 2, 0), "G": (2, 3, 1, 1, 0),
            "H": (6, 7, 3, 1, 0), "I": (6, 11, 1, 1, 0), "L": (6, 11, 1, 1, 0), "K": (6, 12, 2, 1, 0),
            "M": (5, 9, 1, 1, 1), "F": (9, 9, 1, 1, 0), "P": (5, 7, 1, 1, 0), "S": (3, 5, 1, 2, 0),
            "T": (4, 7, 1, 2, 0), "W": (11, 10, 2, 1, 0), "Y": (9, 9, 1, 2, 0), "V": (5, 9, 1, 1, 0)}


def text_of(value, label="Sequence"):
    """Upper-case sequence string from str, character list/array or dict with a Sequence key."""
    if isinstance(value, dict):
        value = value.get("Sequence", value.get("sequence"))
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value)
        if arr.dtype.kind in "US" and all(len(str(x)) == 1 for x in arr.reshape(-1)):
            value = "".join(str(x) for x in arr.reshape(-1))
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a character string")
    return value.upper()


def _code(code):
    if isinstance(code, (bool, np.bool_)) or int(code) != code or int(code) not in _START:
        raise ValueError("GeneticCode must be one of 1, 2, 4, 5 or 11")
    return int(code)


def _table(code):
    code = _code(code)
    t = list(_STD)
    idx = {}
    k = 0
    for a in _BASES:
        for b in _BASES:
            for c in _BASES:
                idx[a + b + c] = k
                k += 1
    if code == 2:
        t[idx["AGA"]] = t[idx["AGG"]] = "*"
        t[idx["ATA"]] = "M"
        t[idx["TGA"]] = "W"
    elif code == 4:
        t[idx["TGA"]] = "W"
    elif code == 5:
        t[idx["ATA"]] = "M"
        t[idx["AGA"]] = t[idx["AGG"]] = "S"
        t[idx["TGA"]] = "W"
    return {c: t[i] for c, i in idx.items()}


def _alphabet_kw(alphabet):
    a = str(alphabet).upper()
    if a not in ("DNA", "RNA"):
        raise ValueError("Alphabet must be 'DNA' or 'RNA'")
    return a


def _dna(seq):
    return seq.replace("U", "T")


def geneticcode(code=1):
    """Codon table as a dict from RNA codon to one-letter amino acid (* marks stop); code 1, 2, 4, 5 or 11.

    Example: geneticcode(1)
    """
    return {c.replace("T", "U"): a for c, a in _table(code).items()}


def revgeneticcode(code=1, *, Alphabet="RNA"):
    """Inverse codon table: dict from three-letter amino acid name (plus Stop) to its list of codons.

    Example: revgeneticcode(1)
    """
    rna = _alphabet_kw(Alphabet) == "RNA"
    out = {}
    for c, a in _table(code).items():
        key = "Stop" if a == "*" else _THREE[a]
        out.setdefault(key, []).append(c.replace("T", "U") if rna else c)
    return {k: sorted(v) for k, v in sorted(out.items())}


def nt2aa(seq, *, GeneticCode=1, Frame=1, AlternativeStartCodons=True, ACGTOnly=True):
    """Translate a nucleotide sequence to protein for a reading frame (1-3, or 'all' for three strings).

    Codons with ambiguity codes give X when ACGTOnly is false.

    Example: nt2aa("ATGGCCTAA")
    """
    s = _dna(text_of(seq))
    code = _code(GeneticCode)
    if isinstance(Frame, str):
        if Frame.lower() != "all":
            raise ValueError("Frame must be 1, 2, 3 or 'all'")
        return tuple(nt2aa(s, GeneticCode=code, Frame=f, AlternativeStartCodons=AlternativeStartCodons,
                           ACGTOnly=ACGTOnly) for f in (1, 2, 3))
    if Frame not in (1, 2, 3):
        raise ValueError("Frame must be 1, 2, 3 or 'all'")
    table = _table(code)
    bad = set(s) - set("ACGT")
    if bad and ACGTOnly:
        raise ValueError("Sequence contains characters other than A, C, G, T/U")
    out = []
    for i in range(Frame - 1, len(s) - 2, 3):
        codon = s[i:i + 3]
        if i == Frame - 1 and AlternativeStartCodons and codon in _START[code]:
            out.append("M")
        else:
            out.append(table.get(codon, "X"))
    return "".join(out)


def aa2nt(seq, *, GeneticCode=1, Alphabet="DNA", Seed=None):
    """Back-translate a protein into nucleotides, choosing the alphabetically first codon (random if Seed is given).

    Stop gives TAA/TGA/TAG choice, a gap gives ---.

    Example: aa2nt("MA*")
    """
    rna = _alphabet_kw(Alphabet) == "RNA"
    rng = None if Seed is None else np.random.default_rng(int(Seed))
    inv = {}
    for c, a in _table(GeneticCode).items():
        inv.setdefault(a, []).append(c)
    for a in inv:
        inv[a].sort()
    out = []
    for ch in text_of(seq):
        if ch == "-":
            out.append("---")
            continue
        if ch == "?":
            out.append("???")
            continue
        if ch == "B":
            pool = inv["N"] + inv["D"]
        elif ch == "Z":
            pool = inv["Q"] + inv["E"]
        elif ch == "X":
            pool = [c for v in inv.values() for c in v]
        elif ch in inv:
            pool = inv[ch]
        else:
            raise ValueError(f"Unknown amino acid symbol {ch!r}")
        out.append(pool[0] if rng is None else pool[int(rng.integers(len(pool)))])
    s = "".join(out)
    return s.replace("T", "U") if rna else s


def nt2int(seq):
    """Integer codes for nucleotide symbols: A,C,G,T/U = 1-4, ambiguity codes 5-15, gap 16, others 0.

    Example: nt2int("ACGTN-")
    """
    s = _dna(text_of(seq))
    return np.array([_NT_INT.index(c) + 1 if c in _NT_INT else 0 for c in s], dtype=int)


def int2nt(values, *, Alphabet="DNA"):
    """Nucleotide string from integer codes 1-16 (inverse of nt2int); unknown codes become ?.

    Example: int2nt([1, 2, 3, 4])
    """
    rna = _alphabet_kw(Alphabet) == "RNA"
    a = np.asarray(values)
    if a.dtype.kind not in "biuf" or np.any(a != np.round(a)):
        raise ValueError("Codes must be integers")
    s = "".join(_NT_INT[int(v) - 1] if 1 <= v <= 16 else "?" for v in a.reshape(-1))
    return s.replace("T", "U") if rna else s


def aa2int(seq):
    """Integer codes for amino acid symbols in the order ARNDCQEGHILKMFPSTWYV, then B Z X * -; others 0.

    Example: aa2int("ARND*")
    """
    return np.array([_AA_INT.index(c) + 1 if c in _AA_INT else 0 for c in text_of(seq)], dtype=int)


def int2aa(values):
    """Amino acid string from integer codes 1-25 (inverse of aa2int); unknown codes become ?.

    Example: int2aa([1, 2, 3, 4])
    """
    a = np.asarray(values)
    if a.dtype.kind not in "biuf" or np.any(a != np.round(a)):
        raise ValueError("Codes must be integers")
    return "".join(_AA_INT[int(v) - 1] if 1 <= v <= 25 else "?" for v in a.reshape(-1))


def aminolookup(value):
    """Convert one-letter residue strings to concatenated three-letter names, or a list of names to letters.

    Example: aminolookup("ARN")
    """
    rev = {v.upper(): k for k, v in _THREE.items()}
    if isinstance(value, str):
        if len(value) == 3 and value[0].isupper() and value[1:].islower() and value.upper() in rev:
            return rev[value.upper()]
        out = []
        for c in value.upper():
            if c not in _THREE:
                raise ValueError(f"Unknown residue symbol {c!r}")
            out.append(_THREE[c])
        return "".join(out)
    names = [str(v) for v in np.asarray(value).reshape(-1)]
    if any(n.upper() not in rev for n in names):
        raise ValueError("Unknown three-letter residue name")
    return "".join(rev[n.upper()] for n in names)


def dna2rna(seq):
    """Replace T by U in a nucleotide sequence, keeping letter case.

    Example: dna2rna("ACGTT")
    """
    s = text_of(seq)
    return s.replace("T", "U")


def rna2dna(seq):
    """Replace U by T in a nucleotide sequence.

    Example: rna2dna("ACGUU")
    """
    return text_of(seq).replace("U", "T")


def seqreverse(seq):
    """Reverse the order of residues in a sequence.

    Example: seqreverse("ACGGT")
    """
    return text_of(seq)[::-1]


def seqcomplement(seq, *, Alphabet=None):
    """Complement strand (IUPAC aware); output uses U when the input has U or Alphabet is 'RNA'.

    Example: seqcomplement("ACGTN")
    """
    s = text_of(seq)
    rna = ("U" in s) if Alphabet is None else _alphabet_kw(Alphabet) == "RNA"
    out = []
    for c in _dna(s):
        if c not in _COMP:
            raise ValueError(f"Cannot complement symbol {c!r}")
        out.append(_COMP[c])
    r = "".join(out)
    return r.replace("T", "U") if rna else r


def seqrcomplement(seq, *, Alphabet=None):
    """Reverse complement of a nucleotide sequence.

    Example: seqrcomplement("AACG")
    """
    return seqcomplement(seq, Alphabet=Alphabet)[::-1]


def basecount(seq, *, Ambiguous=False, Gaps=False):
    """Count A, C, G, T (U counts as T) in a sequence; optional ambiguity-code and gap counts, as a dict.

    Example: basecount("AACGTTT")
    """
    s = _dna(text_of(seq))
    keys = list("ACGT") + (list("RYKMSWBDHVN") if Ambiguous else []) + (["-"] if Gaps else [])
    return {k: s.count(k) for k in keys}


def aacount(seq, *, Ambiguous=False, Gaps=False):
    """Count the 20 amino acids (order ARNDCQEGHILKMFPSTWYV) in a sequence, as a dict.

    Example: aacount("ARNDAAK")
    """
    s = text_of(seq)
    keys = list(_AA) + (list("BZX") if Ambiguous else []) + (["-"] if Gaps else [])
    return {k: s.count(k) for k in keys}


def dimercount(seq, *, Alphabet="NT"):
    """Count overlapping two-letter words over the NT (16 dimers) or AA (400 dimers) alphabet, as a dict.

    Example: dimercount("AACGAA")
    """
    kind = str(Alphabet).upper()
    if kind not in ("NT", "AA"):
        raise ValueError("Alphabet must be 'NT' or 'AA'")
    s = _dna(text_of(seq)) if kind == "NT" else text_of(seq)
    letters = "ACGT" if kind == "NT" else _AA
    counts = {a + b: 0 for a in letters for b in letters}
    for i in range(len(s) - 1):
        if s[i:i + 2] in counts:
            counts[s[i:i + 2]] += 1
    return counts


def nmercount(seq, length):
    """Occurrences of every overlapping word of the given length that appears, as a dict sorted by word.

    Example: nmercount("ACGACG", 3)
    """
    if isinstance(length, (bool, np.bool_)) or int(length) != length or length < 1:
        raise ValueError("Length must be a positive integer")
    s = text_of(seq)
    counts = {}
    for i in range(len(s) - int(length) + 1):
        w = s[i:i + int(length)]
        counts[w] = counts.get(w, 0) + 1
    return dict(sorted(counts.items()))


def codoncount(seq, *, Frame=1):
    """Count the 64 codons (alphabetical order AAA..TTT) of a reading frame 1-3, as a dict.

    Example: codoncount("ATGATGAAA")
    """
    if Frame not in (1, 2, 3):
        raise ValueError("Frame must be 1, 2 or 3")
    s = _dna(text_of(seq))
    counts = {a + b + c: 0 for a in "ACGT" for b in "ACGT" for c in "ACGT"}
    for i in range(Frame - 1, len(s) - 2, 3):
        if s[i:i + 3] in counts:
            counts[s[i:i + 3]] += 1
    return counts


def codonbias(seq, *, GeneticCode=1, Frame=1):
    """Codon usage per amino acid in a reading frame, as a dict {amino acid: {codon: count}}.

    Example: codonbias("ATGGCCGCTGCC")
    """
    if Frame not in (1, 2, 3):
        raise ValueError("Frame must be 1, 2 or 3")
    s = _dna(text_of(seq))
    table = _table(GeneticCode)
    out = {}
    for c, a in table.items():
        out.setdefault("Stop" if a == "*" else _THREE[a], {})[c.replace("T", "U")] = 0
    for i in range(Frame - 1, len(s) - 2, 3):
        c = s[i:i + 3]
        if c in table:
            a = table[c]
            out["Stop" if a == "*" else _THREE[a]][c.replace("T", "U")] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def _protein(seq):
    s = text_of(seq)
    return [c for c in s if c in _AVG or c in "BZX"]


def _mean_of(table, c):
    pools = {"B": "ND", "Z": "QE", "X": _AA}
    return float(np.mean([table[x] for x in pools[c]])) if c in pools else table[c]


def molweight(seq, *, Monoisotopic=False):
    """Molecular weight of a protein from residue masses plus one water; B, Z, X use averaged masses.

    Stop and gap symbols are skipped.

    Example: molweight("ARN")
    """
    table, water = (_MONO, 18.010565) if Monoisotopic else (_AVG, 18.01528)
    res = _protein(seq)
    if not res:
        raise ValueError("Sequence has no amino acid residues")
    return float(sum(_mean_of(table, c) for c in res) + water)


def _charge(counts, nterm, cterm, ph):
    pk_pos = {"K": 10.8, "R": 12.5, "H": 6.5}
    pk_neg = {"D": 3.9, "E": 4.1, "C": 8.5, "Y": 10.1}
    q = 1.0 / (1.0 + 10.0 ** (ph - 8.6))
    q -= 1.0 / (1.0 + 10.0 ** (3.6 - ph))
    for k, p in pk_pos.items():
        q += counts.get(k, 0) / (1.0 + 10.0 ** (ph - p))
    for k, p in pk_neg.items():
        q -= counts.get(k, 0) / (1.0 + 10.0 ** (p - ph))
    return q


def isoelectric(seq, *, Charge=7.2):
    """Isoelectric point from a fixed pK table (termini 8.6/3.6, K, R, H, D, E, C, Y); returns (pI, charge at pH).

    Example: isoelectric("PQGGGGWGQPHGGGWGQPHGGGGWGQGGSHSQG")
    """
    s = text_of(seq)
    counts = {c: s.count(c) for c in "KRHDECY"}
    if not any(c in _AVG for c in s):
        raise ValueError("Sequence has no amino acid residues")
    if not 0 <= Charge <= 14:
        raise ValueError("Charge pH must lie in [0, 14]")
    lo, hi = 0.0, 14.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _charge(counts, 8.6, 3.6, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, float(_charge(counts, 8.6, 3.6, float(Charge)))


def atomiccomp(seq):
    """Atom totals (C, H, N, O, S) of a protein built from residue formulas plus one water; dict.

    Example: atomiccomp("GAS")
    """
    res = [c for c in text_of(seq) if c in _FORMULA]
    if not res:
        raise ValueError("Sequence has no amino acid residues")
    tot = np.sum([_FORMULA[c] for c in res], axis=0) + np.array([0, 2, 0, 1, 0])
    return {k: int(v) for k, v in zip("CHNOS", tot)}


def seqwordcount(seq, word):
    """Non-overlapping occurrences of a word (or each word of a list) in a sequence.

    Example: seqwordcount("GCTATAACGTATATATAT", "TATA")
    """
    s = text_of(seq)
    if isinstance(word, str):
        if not word:
            raise ValueError("Word must not be empty")
        return s.count(word.upper())
    words = [str(w).upper() for w in word]
    if not words or any(not w for w in words):
        raise ValueError("Words must not be empty")
    return np.array([s.count(w) for w in words], dtype=int)


def seq2regexp(seq, *, Alphabet="NT"):
    """Regular expression text for a sequence pattern with ambiguity codes expanded to character classes.

    Example: seq2regexp("ACRN")
    """
    kind = str(Alphabet).upper()
    if kind not in ("NT", "AA"):
        raise ValueError("Alphabet must be 'NT' or 'AA'")
    s = text_of(seq)
    out = []
    for c in s:
        if kind == "NT":
            c = "T" if c == "U" else c
            if c in _IUPAC_NT:
                m = _IUPAC_NT[c]
                out.append(m if len(m) == 1 else f"[{m}]")
            elif c in "-.":
                out.append("-")
            else:
                raise ValueError(f"Unknown nucleotide symbol {c!r}")
        else:
            if c in _AA or c in "*":
                out.append(re.escape(c))
            elif c == "B":
                out.append("[DN]")
            elif c == "Z":
                out.append("[EQ]")
            elif c == "X":
                out.append(".")
            elif c in "-.":
                out.append("-")
            else:
                raise ValueError(f"Unknown amino acid symbol {c!r}")
    return "".join(out)


def palindromes(seq, *, Length=6, Complement=False):
    """Centre-based palindromes of at least the given length: returns (start positions, lengths, strings).

    With Complement the second half must be the reverse complement.

    Example: palindromes("AGGATCCTAG", Length=4)
    """
    if isinstance(Length, (bool, np.bool_)) or int(Length) != Length or Length < 2:
        raise ValueError("Length must be an integer of at least 2")
    s = text_of(seq)
    n = len(s)

    def ok(a, b):
        return _COMP.get(a) == b if Complement else a == b

    found = {}
    for centre in range(2 * n - 1):
        lo, hi = centre // 2, (centre + 1) // 2
        if centre % 2 == 0 and Complement:
            continue
        best = None
        while lo >= 0 and hi < n and ok(s[lo], s[hi]):
            best = (lo, hi)
            lo -= 1
            hi += 1
        if best:
            lo, hi = best
            if hi - lo + 1 >= Length:
                found[(lo, hi)] = s[lo:hi + 1]
    keys = sorted(found)
    return (np.array([k[0] + 1 for k in keys], dtype=int), np.array([k[1] - k[0] + 1 for k in keys], dtype=int),
            [found[k] for k in keys])


def align2cigar(alignment, *, ExtendedCigar=False):
    """CIGAR text from a two-row alignment (reference first, read second): M, I (gap in reference), D (gap in read).

    ExtendedCigar writes = and X instead of M.

    Example: align2cigar(["AC-GT", "ACTGA"])
    """
    rows = [str(r) for r in np.asarray(alignment).reshape(-1)] if not isinstance(alignment, (list, tuple)) else \
        [str(r) for r in alignment]
    if len(rows) not in (2, 3) or len(rows[0]) != len(rows[-1]):
        raise ValueError("Alignment must be two equal-length rows")
    ref, read = rows[0].upper(), rows[-1].upper()
    ops = []
    for a, b in zip(ref, read):
        if a == "-" and b == "-":
            continue
        if a == "-":
            ops.append("I")
        elif b == "-":
            ops.append("D")
        elif ExtendedCigar:
            ops.append("=" if a == b else "X")
        else:
            ops.append("M")
    out, i = [], 0
    while i < len(ops):
        j = i
        while j < len(ops) and ops[j] == ops[i]:
            j += 1
        out.append(f"{j - i}{ops[i]}")
        i = j
    return "".join(out)


def numeric_bio_seq_functions():
    return (nt2aa, aa2nt, nt2int, int2nt, aa2int, int2aa, aminolookup, dna2rna, rna2dna, seqreverse, seqcomplement,
            seqrcomplement, geneticcode, revgeneticcode, basecount, aacount, dimercount, nmercount, codoncount,
            codonbias, molweight, isoelectric, atomiccomp, seqwordcount, seq2regexp, palindromes, align2cigar)
