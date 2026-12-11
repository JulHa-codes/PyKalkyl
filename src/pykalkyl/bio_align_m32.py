"""Substitution matrices, pairwise alignment, distances, trees and profiles (bioinformatics, M32)."""

import numpy as np
from scipy.cluster import hierarchy

from .bio_seq_m32 import _AA, _dna, text_of

_ORDER = _AA + "BZX*"

_B62 = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0 -4
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1 -4
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1 -4
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1 -4
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2 -4
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1 -4
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1 -4
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1 -4
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1 -4
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1 -4
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1 -4
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1 -4
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1 -4
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2 -4
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0 -4
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0 -4
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2 -4
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1 -4
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1 -4
-2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1 -4
-1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
 0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1 -4
-4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4  1
"""

_B50 = """
 5 -2 -1 -2 -1 -1 -1  0 -2 -1 -2 -1 -1 -3 -1  1  0 -3 -2  0 -2 -1 -1 -5
-2  7 -1 -2 -4  1  0 -3  0 -4 -3  3 -2 -3 -3 -1 -1 -3 -1 -3 -1  0 -1 -5
-1 -1  7  2 -2  0  0  0  1 -3 -4  0 -2 -4 -2  1  0 -4 -2 -3  5  0 -1 -5
-2 -2  2  8 -4  0  2 -1 -1 -4 -4 -1 -4 -5 -1  0 -1 -5 -3 -4  6  1 -1 -5
-1 -4 -2 -4 13 -3 -3 -3 -3 -2 -2 -3 -2 -2 -4 -1 -1 -5 -3 -1 -3 -3 -2 -5
-1  1  0  0 -3  7  2 -2  1 -3 -2  2  0 -4 -1  0 -1 -1 -1 -3  0  4 -1 -5
-1  0  0  2 -3  2  6 -3  0 -4 -3  1 -2 -3 -1 -1 -1 -3 -2 -3  1  5 -1 -5
 0 -3  0 -1 -3 -2 -3  8 -2 -4 -4 -2 -3 -4 -2  0 -2 -3 -3 -4 -1 -2 -2 -5
-2  0  1 -1 -3  1  0 -2 10 -4 -3  0 -1 -1 -2 -1 -2 -3  2 -4  0  0 -1 -5
-1 -4 -3 -4 -2 -3 -4 -4 -4  5  2 -3  2  0 -3 -3 -1 -3 -1  4 -4 -3 -1 -5
-2 -3 -4 -4 -2 -2 -3 -4 -3  2  5 -3  3  1 -4 -3 -1 -2 -1  1 -4 -3 -1 -5
-1  3  0 -1 -3  2  1 -2  0 -3 -3  6 -2 -4 -1  0 -1 -3 -2 -3  0  1 -1 -5
-1 -2 -2 -4 -2  0 -2 -3 -1  2  3 -2  7  0 -3 -2 -1 -1  0  1 -3 -1 -1 -5
-3 -3 -4 -5 -2 -4 -3 -4 -1  0  1 -4  0  8 -4 -3 -2  1  4 -1 -4 -4 -2 -5
-1 -3 -2 -1 -4 -1 -1 -2 -2 -3 -4 -1 -3 -4 10 -1 -1 -4 -3 -3 -2 -1 -2 -5
 1 -1  1  0 -1  0 -1  0 -1 -3 -3  0 -2 -3 -1  5  2 -4 -2 -2  0  0 -1 -5
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  2  5 -3 -2  0  0 -1  0 -5
-3 -3 -4 -5 -5 -1 -3 -3 -3 -3 -2 -3 -1  1 -4 -4 -3 15  2 -3 -5 -2 -3 -5
-2 -1 -2 -3 -3 -1 -2 -3  2 -1 -1 -2  0  4 -3 -2 -2  2  8 -1 -3 -2 -1 -5
 0 -3 -3 -4 -1 -3 -3 -4 -4  4  1 -3  1 -1 -3 -2  0 -3 -1  5 -4 -3 -1 -5
-2 -1  5  6 -3  0  1 -1  0 -4 -4  0 -3 -4 -2  0  0 -5 -3 -4  5  2 -1 -5
-1  0  0  1 -3  4  5 -2  0 -3 -3  1 -1 -4 -1  0 -1 -2 -2 -3  2  5 -1 -5
-1 -1 -1 -1 -2 -1 -1 -2 -1 -1 -1 -1 -1 -2 -2 -1  0 -3 -1 -1 -1 -1 -1 -5
-5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5 -5  1
"""

_P250 = """
 2 -2  0  0 -2  0  0  1 -1 -1 -2 -1 -1 -3  1  1  1 -6 -3  0  0  0  0 -8
-2  6  0 -1 -4  1 -1 -3  2 -2 -3  3  0 -4  0  0 -1  2 -4 -2 -1  0 -1 -8
 0  0  2  2 -4  1  1  0  2 -2 -3  1 -2 -3  0  1  0 -4 -2 -2  2  1  0 -8
 0 -1  2  4 -5  2  3  1  1 -2 -4  0 -3 -6 -1  0  0 -7 -4 -2  3  3 -1 -8
-2 -4 -4 -5 12 -5 -5 -3 -3 -2 -6 -5 -5 -4 -3  0 -2 -8  0 -2 -4 -5 -3 -8
 0  1  1  2 -5  4  2 -1  3 -2 -2  1 -1 -5  0 -1 -1 -5 -4 -2  1  3 -1 -8
 0 -1  1  3 -5  2  4  0  1 -2 -3  0 -2 -5 -1  0  0 -7 -4 -2  3  3 -1 -8
 1 -3  0  1 -3 -1  0  5 -2 -3 -4 -2 -3 -5  0  1  0 -7 -5 -1  0  0 -1 -8
-1  2  2  1 -3  3  1 -2  6 -2 -2  0 -2 -2  0 -1 -1 -3  0 -2  1  2 -1 -8
-1 -2 -2 -2 -2 -2 -2 -3 -2  5  2 -2  2  1 -2 -1  0 -5 -1  4 -2 -2 -1 -8
-2 -3 -3 -4 -6 -2 -3 -4 -2  2  6 -3  4  2 -3 -3 -2 -2 -1  2 -3 -3 -1 -8
-1  3  1  0 -5  1  0 -2  0 -2 -3  5  0 -5 -1  0  0 -3 -4 -2  1  0 -1 -8
-1  0 -2 -3 -5 -1 -2 -3 -2  2  4  0  6  0 -2 -2 -1 -4 -2  2 -2 -2 -1 -8
-3 -4 -3 -6 -4 -5 -5 -5 -2  1  2 -5  0  9 -5 -3 -3  0  7 -1 -4 -5 -2 -8
 1  0  0 -1 -3  0 -1  0  0 -2 -3 -1 -2 -5  6  1  0 -6 -5 -1 -1  0 -1 -8
 1  0  1  0  0 -1  0  1 -1 -1 -3  0 -2 -3  1  2  1 -2 -3 -1  0  0  0 -8
 1 -1  0  0 -2 -1  0  0 -1  0 -2  0 -1 -3  0  1  3 -5 -3  0  0 -1  0 -8
-6  2 -4 -7 -8 -5 -7 -7 -3 -5 -2 -3 -4  0 -6 -2 -5 17  0 -6 -5 -6 -4 -8
-3 -4 -2 -4  0 -4 -4 -5  0 -1 -1 -4 -2  7 -5 -3 -3  0 10 -2 -3 -4 -2 -8
 0 -2 -2 -2 -2 -2 -2 -1 -2  4  2 -2  2 -1 -1 -1  0 -6 -2  4 -2 -2 -1 -8
 0 -1  2  3 -4  1  3  0  1 -2 -3  1 -2 -4 -1  0  0 -5 -3 -2  3  2 -1 -8
 0  0  1  3 -5  3  3  0  2 -2 -3  0 -2 -5  0  0 -1 -6 -4 -2  2  3 -1 -8
 0 -1  0 -1 -3 -1 -1 -1 -1 -1 -1 -1 -1 -2 -1  0  0 -4 -2 -1 -1 -1 -1 -8
-8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8 -8  1
"""


def _grid(text):
    return np.array([[int(v) for v in line.split()] for line in text.strip().splitlines()], dtype=float)


_AA_MATS = {"BLOSUM62": _grid(_B62), "BLOSUM50": _grid(_B50), "PAM250": _grid(_P250)}
_NT_ORDER = "ACGTRYKMSWBDHVN"


def _nuc44():
    sets = ["A", "C", "G", "T", "AG", "CT", "GT", "AC", "CG", "AT", "CGT", "AGT", "ACT", "ACG", "ACGT"]
    m = np.zeros((15, 15))
    for i, a in enumerate(sets):
        for j, b in enumerate(sets):
            m[i, j] = np.mean([5.0 if x == y else -4.0 for x in a for y in b])
    m = np.floor(m + 0.5)
    return m


_NUC44 = _nuc44()


def blosum(n=62, *, Order=None):
    """BLOSUM scoring matrix (24 by 24 in order ARNDCQEGHILKMFPSTWYVBZX*); only n = 50 and 62 are embedded.

    Order may list residue letters to select and reorder.

    Example: blosum(62)
    """
    if n not in (50, 62):
        raise ValueError("Only BLOSUM50 and BLOSUM62 are available")
    m = _AA_MATS[f"BLOSUM{int(n)}"]
    return _reorder(m, Order)


def pam(n=250, *, Order=None):
    """PAM scoring matrix (24 by 24 in order ARNDCQEGHILKMFPSTWYVBZX*); only PAM250 is embedded.

    Example: pam(250)
    """
    if n != 250:
        raise ValueError("Only PAM250 is available")
    return _reorder(_AA_MATS["PAM250"], Order)


def nuc44(*, Order=None):
    """NUC44 nucleotide matrix over ACGTRYKMSWBDHVN (match 5, mismatch -4; ambiguity codes by rounded mean).

    Example: nuc44()
    """
    return _reorder(_NUC44, Order, _NT_ORDER)


def _reorder(m, order, letters=_ORDER):
    if order is None:
        return m.copy()
    o = text_of(order, "Order")
    if any(c not in letters for c in o):
        raise ValueError("Order contains unknown symbols")
    idx = [letters.index(c) for c in o]
    return m[np.ix_(idx, idx)]


def _scoring(matrix, alphabet, a, b):
    kind = str(alphabet).upper()
    if kind not in ("AA", "NT"):
        raise ValueError("Alphabet must be 'AA' or 'NT'")
    letters = _ORDER if kind == "AA" else _NT_ORDER
    if matrix is None:
        mat = _AA_MATS["BLOSUM50"] if kind == "AA" else _NUC44
    elif isinstance(matrix, str):
        key = matrix.upper().replace(" ", "")
        if key == "NUC44":
            mat, letters = _NUC44, _NT_ORDER
        elif key in _AA_MATS:
            mat, letters = _AA_MATS[key], _ORDER
        else:
            raise ValueError("Unknown scoring matrix name")
    else:
        mat = np.asarray(matrix, dtype=float)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] > len(letters):
            raise ValueError("ScoringMatrix must be square and fit the alphabet order")
        letters = letters[:mat.shape[0]]
    if kind == "NT":
        a, b = _dna(a), _dna(b)
    for s in (a, b):
        bad = [c for c in s if c not in letters]
        if bad:
            raise ValueError(f"Symbol {bad[0]!r} is not covered by the scoring matrix")
    ia = np.array([letters.index(c) for c in a], dtype=int)
    ib = np.array([letters.index(c) for c in b], dtype=int)
    return mat[np.ix_(ia, ib)], a, b


def _align(a, b, sub, gap_open, gap_ext, local):
    n, m = len(a), len(b)
    neg = -1e18
    M = np.full((n + 1, m + 1), neg)
    X = np.full((n + 1, m + 1), neg)  # gap in b (consumes a)
    Y = np.full((n + 1, m + 1), neg)  # gap in a (consumes b)
    M[0, 0] = 0.0
    if local:
        M[0, :] = 0.0
        M[:, 0] = 0.0
    for i in range(1, n + 1):
        if not local:
            X[i, 0] = -gap_open - (i - 1) * gap_ext
    for j in range(1, m + 1):
        if not local:
            Y[0, j] = -gap_open - (j - 1) * gap_ext
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1])
            if local:
                best = max(best, 0.0)
            M[i, j] = best + sub[i - 1, j - 1]
            X[i, j] = max(M[i - 1, j] - gap_open, X[i - 1, j] - gap_ext, Y[i - 1, j] - gap_open)
            Y[i, j] = max(M[i, j - 1] - gap_open, Y[i, j - 1] - gap_ext, X[i, j - 1] - gap_open)
    if local:
        full = np.maximum(M, 0.0)
        i, j = np.unravel_index(int(np.argmax(full)), full.shape)
        score = full[i, j]
        if score <= 0:
            return 0.0, "", "", 0, 0
        state = 0
    else:
        i, j = n, m
        ends = (M[n, m], X[n, m], Y[n, m])
        state = int(np.argmax(ends))
        score = ends[state]
    ra, rb = [], []
    while i > 0 or j > 0:
        if state == 0:
            prev = np.array([M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1]])
            ra.append(a[i - 1])
            rb.append(b[j - 1])
            i -= 1
            j -= 1
            if local and max(prev) <= 0:
                break
            if i == 0 and j == 0:
                break
            state = int(np.argmax(prev))
        elif state == 1:
            ra.append(a[i - 1])
            rb.append("-")
            cand = (M[i - 1, j] - gap_open, X[i - 1, j] - gap_ext, Y[i - 1, j] - gap_open)
            same = np.isclose(X[i, j], cand[1])
            state = 1 if same else (0 if np.isclose(X[i, j], cand[0]) else 2)
            i -= 1
        else:
            ra.append("-")
            rb.append(b[j - 1])
            cand = (M[i, j - 1] - gap_open, Y[i, j - 1] - gap_ext, X[i, j - 1] - gap_open)
            same = np.isclose(Y[i, j], cand[1])
            state = 2 if same else (0 if np.isclose(Y[i, j], cand[0]) else 1)
            j -= 1
    return float(score), "".join(reversed(ra)), "".join(reversed(rb)), i, j


def _format(ra, rb, mat_lookup):
    mid = []
    for x, y in zip(ra, rb):
        if x == y and x != "-":
            mid.append("|")
        elif x != "-" and y != "-" and mat_lookup(x, y) >= 0:
            mid.append(":")
        else:
            mid.append(" ")
    return [ra, "".join(mid), rb]


def _prepare(seq1, seq2, ScoringMatrix, GapOpen, ExtendGap, Alphabet, Scale):
    a, b = text_of(seq1, "Seq1"), text_of(seq2, "Seq2")
    if not a or not b:
        raise ValueError("Sequences must not be empty")
    sub, a, b = _scoring(ScoringMatrix, Alphabet, a, b)
    if GapOpen < 0 or (ExtendGap is not None and ExtendGap < 0) or Scale <= 0:
        raise ValueError("GapOpen and ExtendGap must be non-negative and Scale positive")
    ext = GapOpen if ExtendGap is None else ExtendGap
    full = lambda x, y: float(sub[a.index(x), b.index(y)]) if x in a and y in b else 0.0
    return a, b, sub * 1.0, float(GapOpen), float(ext), full


def nwalign(seq1, seq2, *, ScoringMatrix=None, GapOpen=8, ExtendGap=None, Alphabet="AA", Scale=1):
    """Global alignment (Needleman-Wunsch, affine gaps when ExtendGap is set): returns (score, 3-row alignment, start).

    Default matrices are BLOSUM50 (AA) and NUC44 (NT); gaps cost GapOpen each.

    Example: nwalign("VSPAGMASGYG", "TGMASGSG")
    """
    a, b, sub, go, ge, _ = _prepare(seq1, seq2, ScoringMatrix, GapOpen, ExtendGap, Alphabet, Scale)
    score, ra, rb, _, _ = _align(a, b, sub, go, ge, False)
    pairs = _pair_lookup(ScoringMatrix, Alphabet)
    return score / Scale, _format(ra, rb, pairs), np.array([[1], [1]])


def swalign(seq1, seq2, *, ScoringMatrix=None, GapOpen=8, ExtendGap=None, Alphabet="AA", Scale=1):
    """Local alignment (Smith-Waterman): returns (score, 3-row alignment, [start in seq1; start in seq2]).

    Same defaults as nwalign.

    Example: swalign("VSPAGMASGYG", "TGMASGSG")
    """
    a, b, sub, go, ge, _ = _prepare(seq1, seq2, ScoringMatrix, GapOpen, ExtendGap, Alphabet, Scale)
    score, ra, rb, i, j = _align(a, b, sub, go, ge, True)
    if not ra:
        return 0.0, ["", "", ""], np.array([[0], [0]])
    return score / Scale, _format(ra, rb, _pair_lookup(ScoringMatrix, Alphabet)), np.array([[i + 1], [j + 1]])


def _pair_lookup(matrix, alphabet):
    kind = str(alphabet).upper()
    letters = _ORDER if kind == "AA" else _NT_ORDER
    if matrix is None:
        mat = _AA_MATS["BLOSUM50"] if kind == "AA" else _NUC44
    elif isinstance(matrix, str):
        key = matrix.upper().replace(" ", "")
        mat, letters = (_NUC44, _NT_ORDER) if key == "NUC44" else (_AA_MATS[key], _ORDER)
    else:
        mat = np.asarray(matrix, dtype=float)
        letters = letters[:mat.shape[0]]
    return lambda x, y: mat[letters.index(x), letters.index(y)]


def _rows(seqs):
    if isinstance(seqs, str):
        seqs = [seqs]
    rows = [text_of(s) for s in (seqs.tolist() if isinstance(seqs, np.ndarray) else seqs)]
    if len(rows) < 1:
        raise ValueError("Need at least one sequence")
    return rows


def seqpdist(seqs, *, Method="p-distance", Indels="score", Alphabet="NT"):
    """Pairwise distances between sequences as a condensed vector (pdist order).

    Methods: p-distance, Jukes-Cantor, Poisson. Unequal lengths are first aligned globally. Indels is 'score' (gap
    columns count as differences) or 'pairwise-delete'.

    Example: seqpdist(["ACGT", "ACGA", "TCGA"])
    """
    kind = str(Alphabet).upper()
    if kind not in ("NT", "AA"):
        raise ValueError("Alphabet must be 'NT' or 'AA'")
    method = str(Method).lower()
    if method not in ("p-distance", "jukes-cantor", "poisson"):
        raise ValueError("Method must be 'p-distance', 'Jukes-Cantor' or 'Poisson'")
    ind = str(Indels).lower()
    if ind not in ("score", "pairwise-delete"):
        raise ValueError("Indels must be 'score' or 'pairwise-delete'")
    rows = _rows(seqs)
    if len(rows) < 2:
        raise ValueError("Need at least two sequences")
    out = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if len(a) != len(b):
                _, al, _ = nwalign(a, b, Alphabet=kind)
                a, b = al[0], al[2]
            pairs = list(zip(a, b))
            if ind == "pairwise-delete":
                pairs = [p for p in pairs if "-" not in p]
            if not pairs:
                raise ValueError("No comparable positions between sequences")
            p = sum(x != y for x, y in pairs) / len(pairs)
            if method == "p-distance":
                d = p
            elif method == "poisson":
                d = -np.log(1 - p) if p < 1 else np.inf
            else:
                k = 3 / 4 if kind == "NT" else 19 / 20
                arg = 1 - p / k
                d = -k * np.log(arg) if arg > 0 else np.inf
            if not np.isfinite(d):
                raise ValueError("Distance is undefined (sequences saturated)")
            out.append(float(d))
    return np.array(out)


def _condensed(d):
    a = np.asarray(d, dtype=float)
    if a.dtype.kind not in "f" or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("Distances must be finite and non-negative")
    if a.ndim == 2:
        if a.shape[0] != a.shape[1] or not np.allclose(a, a.T) or np.any(np.diag(a) != 0):
            raise ValueError("Distance matrix must be symmetric with zero diagonal")
        return a[np.triu_indices(a.shape[0], 1)]
    n = int(round((1 + np.sqrt(1 + 8 * a.size)) / 2))
    if a.ndim != 1 or n * (n - 1) // 2 != a.size or n < 2:
        raise ValueError("Distances must be a condensed vector or a square matrix")
    return a


def seqlinkage(distances, method="average"):
    """Hierarchical clustering of a distance vector/matrix, returned as an (n-1) x 4 linkage matrix.

    Methods: single, complete, average, weighted, centroid, median.

    Example: seqlinkage([0.2, 0.5, 0.4])
    """
    meth = str(method).lower()
    if meth not in ("single", "complete", "average", "weighted", "centroid", "median"):
        raise ValueError("Unknown linkage method")
    return hierarchy.linkage(_condensed(distances), method=meth)


def seqneighjoin(distances):
    """Neighbour joining on a distance vector/matrix: rows [node i, node j, branch to i, branch to j].

    Leaves are 1..n, joined nodes n+1, ...; the last row joins the final pair.

    Example: seqneighjoin([5, 9, 9, 10, 10, 8])
    """
    c = _condensed(distances)
    n = int(round((1 + np.sqrt(1 + 8 * c.size)) / 2))
    if n < 3:
        raise ValueError("Need at least three taxa")
    D = np.zeros((n, n))
    D[np.triu_indices(n, 1)] = c
    D = D + D.T
    ids = list(range(1, n + 1))
    nxt = n + 1
    rows = []
    while len(ids) > 2:
        m = len(ids)
        r = D.sum(axis=1)
        Q = (m - 2) * D - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        i, j = np.unravel_index(int(np.argmin(Q)), Q.shape)
        if i > j:
            i, j = j, i
        bi = 0.5 * D[i, j] + (r[i] - r[j]) / (2 * (m - 2))
        bj = D[i, j] - bi
        rows.append([ids[i], ids[j], bi, bj])
        new = 0.5 * (D[i] + D[j] - D[i, j])
        keep = [k for k in range(m) if k not in (i, j)]
        D2 = np.zeros((len(keep) + 1, len(keep) + 1))
        D2[:-1, :-1] = D[np.ix_(keep, keep)]
        D2[-1, :-1] = D2[:-1, -1] = new[keep]
        D = D2
        ids = [ids[k] for k in keep] + [nxt]
        nxt += 1
    rows.append([ids[0], ids[1], D[0, 1] / 2, D[0, 1] / 2])
    return np.array(rows, dtype=float)


def _aligned(seqs):
    rows = _rows(seqs)
    if len({len(r) for r in rows}) != 1:
        raise ValueError("Sequences must have equal length (aligned)")
    return rows


def seqprofile(seqs, *, Alphabet="AA", Counts=False, Gaps="none", Ambiguous="ignore", Limits=None):
    """Column profile of aligned sequences: returns (matrix with one row per symbol, symbols).

    Alphabet 'NT' (ACGT), 'AA' (20 residues) or 'none' (observed symbols). Gaps: 'none', 'all' or 'noflanks'; counted gaps
    form a final row. Ambiguous 'count' spreads B, Z, X, N over compatible rows.

    Example: seqprofile(["ACGT", "ACGA"], Alphabet="NT")
    """
    rows = _aligned(seqs)
    kind = str(Alphabet).upper() if str(Alphabet).lower() != "none" else "NONE"
    if kind == "NT":
        symbols = "ACGT"
        rows = [_dna(r) for r in rows]
    elif kind == "AA":
        symbols = _AA
    elif kind == "NONE":
        symbols = "".join(sorted({c for r in rows for c in r if c not in "-."}))
    else:
        raise ValueError("Alphabet must be 'NT', 'AA' or 'none'")
    gaps = str(Gaps).lower()
    if gaps not in ("none", "all", "noflanks"):
        raise ValueError("Gaps must be 'none', 'all' or 'noflanks'")
    amb = str(Ambiguous).lower()
    if amb not in ("ignore", "count"):
        raise ValueError("Ambiguous must be 'ignore' or 'count'")
    length = len(rows[0])
    lo, hi = (1, length) if Limits is None else (int(Limits[0]), int(Limits[1]))
    if not 1 <= lo <= hi <= length:
        raise ValueError("Limits must lie within the alignment")
    prof = np.zeros((len(symbols) + (gaps != "none"), hi - lo + 1))
    spread = {"B": "DN", "Z": "EQ", "X": symbols, "N": symbols}
    for r in rows:
        stripped = r.rstrip("-.")
        first = len(r) - len(r.lstrip("-."))
        last = len(stripped)
        for k, col in enumerate(range(lo - 1, hi)):
            c = r[col]
            if c in "-.":
                if gaps == "all" or (gaps == "noflanks" and first <= col < last):
                    prof[-1, k] += 1
            elif c in symbols:
                prof[symbols.index(c), k] += 1
            elif amb == "count" and c in spread:
                members = [x for x in spread[c] if x in symbols]
                for x in members:
                    prof[symbols.index(x), k] += 1.0 / len(members)
    if not Counts:
        prof = prof / len(rows)
    return prof, symbols + ("-" if gaps != "none" else "")


def seqconsensus(seqs, *, Alphabet="AA", Ratio=None):
    """Consensus string of aligned sequences: most frequent symbol per column (ties go to the first symbol in order).

    With Ratio, columns whose top share is below it give N (NT) or X (AA).

    Example: seqconsensus(["ACGT", "ACGA", "TCGA"], Alphabet="NT")
    """
    prof, symbols = seqprofile(seqs, Alphabet=Alphabet, Counts=False)
    kind = str(Alphabet).upper()
    out = []
    for k in range(prof.shape[1]):
        col = prof[:, k]
        top = int(np.argmax(col))
        if col[top] == 0:
            out.append("-")
        elif Ratio is not None and col[top] < Ratio:
            out.append("N" if kind == "NT" else "X")
        else:
            out.append(symbols[top])
    return "".join(out)


def numeric_bio_align_functions():
    return (blosum, pam, nuc44, nwalign, swalign, seqpdist, seqlinkage, seqneighjoin, seqprofile, seqconsensus)
