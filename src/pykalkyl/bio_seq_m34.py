"""Additional sequence functions: enzymes, oligonucleotide properties, isotope patterns, RNA structure, codon rates (M34).

Positions are 1-based. Sequences are strings (upper-cased internally); DNA and RNA letters are interchangeable
where it makes sense.
"""

import math
import re

import numpy as np

from .bio_seq_m32 import _FORMULA, _IUPAC_NT, text_of

_SYMMETRY = {"A": "T", "C": "G", "G": "C", "T": "A"}

# Protease rules: (regular expression of the recognition context, offset of the cut inside the match).
# The context is matched with look-around so that matches never overlap.
_PROTEASES = {
    "trypsin": (r"(?<=[KR])(?!P)", "after K or R, not before P"),
    "arg-c": (r"(?<=R)(?!P)", "after R, not before P"),
    "lys-c": (r"(?<=K)", "after K"),
    "chymotrypsin": (r"(?<=[FYW])(?!P)", "after F, Y or W, not before P"),
    "glu-c": (r"(?<=E)", "after E"),
    "asp-n": (r"(?=D)", "before D"),
    "cnbr": (r"(?<=M)", "after M"),
    "proline-endopeptidase": (r"(?<=P)(?!P)", "after P, not before another P"),
}

# Restriction enzymes: recognition site (IUPAC) with the top-strand cut marked by ^.
_ENZYMES = {
    "AluI": "AG^CT", "ApaI": "GGGCC^C", "AvaI": "C^YCGRG", "BamHI": "G^GATCC", "BglII": "A^GATCT",
    "ClaI": "AT^CGAT", "DpnII": "^GATC", "EcoRI": "G^AATTC", "EcoRV": "GAT^ATC", "HaeIII": "GG^CC",
    "HindIII": "A^AGCTT", "HinfI": "G^ANTC", "HpaII": "C^CGG", "KpnI": "GGTAC^C", "MspI": "C^CGG",
    "NcoI": "C^CATGG", "NdeI": "CA^TATG", "NheI": "G^CTAGC", "NotI": "GC^GGCCGC", "PstI": "CTGCA^G",
    "SacI": "GAGCT^C", "SalI": "G^TCGAC", "Sau3AI": "^GATC", "SmaI": "CCC^GGG", "SpeI": "A^CTAGT",
    "TaqI": "T^CGA", "XbaI": "T^CTAGA", "XhoI": "C^TCGAG",
}


def _seq(value, label="Sequence"):
    s = text_of(value, label).replace("U", "T")
    return s


def _nt_regex(site):
    out = []
    for c in site:
        if c not in _IUPAC_NT:
            raise ValueError(f"Unknown nucleotide symbol {c!r} in site")
        m = _IUPAC_NT[c]
        out.append(m if len(m) == 1 else f"[{m}]")
    return "".join(out)


def cleavelookup():
    """Table of built-in protease rules: maps each enzyme name to a short description of its cut rule.

    Example: cleavelookup()
    """
    return {name: rule[1] for name, rule in _PROTEASES.items()}


def cleave(seq, enzyme, position=None, *, MissedSites=0, Exception=None):
    """Cut a protein sequence at protease sites and return the fragments in order.

    enzyme is a name from cleavelookup or a regular expression describing the recognition site; for an
    expression, position gives the number of matched characters that stay on the left side of the cut
    (default: the whole match). MissedSites adds fragments spanning that many skipped sites; Exception is
    a regular expression whose matches suppress a cut that falls inside them.

    Example: cleave("AKRPAKGGRTT", "trypsin")
    """
    s = text_of(seq)
    if not s:
        raise ValueError("Sequence must not be empty")
    missed = int(MissedSites)
    if missed != MissedSites or missed < 0:
        raise ValueError("MissedSites must be a non-negative integer")
    cuts = []
    if isinstance(enzyme, str) and enzyme.lower() in _PROTEASES:
        pattern = re.compile(_PROTEASES[enzyme.lower()][0])
        cuts = [m.start() for m in pattern.finditer(s) if 0 < m.start() < len(s)]
    else:
        if not isinstance(enzyme, str) or not enzyme:
            raise ValueError("enzyme must be a known name or a non-empty pattern")
        try:
            pattern = re.compile(enzyme.upper())
        except re.error as exc:
            raise ValueError(f"Invalid pattern: {exc}") from None
        for m in pattern.finditer(s):
            offset = (m.end() - m.start()) if position is None else int(position)
            if offset < 0 or offset > m.end() - m.start():
                raise ValueError("position must lie within the matched pattern")
            at = m.start() + offset
            if 0 < at < len(s):
                cuts.append(at)
    if Exception is not None:
        banned = []
        for m in re.finditer(str(Exception).upper(), s):
            banned.extend(range(m.start() + 1, m.end()))
        cuts = [c for c in cuts if c not in set(banned)]
    cuts = sorted(set(cuts))
    edges = [0] + cuts + [len(s)]
    pieces = [s[a:b] for a, b in zip(edges[:-1], edges[1:])]
    out = []
    for k in range(missed + 1):
        for i in range(len(pieces) - k):
            out.append("".join(pieces[i:i + k + 1]))
    return out


def rebasecuts():
    """Table of built-in restriction enzymes: name -> recognition site with the top-strand cut marked by ^.

    Example: rebasecuts()
    """
    return dict(_ENZYMES)


def restrict(seq, enzyme):
    """Digest a DNA sequence with a restriction enzyme; returns (fragments, cut positions).

    enzyme is a name from rebasecuts or a site pattern (IUPAC letters, ^ marks the cut on the top strand).
    A cut position is the 1-based index of the last base before the cut. Both strands of a non-palindromic
    site are searched.

    Example: restrict("GGAATTCCGAATTCA", "EcoRI")
    """
    s = _seq(seq)
    if not s:
        raise ValueError("Sequence must not be empty")
    site = _ENZYMES.get(enzyme, enzyme) if isinstance(enzyme, str) else None
    if not site or site.count("^") != 1:
        raise ValueError("enzyme must be a known name or a site containing exactly one ^")
    site = site.upper()
    cut = site.index("^")
    plain = site.replace("^", "")
    cuts = set()
    for m in re.finditer(f"(?=({_nt_regex(plain)}))", s):
        cuts.add(m.start() + cut)
    rc = "".join(_SYMMETRY.get(c, c) for c in reversed(plain))
    if _is_ambiguous_free(plain) and rc != plain:
        for m in re.finditer(f"(?={rc})", s):
            cuts.add(m.start() + len(plain) - cut)
    cuts = sorted(c for c in cuts if 0 < c < len(s))
    edges = [0] + cuts + [len(s)]
    return [s[a:b] for a, b in zip(edges[:-1], edges[1:])], np.array(cuts, dtype=int)


def _is_ambiguous_free(site):
    return all(c in "ACGT" for c in site)


_NN = {"AA": (-7.9, -22.2), "AT": (-7.2, -20.4), "TA": (-7.2, -21.3), "CA": (-8.5, -22.7), "GT": (-8.4, -22.4),
       "CT": (-7.8, -21.0), "GA": (-8.2, -22.2), "CG": (-10.6, -27.2), "GC": (-9.8, -24.4), "GG": (-8.0, -19.9)}
_NN.update({"TT": _NN["AA"], "TG": _NN["CA"], "AC": _NN["GT"], "AG": _NN["CT"], "TC": _NN["GA"], "CC": _NN["GG"]})
# chain residue masses (nucleoside monophosphate minus water)
_DNA_MASS = {"A": 313.2076, "C": 289.1823, "G": 329.2070, "T": 304.1961}


def _stems(s, minimum, loop):
    count = 0
    n = len(s)
    for i in range(n):
        for j in range(i + 2 * minimum + loop - 1, n):
            ok = all(_SYMMETRY[s[i + k]] == s[j - k] for k in range(minimum))
            if ok and j - i + 1 - 2 * minimum >= loop:
                count += 1
    return count


def oligoprop(seq, *, HPBase=4, HPLoop=3, DimerLength=4, NaConc=0.05, OligoConc=2.5e-7):
    """Basic properties of a short DNA oligonucleotide, returned as a dict.

    Keys: Length, GC (percent), Weight (single strand, g/mol), Tm (Basic: 2/4 rule, SaltAdjusted: GC
    formula for the given sodium concentration in mol/L, NearestNeighbor: unified stacking parameters at
    OligoConc mol/L strand concentration), Hairpins (stems of at least HPBase bases with a loop of at
    least HPLoop) and Dimers (self-complementary stretches of at least DimerLength bases).

    Example: oligoprop("ATGCGTACCTGA")
    """
    s = _seq(seq)
    if not s or any(c not in "ACGT" for c in s):
        raise ValueError("Oligonucleotide must be a nonempty string of A, C, G, T or U")
    n = len(s)
    for label, v in (("HPBase", HPBase), ("HPLoop", HPLoop), ("DimerLength", DimerLength)):
        if int(v) != v or v < 1:
            raise ValueError(f"{label} must be a positive integer")
    if not (NaConc > 0 and OligoConc > 0):
        raise ValueError("NaConc and OligoConc must be positive")
    gc = sum(c in "GC" for c in s)
    basic = 4.0 * gc + 2.0 * (n - gc)
    salt = 81.5 + 16.6 * math.log10(NaConc) + 0.41 * 100.0 * gc / n - 675.0 / n
    h = sum(_NN[s[i:i + 2]][0] for i in range(n - 1))
    ds = sum(_NN[s[i:i + 2]][1] for i in range(n - 1))
    for end in (s[0], s[-1]):
        h += (0.1, 2.3)[end in "AT"]
        ds += (-2.8, 4.1)[end in "AT"]
    if s == "".join(_SYMMETRY[c] for c in reversed(s)):
        ds += -1.4
    ds += 0.368 * (n - 1) * math.log(NaConc)
    divisor = 1.0 if s == "".join(_SYMMETRY[c] for c in reversed(s)) else 4.0
    nn = h * 1000.0 / (ds + 1.987 * math.log(OligoConc / divisor)) - 273.15
    dimers = 0
    rc = "".join(_SYMMETRY[c] for c in reversed(s))
    for i in range(n - int(DimerLength) + 1):
        word = s[i:i + int(DimerLength)]
        dimers += len(re.findall(f"(?={re.escape(word)})", rc))
    weight = sum(_DNA_MASS[c] for c in s) + 18.0153 - 79.9799  # 5'-OH and 3'-OH ends
    return {"Length": n, "GC": 100.0 * gc / n, "Weight": float(weight),
            "Tm": {"Basic": float(basic), "SaltAdjusted": float(salt), "NearestNeighbor": float(nn)},
            "Hairpins": int(_stems(s, int(HPBase), int(HPLoop))), "Dimers": int(dimers)}


_ISOTOPES = {
    "H": ((1.00782503207, 0.999885), (2.0141017778, 0.000115)),
    "C": ((12.0, 0.9893), (13.0033548378, 0.0107)),
    "N": ((14.0030740048, 0.99636), (15.0001088982, 0.00364)),
    "O": ((15.99491461956, 0.99757), (16.99913170, 0.00038), (17.9991610, 0.00205)),
    "S": ((31.97207100, 0.9493), (32.97145876, 0.0076), (33.96786690, 0.0429), (35.96708076, 0.0002)),
    "P": ((30.97376163, 1.0),),
    "Na": ((22.9897692809, 1.0),),
    "F": ((18.99840322, 1.0),),
    "Cl": ((34.96885268, 0.7576), (36.96590259, 0.2424)),
    "Br": ((78.9183371, 0.5069), (80.9162906, 0.4931)),
    "I": ((126.904473, 1.0),),
    "Se": ((73.9224764, 0.0089), (75.9192136, 0.0937), (76.9199140, 0.0763), (77.9173091, 0.2377),
           (79.9165213, 0.4961), (81.9166994, 0.0873)),
}


def _composition(seq, formula):
    if formula:
        counts = {}
        text = str(seq).strip()
        if not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", text):
            raise ValueError("Formula must look like 'C6H12O6'")
        for el, num in re.findall(r"([A-Z][a-z]?)(\d*)", text):
            if el not in _ISOTOPES:
                raise ValueError(f"Element {el!r} is not supported")
            counts[el] = counts.get(el, 0) + (int(num) if num else 1)
        return counts
    s = text_of(seq)
    unknown = sorted({c for c in s if c not in _FORMULA})
    if not s or unknown:
        raise ValueError("Peptide must be a nonempty string of the 20 standard amino acid letters")
    counts = {"C": 0, "H": 2, "N": 0, "O": 1, "S": 0}
    for c in s:
        for el, k in zip("CHNOS", _FORMULA[c]):
            counts[el] += k
    return {k: v for k, v in counts.items() if v}


def isotopicdist(seq, *, Formula=False, Charge=1, Cutoff=1e-6):
    """Isotope pattern of a peptide (one-letter codes) or a chemical formula; returns (m/z, probability).

    With Formula=True the first argument is a formula such as 'C6H12O6' (elements H, C, N, O, S, P, Na, F,
    Cl, Br, I, Se). Peaks are merged per nominal mass (probability-weighted mean mass), probabilities sum to
    1, peaks below Cutoff are dropped. Charge divides the masses (protons are not added to the mass).

    Example: isotopicdist("ACDEF", Charge=1)
    """
    if int(Charge) != Charge or Charge < 1:
        raise ValueError("Charge must be a positive integer")
    if not 0 <= Cutoff < 1:
        raise ValueError("Cutoff must lie in [0, 1)")
    counts = _composition(seq, bool(Formula))
    dist = {0: (1.0, 0.0)}  # nominal offset -> (probability, probability-weighted mass)
    for el, number in counts.items():
        iso = _ISOTOPES[el]
        base = round(iso[0][0])
        atom = {}
        for mass, p in iso:
            k = round(mass) - base
            pa, ma = atom.get(k, (0.0, 0.0))
            atom[k] = (pa + p, ma + p * (mass - base))
        for _ in range(number):
            new = {}
            for k1, (p1, m1) in dist.items():
                for k2, (p2, m2) in atom.items():
                    p, m = new.get(k1 + k2, (0.0, 0.0))
                    new[k1 + k2] = (p + p1 * p2, m + p1 * m2 + p2 * m1)
            dist = {k: v for k, v in new.items() if v[0] > Cutoff * 1e-3}
    nominal = sum(round(_ISOTOPES[el][0][0]) * number for el, number in counts.items())
    keys = sorted(k for k, v in dist.items() if v[0] >= Cutoff)
    prob = np.array([dist[k][0] for k in keys])
    mass = np.array([nominal + dist[k][1] / dist[k][0] for k in keys])
    total = prob.sum()
    return mass / Charge, prob / total


def joinseq(seq1, seq2, *, MinOverlap=1):
    """Join two sequences at their longest exact suffix/prefix overlap; returns (joined sequence, overlap length).

    Without an overlap of at least MinOverlap characters the sequences are simply concatenated (overlap 0).

    Example: joinseq("ACGTAC", "TACGGA")
    """
    a, b = text_of(seq1, "seq1"), text_of(seq2, "seq2")
    if not a or not b:
        raise ValueError("Both sequences must be nonempty")
    if int(MinOverlap) != MinOverlap or MinOverlap < 1:
        raise ValueError("MinOverlap must be a positive integer")
    for k in range(min(len(a), len(b)), int(MinOverlap) - 1, -1):
        if a[-k:] == b[:k]:
            return a + b[k:], k
    return a + b, 0


def seqinsertgaps(seq, positions, number=1, *, Gap="-"):
    """Insert gap characters into a sequence.

    positions is either a list of 1-based residue positions (a block of `number` gaps goes in front of each; a
    position one past the end appends) or an aligned string whose gap pattern is copied.

    Example: seqinsertgaps("ACGT", [2, 5], 2)
    """
    s = text_of(seq)
    if not isinstance(Gap, str) or len(Gap) != 1:
        raise ValueError("Gap must be a single character")
    if isinstance(positions, str):
        template = positions
        if len(template.replace(Gap, "").replace("-", "")) != len(s):
            raise ValueError("The template must contain as many residues as the sequence")
        out, i = [], 0
        for c in template:
            if c in (Gap, "-"):
                out.append(Gap)
            else:
                out.append(s[i])
                i += 1
        return "".join(out)
    pos = np.atleast_1d(np.asarray(positions))
    if pos.dtype.kind not in "iuf" or np.any(pos != np.round(pos)) or np.any(pos < 1) or np.any(pos > len(s) + 1):
        raise ValueError("positions must be integers from 1 to length+1")
    if int(number) != number or number < 1:
        raise ValueError("number must be a positive integer")
    counts = {}
    for p in pos.astype(int):
        counts[p] = counts.get(p, 0) + int(number)
    out = []
    for i in range(1, len(s) + 2):
        out.append(Gap * counts.get(i, 0))
        if i <= len(s):
            out.append(s[i - 1])
    return "".join(out)


def seqmatch(queries, library, *, Exact=False, IgnoreCase=True):
    """Find library entries that match query sequences; returns, per query, the 1-based indices of matches.

    Exact requires equality; otherwise the query may occur anywhere inside an entry. A single string as
    queries gives one index array, a list gives a list of arrays.

    Example: seqmatch(["ACG", "TTT"], ["GGACGT", "ACG", "CCC"])
    """
    single = isinstance(queries, str)
    qs = [queries] if single else list(queries)
    lib = [library] if isinstance(library, str) else list(library)
    if not qs or not lib or not all(isinstance(x, str) for x in qs + lib):
        raise ValueError("queries and library must be nonempty strings or lists of strings")
    fold = (lambda t: t.upper()) if IgnoreCase else (lambda t: t)
    out = []
    for q in qs:
        k = fold(q)
        hits = [i + 1 for i, entry in enumerate(lib) if (fold(entry) == k if Exact else k in fold(entry))]
        out.append(np.array(hits, dtype=int))
    return out[0] if single else out


def seqdotplot(seq1, seq2, window=1, number=1):
    """Dot-plot matrix: entry (i, j) is 1 when at least `number` of the `window` characters starting at i in
    seq1 and j in seq2 agree position by position.

    Example: seqdotplot("ACGTA", "ACGAA", 2, 2)
    """
    a, b = text_of(seq1, "seq1"), text_of(seq2, "seq2")
    w, k = int(window), int(number)
    if w != window or k != number or w < 1 or not 1 <= k <= w:
        raise ValueError("window must be a positive integer and number an integer from 1 to window")
    if len(a) < w or len(b) < w:
        raise ValueError("Sequences must be at least as long as the window")
    xa = np.frombuffer(a.encode(), dtype=np.uint8)
    xb = np.frombuffer(b.encode(), dtype=np.uint8)
    eq = (xa[:, None] == xb[None, :]).astype(int)
    rows, cols = len(a) - w + 1, len(b) - w + 1
    total = sum(eq[d:d + rows, d:d + cols] for d in range(w))
    return (total >= k).astype(int)


def seqlogo(seqs, *, Alphabet="DNA", SmallSampleCorrection=False):
    """Sequence-logo heights from aligned sequences; returns (heights, symbols).

    heights[s, p] = frequency(s, p) * (log2(alphabet size) - entropy(p)) in bits; with SmallSampleCorrection the
    entropy is increased by (alphabet size - 1)/(2 ln 2 n). Gaps and unknown letters are ignored.

    Example: seqlogo(["ACGT", "ACGA", "ACGT"])
    """
    kind = str(Alphabet).upper()
    letters = {"DNA": "ACGT", "RNA": "ACGU", "AA": "ACDEFGHIKLMNPQRSTVWY"}.get(kind)
    if letters is None:
        raise ValueError("Alphabet must be 'DNA', 'RNA' or 'AA'")
    rows = [seqs] if isinstance(seqs, str) else list(seqs)
    rows = [text_of(r) for r in rows]
    if not rows or len({len(r) for r in rows}) != 1 or len(rows[0]) == 0:
        raise ValueError("seqs must be a nonempty list of equal-length strings")
    if kind == "DNA":
        rows = [r.replace("U", "T") for r in rows]
    length = len(rows[0])
    counts = np.zeros((len(letters), length))
    for r in rows:
        for p, c in enumerate(r):
            i = letters.find(c)
            if i >= 0:
                counts[i, p] += 1
    n = counts.sum(axis=0)
    heights = np.zeros_like(counts)
    for p in range(length):
        if n[p] == 0:
            continue
        f = counts[:, p] / n[p]
        nz = f > 0
        h = -np.sum(f[nz] * np.log2(f[nz]))
        if SmallSampleCorrection:
            h += (len(letters) - 1) / (2.0 * math.log(2.0) * n[p])
        heights[:, p] = f * max(math.log2(len(letters)) - h, 0.0)
    return heights, letters


def randseq(n, *, Alphabet="DNA", Weights=None, Seed=None):
    """Random sequence of length n over DNA, RNA or amino acid letters (optionally weighted); Seed makes it repeatable.

    Example: randseq(12, Alphabet="DNA", Seed=1)
    """
    if int(n) != n or n < 1:
        raise ValueError("n must be a positive integer")
    letters = {"DNA": "ACGT", "RNA": "ACGU", "AMINO": "ARNDCQEGHILKMFPSTWYV", "AA": "ARNDCQEGHILKMFPSTWYV"}.get(
        str(Alphabet).upper())
    if letters is None:
        raise ValueError("Alphabet must be 'DNA', 'RNA' or 'AMINO'")
    if Weights is None:
        p = np.full(len(letters), 1.0 / len(letters))
    else:
        p = np.asarray(Weights, dtype=float).reshape(-1)
        if p.size != len(letters) or np.any(p < 0) or p.sum() <= 0 or not np.all(np.isfinite(p)):
            raise ValueError(f"Weights must be {len(letters)} non-negative numbers with a positive sum")
        p = p / p.sum()
    rng = np.random.default_rng(Seed)
    return "".join(rng.choice(list(letters), size=int(n), p=p))


def cigar2align(cigar, reference, read, *, Gap="-"):
    """Rebuild a two-row alignment from a CIGAR string, the reference segment and the read.

    Operations M, = and X pair characters, I puts a gap into the reference row, D and N put a gap into the read
    row, S consumes (and hides) read characters, H and P consume nothing. Returns [reference row, read row].

    Example: cigar2align("2M1I2M", "ACGT", "ACTGT")
    """
    ref, rd = text_of(reference, "reference"), text_of(read, "read")
    if not isinstance(cigar, str) or not re.fullmatch(r"(?:\d+[MIDNSHP=X])+", cigar):
        raise ValueError("cigar must be a string such as '4M1I3M'")
    top, bottom, i, j = [], [], 0, 0
    for num, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        k = int(num)
        if op in "M=X":
            if i + k > len(ref) or j + k > len(rd):
                raise ValueError("cigar is longer than the sequences")
            top.append(ref[i:i + k])
            bottom.append(rd[j:j + k])
            i, j = i + k, j + k
        elif op == "I":
            if j + k > len(rd):
                raise ValueError("cigar is longer than the read")
            top.append(Gap * k)
            bottom.append(rd[j:j + k])
            j += k
        elif op in "DN":
            if i + k > len(ref):
                raise ValueError("cigar is longer than the reference")
            top.append(ref[i:i + k])
            bottom.append(Gap * k)
            i += k
        elif op == "S":
            if j + k > len(rd):
                raise ValueError("cigar is longer than the read")
            j += k
    if i != len(ref) or j != len(rd):
        raise ValueError("cigar does not consume the whole reference and read")
    return ["".join(top), "".join(bottom)]


_BRACKETS = ("()", "[]", "{}", "<>")


def _pairs_to_dotbracket(pairs, n):
    pairs = sorted((min(a, b), max(a, b)) for a, b in pairs)
    used = set()
    for a, b in pairs:
        if a < 1 or b > n or a == b or a in used or b in used:
            raise ValueError("Pairs must be distinct positions within the sequence length")
        used.update((a, b))
    layers = []
    kind = {}
    for a, b in pairs:
        for k, layer in enumerate(layers):
            if all(not (a < c < b < d or c < a < d < b) for c, d in layer):
                layer.append((a, b))
                kind[(a, b)] = k
                break
        else:
            layers.append([(a, b)])
            kind[(a, b)] = len(layers) - 1
    if len(layers) > len(_BRACKETS):
        raise ValueError("Too many crossing pairs for bracket notation")
    chars = ["."] * n
    for (a, b), k in kind.items():
        chars[a - 1], chars[b - 1] = _BRACKETS[k]
    return "".join(chars)


def rnaconvert(structure, *, Length=None):
    """Convert between dot-bracket text and base-pair data.

    A dot-bracket string (brackets (), [], {}, <> allow pseudoknots) gives a k-by-2 array of 1-based pairs. A
    symmetric 0/1 pairing matrix gives the dot-bracket string; so does a k-by-2 pair list when Length (the
    number of bases) is supplied.

    Example: rnaconvert("((..))")
    """
    if isinstance(structure, str):
        stacks = {o: [] for o, _ in _BRACKETS}
        close = {c: o for o, c in _BRACKETS}
        pairs = []
        for i, ch in enumerate(structure, 1):
            if ch in stacks:
                stacks[ch].append(i)
            elif ch in close:
                if not stacks[close[ch]]:
                    raise ValueError("Unbalanced brackets in structure")
                pairs.append((stacks[close[ch]].pop(), i))
            elif ch not in ".-":
                raise ValueError(f"Unexpected character {ch!r} in structure")
        if any(stacks.values()):
            raise ValueError("Unbalanced brackets in structure")
        return np.array(sorted(pairs), dtype=int).reshape(-1, 2)
    a = np.asarray(structure)
    if a.ndim != 2 or a.dtype.kind not in "biuf":
        raise ValueError("structure must be a string, a pair list or a square 0/1 matrix")
    if Length is None:
        if a.shape[0] != a.shape[1] or not np.array_equal(a, a.T) or not np.all((a == 0) | (a == 1)):
            raise ValueError("Without Length the input must be a symmetric 0/1 matrix")
        i, j = np.nonzero(np.triu(a, 1))
        return _pairs_to_dotbracket(list(zip((i + 1).tolist(), (j + 1).tolist())), a.shape[0])
    if a.shape[1] != 2 or int(Length) != Length or Length < 1:
        raise ValueError("A pair list needs two columns and a positive integer Length")
    return _pairs_to_dotbracket([(int(x), int(y)) for x, y in a], int(Length))


_PAIR_SCORE = {("G", "C"): 3, ("C", "G"): 3, ("A", "U"): 2, ("U", "A"): 2, ("G", "U"): 1, ("U", "G"): 1}


def rnafold(seq, *, MinLoop=3):
    """Secondary structure by weighted base-pair maximisation (not a thermodynamic model).

    A dynamic program maximises the sum of pair weights G-C 3, A-U 2, G-U 1 without pseudoknots and with at
    least MinLoop unpaired bases inside every hairpin. Returns (dot-bracket string, total weight).

    Example: rnafold("GGGAAAUCC")
    """
    s = text_of(seq).replace("T", "U")
    if not s or any(c not in "ACGU" for c in s):
        raise ValueError("Sequence must be a nonempty string of A, C, G, U or T")
    m = int(MinLoop)
    if m != MinLoop or m < 0:
        raise ValueError("MinLoop must be a non-negative integer")
    n = len(s)
    best = np.zeros((n + 1, n + 1), dtype=int)  # best[i][j]: segment i..j-1
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length
            v = best[i + 1][j]
            v = max(v, best[i][j - 1])
            w = _PAIR_SCORE.get((s[i], s[j - 1]), 0)
            if w and j - i - 1 > m:
                v = max(v, best[i + 1][j - 1] + w)
            for k in range(i + 1, j):
                v = max(v, best[i][k] + best[k][j])
            best[i][j] = v
    chars = ["."] * n
    stack = [(0, n)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        if best[i][j] == best[i + 1][j]:
            stack.append((i + 1, j))
        elif best[i][j] == best[i][j - 1]:
            stack.append((i, j - 1))
        elif (w := _PAIR_SCORE.get((s[i], s[j - 1]), 0)) and j - i - 1 > m and best[i][j] == best[i + 1][j - 1] + w:
            chars[i], chars[j - 1] = "(", ")"
            stack.append((i + 1, j - 1))
        else:
            for k in range(i + 1, j):
                if best[i][j] == best[i][k] + best[k][j]:
                    stack.extend(((i, k), (k, j)))
                    break
    return "".join(chars), int(best[0][n])


def dnds(seq1, seq2, *, Method="NG"):
    """Synonymous and nonsynonymous substitution rates between two aligned coding sequences; returns (dN, dS).

    Counts sites and differences per codon, averaging over the shortest mutational paths and skipping
    paths through stop codons, then applies the Jukes-Cantor correction -3/4 ln(1 - 4p/3). Rates of
    saturated data (p >= 3/4) are infinite. Method must be 'NG' (Nei-Gojobori counting).

    Example: dnds("ATGCTACTAAAA", "ATGCTGCTAAAG")
    """
    if str(Method).upper() != "NG":
        raise ValueError("Only Method 'NG' is available")
    a, b = text_of(seq1, "seq1").replace("U", "T"), text_of(seq2, "seq2").replace("U", "T")
    if len(a) != len(b) or len(a) % 3 or not a:
        raise ValueError("Sequences must have equal length divisible by 3")
    from .bio_seq_m32 import _STD, _BASES

    table = {x + y + z: _STD[16 * i + 4 * j + k] for i, x in enumerate(_BASES) for j, y in enumerate(_BASES)
             for k, z in enumerate(_BASES)}
    for s in (a, b):
        for i in range(0, len(s), 3):
            if s[i:i + 3] not in table:
                raise ValueError("Sequences may contain only A, C, G, T/U")
    sites = syn_sites = 0.0
    syn = non = 0.0

    def site_s(codon):
        total = 0.0
        for pos in range(3):
            for c in "ACGT":
                if c == codon[pos]:
                    continue
                other = codon[:pos] + c + codon[pos + 1:]
                if table[other] == "*" and table[codon] != "*":
                    continue
                total += table[other] == table[codon]
        return total / 3.0

    def paths(c1, c2):
        diff = [p for p in range(3) if c1[p] != c2[p]]
        if not diff:
            return 0.0, 0.0
        from itertools import permutations

        s_tot = n_tot = used = 0
        for order in permutations(diff):
            cur, s_cnt, n_cnt, ok = c1, 0, 0, True
            for p in order:
                nxt = cur[:p] + c2[p] + cur[p + 1:]
                if table[nxt] == "*" and table[c2] != "*":
                    ok = False
                    break
                if table[nxt] == table[cur]:
                    s_cnt += 1
                else:
                    n_cnt += 1
                cur = nxt
            if ok:
                s_tot, n_tot, used = s_tot + s_cnt, n_tot + n_cnt, used + 1
        if not used:
            return 0.0, float(len(diff))
        return s_tot / used, n_tot / used

    for i in range(0, len(a), 3):
        c1, c2 = a[i:i + 3], b[i:i + 3]
        if table[c1] == "*" or table[c2] == "*":
            continue
        syn_sites += (site_s(c1) + site_s(c2)) / 2.0
        sites += 3.0
        s_d, n_d = paths(c1, c2)
        syn, non = syn + s_d, non + n_d
    non_sites = sites - syn_sites
    if syn_sites <= 0 or non_sites <= 0:
        raise ValueError("Sequences have no countable synonymous or nonsynonymous sites")

    def jc(p):
        return float("inf") if p >= 0.75 else abs(-0.75 * math.log(1.0 - 4.0 * p / 3.0))

    return jc(non / non_sites), jc(syn / syn_sites)


def numeric_bio_seq_m34_functions():
    return (cleavelookup, cleave, rebasecuts, restrict, oligoprop, isotopicdist, joinseq, seqinsertgaps, seqmatch,
            seqdotplot, seqlogo, randseq, cigar2align, rnaconvert, rnafold, dnds)
