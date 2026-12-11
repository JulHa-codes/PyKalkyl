"""Text-analytics helpers on strings, token lists and count matrices (M32).

Token functions accept a list of words (returned as a list) or a plain string (split on whitespace and rejoined).
"""

import html
import re
import unicodedata
from collections import Counter

import numpy as np

_STOP = """a about above after again against all am an and any are aren't as at be because been before being below
between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few for
from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his
how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor not of
off on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's should shouldn't so
some such than that that's the their theirs them themselves then there there's these they they'd they'll they're
they've this those through to too under until up very was wasn't we we'd we'll we're we've were weren't what what's
when when's where where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're
you've your yours yourself yourselves""".split()


def _tokens(value, label="Words"):
    if isinstance(value, str):
        return value.split(), True
    arr = np.asarray(value)
    if arr.dtype.kind not in "US":
        raise ValueError(f"{label} must be a string or a list of strings")
    return [str(w) for w in arr.reshape(-1)], False


def _out(words, was_str):
    return " ".join(words) if was_str else list(words)


def _text(value, label="Text"):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _posint(n, label):
    if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(n)


def stopWords():
    """Built-in list of common English function words (lower case, own compilation, 170 entries).

    Example: stopWords()
    """
    return list(_STOP)


def removeStopWords(words, *, IgnoreCase=True):
    """Drop tokens that appear in the English stop-word list.

    Example: removeStopWords(["the", "cat", "is", "here"])
    """
    toks, s = _tokens(words)
    stop = set(_STOP)
    return _out([w for w in toks if (w.lower() if IgnoreCase else w) not in stop], s)


def removeWords(words, remove, *, IgnoreCase=True):
    """Drop tokens equal to any word of a given list.

    Example: removeWords(["a", "b", "c"], ["b"])
    """
    toks, s = _tokens(words)
    bad, _ = _tokens(remove, "Remove list")
    bad = {b.lower() for b in bad} if IgnoreCase else set(bad)
    return _out([w for w in toks if (w.lower() if IgnoreCase else w) not in bad], s)


def removeShortWords(words, length):
    """Drop tokens with at most the given number of characters.

    Example: removeShortWords(["an", "apple", "tree"], 2)
    """
    n = _posint(length, "Length")
    toks, s = _tokens(words)
    return _out([w for w in toks if len(w) > n], s)


def removeLongWords(words, length):
    """Drop tokens with at least the given number of characters.

    Example: removeLongWords(["an", "apple", "tree"], 5)
    """
    n = _posint(length, "Length")
    toks, s = _tokens(words)
    return _out([w for w in toks if len(w) < n], s)


def replaceWords(words, old, new, *, IgnoreCase=True):
    """Substitute tokens: each word of old is replaced by the matching entry of new (or the single new word).

    Example: replaceWords(["good", "bad"], ["bad"], ["poor"])
    """
    toks, s = _tokens(words)
    o, _ = _tokens(old, "Old words")
    n, _ = _tokens(new, "New words")
    if len(n) == 1:
        n = n * len(o)
    if len(o) != len(n):
        raise ValueError("New must be a single word or have as many entries as old")
    mapping = {(a.lower() if IgnoreCase else a): b for a, b in zip(o, n)}
    return _out([mapping.get(w.lower() if IgnoreCase else w, w) for w in toks], s)


def erasePunctuation(text, *, Type="all"):
    """Remove punctuation characters from a string (Type 'all', or 'ascii' for only ASCII punctuation).

    Example: erasePunctuation("Hello, world! (test)")
    """
    t = _text(text)
    kind = str(Type).lower()
    if kind not in ("all", "ascii"):
        raise ValueError("Type must be 'all' or 'ascii'")
    return "".join(c for c in t if not (unicodedata.category(c).startswith("P") and (kind == "all" or ord(c) < 128)))


def eraseTags(text):
    """Remove markup tags of the form <...> from a string.

    Example: eraseTags("<p>Hello <b>you</b></p>")
    """
    return re.sub(r"<[^<>]*>", "", _text(text))


def eraseURLs(text):
    """Remove http, https, ftp and www links from a string.

    Example: eraseURLs("see https://example.org/a?b=1 now")
    """
    return re.sub(r"(?:https?://|ftp://|www\.)[^\s<>\"']+", "", _text(text))


def decodeHTMLEntities(text):
    """Replace named and numeric HTML entities with their characters.

    Example: decodeHTMLEntities("Tom &amp; Jerry &lt;3")
    """
    return html.unescape(_text(text))


def splitParagraphs(text):
    """Split a string into paragraphs separated by blank lines, returned as a list.

    Example: splitParagraphs("one\\n\\ntwo\\nlines\\n\\nthree")
    """
    parts = re.split(r"\n\s*\n", _text(text).strip())
    return [p.strip() for p in parts if p.strip()]


def joinWords(words, delimiter=" "):
    """Join tokens into one string with a delimiter.

    Example: joinWords(["a", "b", "c"], "-")
    """
    toks, _ = _tokens(words)
    return str(delimiter).join(toks)


def wordTokenize(text):
    """Split text into word, number and single punctuation tokens.

    Example: wordTokenize("It's 5 o'clock, ok?")
    """
    return re.findall(r"\w+(?:'\w+)*|[^\w\s]", _text(text))


class _Porter:
    """Compact Porter stemmer (original 1980 rules)."""

    _vow = set("aeiou")

    def cons(self, w, i):
        c = w[i]
        if c in self._vow:
            return False
        if c == "y":
            return i == 0 or not self.cons(w, i - 1)
        return True

    def m(self, w):
        n, i = 0, 0
        L = len(w)
        while i < L and self.cons(w, i):
            i += 1
        while i < L:
            while i < L and not self.cons(w, i):
                i += 1
            if i >= L:
                break
            n += 1
            while i < L and self.cons(w, i):
                i += 1
        return n

    def has_vowel(self, w):
        return any(not self.cons(w, i) for i in range(len(w)))

    def dbl(self, w):
        return len(w) >= 2 and w[-1] == w[-2] and self.cons(w, len(w) - 1)

    def cvc(self, w):
        return (len(w) >= 3 and self.cons(w, len(w) - 1) and not self.cons(w, len(w) - 2)
                and self.cons(w, len(w) - 3) and w[-1] not in "wxy")

    def rep(self, w, rules, minm=0):
        for suf, new in rules:
            if w.endswith(suf):
                stem = w[:-len(suf)]
                if self.m(stem) > minm:
                    return stem + new
                return w
        return w

    def stem(self, w):
        if len(w) <= 2:
            return w
        if w.endswith("sses"):
            w = w[:-2]
        elif w.endswith("ies"):
            w = w[:-2]
        elif w.endswith("ss"):
            pass
        elif w.endswith("s"):
            w = w[:-1]
        flag = False
        if w.endswith("eed"):
            if self.m(w[:-3]) > 0:
                w = w[:-1]
        elif w.endswith("ed") and self.has_vowel(w[:-2]):
            w, flag = w[:-2], True
        elif w.endswith("ing") and self.has_vowel(w[:-3]):
            w, flag = w[:-3], True
        if flag:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif self.dbl(w) and w[-1] not in "lsz":
                w = w[:-1]
            elif self.m(w) == 1 and self.cvc(w):
                w += "e"
        if w.endswith("y") and self.has_vowel(w[:-1]):
            w = w[:-1] + "i"
        w = self.rep(w, [("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"),
                         ("abli", "able"), ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"),
                         ("ization", "ize"), ("ation", "ate"), ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
                         ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"),
                         ("biliti", "ble")])
        w = self.rep(w, [("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"),
                         ("ful", ""), ("ness", "")])
        for suf in ("al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou",
                    "ism", "ate", "iti", "ous", "ive", "ize"):
            if w.endswith(suf):
                stem = w[:-len(suf)]
                if self.m(stem) > 1 and (suf != "ion" or (stem and stem[-1] in "st")):
                    w = stem
                break
        if w.endswith("e"):
            stem = w[:-1]
            a = self.m(stem)
            if a > 1 or (a == 1 and not self.cvc(stem)):
                w = stem
        if self.m(w) > 1 and self.dbl(w) and w.endswith("l"):
            w = w[:-1]
        return w


def normalizeWords(words, *, Style="stem"):
    """Lower-case tokens and reduce them with the Porter stemmer (Style 'stem'); 'lemma' is not supported.

    Words shorter than three letters and non-alphabetic tokens are left alone.

    Example: normalizeWords(["running", "caresses", "relational"])
    """
    if str(Style).lower() != "stem":
        raise ValueError("Only Style 'stem' is supported")
    toks, s = _tokens(words)
    st = _Porter()
    return _out([st.stem(w.lower()) if w.isalpha() else w for w in toks], s)


def editDistance(str1, str2, *, Method="levenshtein"):
    """Edit distance between strings (insert, delete, substitute cost 1); lists give a pairwise matrix.

    Methods: levenshtein, damerau (adjacent swap also costs 1, restricted form), hamming (equal lengths).

    Example: editDistance("kitten", "sitting")
    """
    meth = str(Method).lower()
    if meth not in ("levenshtein", "damerau", "hamming"):
        raise ValueError("Method must be 'levenshtein', 'damerau' or 'hamming'")

    def one(a, b):
        if meth == "hamming":
            if len(a) != len(b):
                raise ValueError("Hamming distance needs equal-length strings")
            return sum(x != y for x, y in zip(a, b))
        d = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
        d[:, 0] = np.arange(len(a) + 1)
        d[0, :] = np.arange(len(b) + 1)
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
                if meth == "damerau" and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                    d[i, j] = min(d[i, j], d[i - 2, j - 2] + 1)
        return int(d[-1, -1])

    if isinstance(str1, str) and isinstance(str2, str):
        return one(str1, str2)
    a, _ = _tokens(str1, "str1")
    b, _ = _tokens(str2, "str2")
    return np.array([[one(x, y) for y in b] for x in a], dtype=int)


def _counts(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{label} must hold finite non-negative counts")
    a = a.astype(float)
    return a[None, :] if a.ndim == 1 else a


def _idf(nt, n, kind, corr):
    k = str(kind).lower()
    with np.errstate(divide="ignore", invalid="ignore"):
        if k == "normal":
            v = np.log(n / nt)
        elif k == "unary":
            v = np.ones_like(nt)
        elif k == "smooth":
            v = np.log(1 + n / nt)
        elif k == "max":
            v = np.log(1 + nt.max() / nt)
        elif k == "probabilistic":
            v = np.log((n - nt) / nt)
        elif k == "classic-bm25":
            v = np.log((n - nt + 0.5) / (nt + 0.5))
        elif k == "textrank":
            raw = np.log((n - nt + 0.5) / (nt + 0.5))
            v = np.where(nt <= n / 2, raw, corr * (np.mean(raw[nt > 0]) if np.any(nt > 0) else 0.0))
        else:
            raise ValueError("Unknown IDFWeight")
    return np.where((nt > 0) & np.isfinite(v), v, 0.0)


def tfidf(counts, newcounts=None, *, TFWeight="raw", IDFWeight="normal", Normalized=False):
    """TF-IDF weights of a documents-by-words count matrix (IDF from the first matrix, applied to newcounts if given).

    TFWeight: raw, binary, log. IDFWeight: normal, unary, smooth, max, probabilistic.

    Example: tfidf([[1, 0, 2], [0, 1, 1]])
    """
    c = _counts(counts, "Counts")
    target = c if newcounts is None else _counts(newcounts, "New counts")
    if target.shape[1] != c.shape[1]:
        raise ValueError("Both matrices need the same number of words")
    nt = np.sum(c > 0, axis=0).astype(float)
    idf = _idf(nt, c.shape[0], IDFWeight, 0.25)
    tf = str(TFWeight).lower()
    if tf == "raw":
        w = target
    elif tf == "binary":
        w = (target > 0).astype(float)
    elif tf == "log":
        w = np.where(target > 0, 1 + np.log(np.where(target > 0, target, 1)), 0.0)
    else:
        raise ValueError("TFWeight must be 'raw', 'binary' or 'log'")
    out = w * idf
    if Normalized:
        nrm = np.linalg.norm(out, axis=1, keepdims=True)
        out = np.divide(out, nrm, out=np.zeros_like(out), where=nrm > 0)
    return out


def cosineSimilarity(a, b=None):
    """Cosine similarity between rows of count/weight matrices (rows of a against rows of b, or of a itself).

    Zero rows give 0.

    Example: cosineSimilarity([[1, 0, 1], [0, 1, 1]])
    """
    x = _counts(a, "a")
    y = x if b is None else _counts(b, "b")
    if x.shape[1] != y.shape[1]:
        raise ValueError("Both matrices need the same number of columns")
    nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    den = nx[:, None] * ny[None, :]
    return np.divide(x @ y.T, den, out=np.zeros_like(den), where=den > 0)


def bm25Similarity(counts, queries=None, *, TFScaling=1.2, DocumentLengthScaling=0.75, IDFWeight="textrank",
                   IDFCorrection=0.25, DocumentLengthCorrection=0.0):
    """Okapi BM25 scores of documents (rows of counts) for queries (rows of a query count matrix, default the
    documents themselves); returns a documents-by-queries matrix.

    Example: bm25Similarity([[2, 0, 1], [0, 3, 1], [1, 1, 0]], [[1, 0, 0], [0, 1, 1]])
    """
    c = _counts(counts, "Counts")
    q = c if queries is None else _counts(queries, "Queries")
    if q.shape[1] != c.shape[1]:
        raise ValueError("Counts and queries need the same number of words")
    if TFScaling < 0 or not 0 <= DocumentLengthScaling <= 1:
        raise ValueError("TFScaling must be non-negative and DocumentLengthScaling within [0, 1]")
    n = c.shape[0]
    nt = np.sum(c > 0, axis=0).astype(float)
    idf = _idf(nt, n, IDFWeight, IDFCorrection)
    length = c.sum(axis=1)
    avg = length.mean()
    if avg <= 0:
        raise ValueError("All documents are empty")
    norm = TFScaling * (1 - DocumentLengthScaling + DocumentLengthScaling * length / avg)
    tf = c * (TFScaling + 1) / (c + norm[:, None]) + np.where(c > 0, DocumentLengthCorrection, 0.0)
    return (tf * idf) @ (q > 0).astype(float).T


def _ngrams(toks, n):
    return [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def topkwords(words, k=10):
    """The k most frequent tokens as [word, count] pairs (ties keep first-seen order).

    Example: topkwords(["a", "b", "a", "c", "a", "b"], 2)
    """
    toks, _ = _tokens(words)
    cnt = Counter(toks)
    return [[w, c] for w, c in sorted(cnt.items(), key=lambda kv: -kv[1])[:_posint(k, "k")]]


def topkngrams(words, k=10, n=2):
    """The k most frequent n-grams (space-joined) as [ngram, count] pairs.

    Example: topkngrams(["a", "b", "a", "b", "c"], 1, 2)
    """
    toks, _ = _tokens(words)
    cnt = Counter(_ngrams(toks, _posint(n, "n")))
    return [[w, c] for w, c in sorted(cnt.items(), key=lambda kv: -kv[1])[:_posint(k, "k")]]


def bleuEvaluationScore(candidate, references, *, NgramWeights=(0.25, 0.25, 0.25, 0.25)):
    """BLEU score of a candidate token list against one or more reference token lists (modified n-gram precision,
    brevity penalty with closest reference length, no smoothing).

    Example: bleuEvaluationScore(["the", "cat", "sat", "on", "a", "mat"], [["the", "cat", "sat", "on", "the", "mat"]], NgramWeights=[0.5, 0.5])
    """
    cand, _ = _tokens(candidate, "Candidate")
    refs_raw = references if isinstance(references, (list, tuple)) and references and \
        not isinstance(references[0], str) else [references]
    refs = [_tokens(r, "Reference")[0] for r in refs_raw]
    w = np.asarray(NgramWeights, dtype=float).reshape(-1)
    if w.size < 1 or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("NgramWeights must be non-negative and sum to 1")
    if not cand:
        return 0.0
    logs = 0.0
    for n, wt in enumerate(w, start=1):
        cc = Counter(_ngrams(cand, n))
        if not cc:
            return 0.0
        mx = Counter()
        for r in refs:
            for g, v in Counter(_ngrams(r, n)).items():
                mx[g] = max(mx[g], v)
        clipped = sum(min(v, mx[g]) for g, v in cc.items())
        if clipped == 0:
            return 0.0
        logs += wt * np.log(clipped / sum(cc.values()))
    c = len(cand)
    r = min((abs(len(x) - c), len(x)) for x in refs)[1]
    bp = 1.0 if c > r else float(np.exp(1 - r / c))
    return float(bp * np.exp(logs))


def rougeEvaluationScore(candidate, reference, *, NgramLength=1):
    """ROUGE-N between a candidate and a reference token list; returns (f-score, precision, recall).

    Example: rougeEvaluationScore(["the", "cat", "sat"], ["the", "cat", "sat", "down"], NgramLength=1)
    """
    cand, _ = _tokens(candidate, "Candidate")
    ref, _ = _tokens(reference, "Reference")
    n = _posint(NgramLength, "NgramLength")
    cc, rc = Counter(_ngrams(cand, n)), Counter(_ngrams(ref, n))
    overlap = sum(min(v, rc[g]) for g, v in cc.items())
    p = overlap / sum(cc.values()) if cc else 0.0
    r = overlap / sum(rc.values()) if rc else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return f, p, r


def numeric_bio_text_functions():
    return (stopWords, removeStopWords, removeWords, removeShortWords, removeLongWords, replaceWords,
            erasePunctuation, eraseTags, eraseURLs, decodeHTMLEntities, splitParagraphs, joinWords, wordTokenize,
            normalizeWords, editDistance, tfidf, cosineSimilarity, bm25Similarity, topkwords, topkngrams,
            bleuEvaluationScore, rougeEvaluationScore)
