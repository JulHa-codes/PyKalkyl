"""More text-analytics helpers: count models, n-grams, sentence/grapheme splitting, keyword and summary
ranking, latent semantic analysis, subword tokenisation and vocabulary lookups (M34).

Document collections: a string is one document, a list of strings is a list of documents (split on white
space), a list of lists of strings is a list of token lists.
"""

import math
import re
import unicodedata
from html.parser import HTMLParser

import numpy as np

from .bio_text_m32 import _STOP


def _docs(value, label="docs"):
    """Return (token lists, kind) with kind 'one', 'strings' or 'tokens'."""
    if isinstance(value, str):
        return [value.split()], "one"
    if isinstance(value, (list, tuple, np.ndarray)):
        items = list(value)
        if items and all(isinstance(d, str) for d in items):
            return [d.split() for d in items], "strings"
        if all(isinstance(d, (list, tuple, np.ndarray)) and all(isinstance(w, str) for w in d) for d in items):
            return [[str(w) for w in d] for d in items], "tokens"
    raise ValueError(f"{label} must be a string, a list of strings or a list of token lists")


def _restore(docs, kind):
    if kind == "tokens":
        return [list(d) for d in docs]
    joined = [" ".join(d) for d in docs]
    return joined[0] if kind == "one" else joined


def _ngram_list(tokens, n):
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _bag(rows, key, total_key):
    vocab = sorted({t for r in rows for t in r})
    index = {t: i for i, t in enumerate(vocab)}
    counts = np.zeros((len(rows), len(vocab)), dtype=int)
    for k, r in enumerate(rows):
        for t in r:
            counts[k, index[t]] += 1
    return {key: vocab, "Counts": counts, "NumDocuments": len(rows), total_key: len(vocab)}


def bagOfWords(docs):
    """Word counts per document, returned as a dict.

    Keys: Vocabulary (sorted unique tokens), Counts (documents x vocabulary integer matrix), NumDocuments, NumWords.

    Example: bagOfWords(["the cat sat", "the dog sat sat"])
    """
    rows, _ = _docs(docs)
    if not rows:
        raise ValueError("docs must not be empty")
    return _bag(rows, "Vocabulary", "NumWords")


def bagOfNgrams(docs, *, NgramLengths=(2,)):
    """N-gram counts per document, returned as a dict.

    Keys: Ngrams (sorted unique n-grams written with single spaces), Counts (documents x n-grams), NumDocuments,
    NumNgrams. NgramLengths lists the n-gram sizes to include.

    Example: bagOfNgrams(["a b c a b"], NgramLengths=[2])
    """
    rows, _ = _docs(docs)
    sizes = np.atleast_1d(np.asarray(NgramLengths))
    if sizes.dtype.kind not in "iu" and not np.all(sizes == np.round(sizes)) or np.any(sizes < 1):
        raise ValueError("NgramLengths must be positive integers")
    grams = [[g for n in sizes.astype(int) for g in _ngram_list(r, int(n))] for r in rows]
    return _bag(grams, "Ngrams", "NumNgrams")


def containsWords(docs, words, *, MatchAll=False):
    """For each document, whether it contains any (or with MatchAll every) one of the given words.

    Example: containsWords(["red apple", "green pear"], ["apple", "plum"])
    """
    rows, _ = _docs(docs)
    wanted = [words] if isinstance(words, str) else [str(w) for w in words]
    if not wanted:
        raise ValueError("words must not be empty")
    pick = all if MatchAll else any
    return np.array([pick(w in set(r) for w in wanted) for r in rows], dtype=bool)


def containsNgrams(docs, ngram):
    """For each document, whether the n-gram (a string of words or a list of words) occurs as consecutive tokens.

    Example: containsNgrams(["the red apple", "red the apple"], "the red")
    """
    rows, _ = _docs(docs)
    target = ngram.split() if isinstance(ngram, str) else [str(w) for w in ngram]
    if not target:
        raise ValueError("ngram must not be empty")
    n = len(target)
    return np.array([any(r[i:i + n] == target for i in range(len(r) - n + 1)) for r in rows], dtype=bool)


def _drop_columns(bag, keep, key):
    out = dict(bag)
    out[key] = [t for t, k in zip(bag[key], keep) if k]
    out["Counts"] = np.asarray(bag["Counts"])[:, keep]
    total = "NumWords" if key == "Vocabulary" else "NumNgrams"
    out[total] = len(out[key])
    return out


def _bag_key(bag):
    for key in ("Vocabulary", "Ngrams"):
        if isinstance(bag, dict) and key in bag and "Counts" in bag:
            return key
    return None


def removeInfrequentWords(docs, count):
    """Remove tokens whose total frequency over all documents is at most `count`.

    Works on documents (returns the same kind of collection) or on a bag dict from bagOfWords / bagOfNgrams.

    Example: removeInfrequentWords(["a b a", "a c"], 1)
    """
    if int(count) != count or count < 0:
        raise ValueError("count must be a non-negative integer")
    key = _bag_key(docs)
    if key:
        counts = np.asarray(docs["Counts"])
        return _drop_columns(docs, counts.sum(axis=0) > count, key)
    rows, kind = _docs(docs)
    freq = {}
    for r in rows:
        for t in r:
            freq[t] = freq.get(t, 0) + 1
    return _restore([[t for t in r if freq[t] > count] for r in rows], kind)


def removeNgrams(bag, ngrams):
    """Remove the listed entries (words or n-grams) from a bag dict made by bagOfWords or bagOfNgrams.

    Example: removeNgrams(bagOfNgrams(["a b c"]), ["a b"])
    """
    key = _bag_key(bag)
    if not key:
        raise ValueError("bag must be a dict made by bagOfWords or bagOfNgrams")
    banned = {ngrams} if isinstance(ngrams, str) else {str(g) for g in ngrams}
    return _drop_columns(bag, np.array([t not in banned for t in bag[key]], dtype=bool), key)


def replaceNgrams(docs, old, new):
    """Replace each occurrence of the n-gram `old` (words separated by spaces) by the words of `new`.

    Example: replaceNgrams(["new york is big"], "new york", "new_york")
    """
    rows, kind = _docs(docs)
    o = old.split() if isinstance(old, str) else [str(w) for w in old]
    n = new.split() if isinstance(new, str) else [str(w) for w in new]
    if not o:
        raise ValueError("old must not be empty")
    out = []
    for r in rows:
        res, i = [], 0
        while i < len(r):
            if r[i:i + len(o)] == o:
                res.extend(n)
                i += len(o)
            else:
                res.append(r[i])
                i += 1
        out.append(res)
    return _restore(out, kind)


def doclength(docs):
    """Number of tokens in each document.

    Example: doclength(["one two three", "four"])
    """
    return np.array([len(r) for r in _docs(docs)[0]], dtype=int)


_ABBREVIATIONS = ("mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "fig", "no", "inc",
                  "ltd", "co", "approx", "dept", "est")


def splitSentences(text, *, Abbreviations=None):
    """Split text into sentences at ., ! or ? followed by white space and a capital letter, digit or quote.

    Known abbreviations (Mr, Dr, e.g, ...; override with Abbreviations) and single initials do not end a
    sentence; a blank line always does.

    Example: splitSentences("Dr. Smith arrived. He sat down! Was it late? No.")
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    known = {a.lower().rstrip(".") for a in (_ABBREVIATIONS if Abbreviations is None else Abbreviations)}
    out = []
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        start = 0
        for m in re.finditer(r"[.!?]+[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])", block):
            head = block[start:m.start()]
            last = re.split(r"\s+", head)[-1].lstrip("\"'([").lower() if head else ""
            if m.group().startswith(".") and (last in known or re.fullmatch(r"[a-z]", last)):
                continue
            out.append(block[start:m.end()].strip())
            start = m.end()
        tail = block[start:].strip()
        if tail:
            out.append(tail)
    return out


def splitGraphemes(text):
    """Split a string into user-perceived characters: base letters with their combining marks, emoji sequences
    joined by zero-width joiners or skin-tone modifiers, flag pairs and CR-LF. A simplified rule set.

    Example: splitGraphemes("e\\u0301a")
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    out = []
    for ch in text:
        cp = ord(ch)
        extend = (unicodedata.category(ch) in ("Mn", "Me", "Mc") or cp == 0x200D or 0xFE00 <= cp <= 0xFE0F
                  or 0x1F3FB <= cp <= 0x1F3FF or 0xE0020 <= cp <= 0xE007F)
        if out and extend:
            out[-1] += ch
        elif out and out[-1].endswith("‍"):
            out[-1] += ch
        elif out and out[-1] == "\r" and ch == "\n":
            out[-1] += ch
        elif (out and 0x1F1E6 <= cp <= 0x1F1FF and len(out[-1]) == 1 and 0x1F1E6 <= ord(out[-1]) <= 0x1F1FF):
            out[-1] += ch
        else:
            out.append(ch)
    return out


class _TextExtractor(HTMLParser):
    _BLOCK = {"p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header", "footer",
              "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "hr"}
    _SKIP = {"script", "style", "template", "noscript", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self.hidden += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP:
            self.hidden = max(0, self.hidden - 1)
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def extractHTMLText(html):
    """Visible text of an HTML string: tags removed, script/style/head content dropped, entities decoded, blocks on
    separate lines and runs of white space collapsed.

    Example: extractHTMLText("<html><body><h1>Title</h1><p>One &amp; two</p></body></html>")
    """
    if not isinstance(html, str):
        raise ValueError("html must be a string")
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    lines = [" ".join(line.split()) for line in "".join(parser.parts).split("\n")]
    return "\n".join(line for line in lines if line)


def _words(text):
    return re.findall(r"\w+(?:'\w+)?", text.lower())


def rakeKeywords(text, *, MaxWords=None, NumKeywords=None, StopWords=None):
    """Keyword phrases by rapid automatic keyword extraction; returns (phrases, scores), best first.

    The text is cut at stop words and punctuation into candidate phrases; a word scores degree/frequency and a
    phrase the sum of its word scores. MaxWords discards longer phrases, NumKeywords keeps the first few.

    Example: rakeKeywords("Compatibility of systems of linear constraints over the set of natural numbers.")
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    stop = set(_STOP if StopWords is None else [str(w).lower() for w in StopWords])
    phrases = []
    for chunk in re.split(r"[^\w'\s]+|\n", text.lower()):
        current = []
        for w in re.findall(r"\w+(?:'\w+)?", chunk):
            if w in stop:
                if current:
                    phrases.append(tuple(current))
                current = []
            else:
                current.append(w)
        if current:
            phrases.append(tuple(current))
    if not phrases:
        raise ValueError("The text has no candidate phrases")
    freq, deg = {}, {}
    for ph in phrases:
        for w in ph:
            freq[w] = freq.get(w, 0) + 1
            deg[w] = deg.get(w, 0) + len(ph)
    seen = {}
    for ph in phrases:
        if MaxWords is None or len(ph) <= MaxWords:
            seen.setdefault(ph, sum(deg[w] / freq[w] for w in ph))
    ranked = sorted(seen.items(), key=lambda kv: -kv[1])
    if NumKeywords is not None:
        ranked = ranked[:int(NumKeywords)]
    return [" ".join(p) for p, _ in ranked], np.array([s for _, s in ranked])


def _similarity(sim, label="sim"):
    a = np.asarray(sim)
    if a.dtype.kind not in "biuf" or a.ndim != 2 or a.shape[0] != a.shape[1] or a.size == 0:
        raise ValueError(f"{label} must be a square numeric matrix")
    a = a.astype(float)
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{label} must hold finite non-negative weights")
    return a


def _pagerank(w, damping, tol=1e-12, limit=10000):
    n = w.shape[0]
    col = w.sum(axis=0)
    trans = np.where(col > 0, w / np.where(col > 0, col, 1.0), 1.0 / n)
    s = np.full(n, 1.0 / n)
    for _ in range(limit):
        new = (1 - damping) / n + damping * trans @ s
        if np.abs(new - s).sum() < tol:
            s = new
            break
        s = new
    return s / s.sum()


def textrankScores(sim, *, Damping=0.85):
    """Importance of graph nodes by the TextRank/PageRank iteration on a non-negative weight matrix sim
    (entry (i, j) = weight between nodes i and j). Returns scores that sum to 1; nodes without edges spread uniformly.

    Example: textrankScores([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    """
    if not 0 <= Damping < 1:
        raise ValueError("Damping must lie in [0, 1)")
    return _pagerank(_similarity(sim), Damping)


def lexrankScores(sim, *, Threshold=0.1, Damping=0.85):
    """LexRank centrality: entries of sim at or above Threshold become edges of an unweighted graph, then the
    PageRank iteration runs on it. Returns scores that sum to 1.

    Example: lexrankScores([[1, 0.5, 0.05], [0.5, 1, 0.2], [0.05, 0.2, 1]], Threshold=0.1)
    """
    if not 0 <= Damping < 1 or not 0 <= Threshold <= 1:
        raise ValueError("Damping must lie in [0, 1) and Threshold in [0, 1]")
    a = _similarity(sim)
    graph = (a >= Threshold).astype(float)
    np.fill_diagonal(graph, 0.0)
    return _pagerank(graph, Damping)


def mmrScores(sim, relevance, *, Lambda=0.7, NumSelected=None):
    """Maximal marginal relevance selection; returns (order, scores).

    Greedily picks the item maximising Lambda*relevance - (1 - Lambda)*(largest similarity to an already picked
    item). order holds 1-based indices in the order picked, scores the criterion value at each pick.

    Example: mmrScores([[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1]], [0.9, 0.8, 0.5], Lambda=0.5)
    """
    a = _similarity(sim)
    r = np.asarray(relevance, dtype=float).reshape(-1)
    if r.size != a.shape[0] or not np.all(np.isfinite(r)):
        raise ValueError("relevance needs one finite value per item")
    if not 0 <= Lambda <= 1:
        raise ValueError("Lambda must lie in [0, 1]")
    count = a.shape[0] if NumSelected is None else int(NumSelected)
    if not 1 <= count <= a.shape[0]:
        raise ValueError("NumSelected must be between 1 and the number of items")
    chosen, scores = [], []
    for _ in range(count):
        best, best_value = -1, -math.inf
        for i in range(a.shape[0]):
            if i in chosen:
                continue
            penalty = max((a[i, j] for j in chosen), default=0.0)
            value = Lambda * r[i] - (1 - Lambda) * penalty
            if value > best_value:
                best, best_value = i, value
        chosen.append(best)
        scores.append(best_value)
    return np.array(chosen) + 1, np.array(scores)


def extractSummary(text, *, NumSentences=3, Method="textrank"):
    """Pick the most central sentences of a text, returned in their original order.

    Sentences come from splitSentences; similarities are cosine similarities of tf-idf vectors without stop
    words; Method is 'textrank' or 'lexrank'.

    Example: extractSummary("Cats purr. Cats sleep a lot. Dogs bark loudly. Cats and dogs differ.", NumSentences=2)
    """
    sentences = splitSentences(text)
    if not sentences:
        raise ValueError("text has no sentences")
    k = int(NumSentences)
    if k != NumSentences or k < 1:
        raise ValueError("NumSentences must be a positive integer")
    kind = str(Method).lower()
    if kind not in ("textrank", "lexrank"):
        raise ValueError("Method must be 'textrank' or 'lexrank'")
    if k >= len(sentences):
        return sentences
    stop = set(_STOP)
    bag = _bag([[w for w in _words(s) if w not in stop] for s in sentences], "Vocabulary", "NumWords")
    counts = bag["Counts"].astype(float)
    n = counts.shape[0]
    if counts.shape[1] == 0:
        return sentences[:k]
    idf = np.log((1 + n) / (1 + (counts > 0).sum(axis=0))) + 1.0
    x = counts * idf
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.where(norms > 0, norms, 1.0)
    sim = x @ x.T
    np.fill_diagonal(sim, 0.0)
    scores = _pagerank(sim, 0.85) if kind == "textrank" else lexrankScores(sim + np.eye(n), Threshold=0.1)
    keep = sorted(np.argsort(-scores, kind="stable")[:k])
    return [sentences[i] for i in keep]


def textrankKeywords(text, *, Window=2, NumKeywords=10, Damping=0.85):
    """Keywords by TextRank: words (stop words removed) co-occurring within Window consecutive filtered words
    form a weighted graph whose PageRank scores rank them; returns (words, scores), best first.

    Example: textrankKeywords("graph ranking of words ranks words by graph links between words", NumKeywords=3)
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if int(Window) != Window or Window < 2 or int(NumKeywords) != NumKeywords or NumKeywords < 1:
        raise ValueError("Window must be an integer of at least 2 and NumKeywords a positive integer")
    stop = set(_STOP)
    seq = [w for w in _words(text) if w not in stop and len(w) > 1]
    vocab = list(dict.fromkeys(seq))
    if len(vocab) < 2:
        raise ValueError("The text needs at least two distinct content words")
    pos = {w: i for i, w in enumerate(vocab)}
    graph = np.zeros((len(vocab), len(vocab)))
    for i, w in enumerate(seq):
        for v in seq[i + 1:i + int(Window)]:
            if v != w:
                graph[pos[w], pos[v]] += 1
                graph[pos[v], pos[w]] += 1
    scores = textrankScores(graph, Damping=Damping)
    order = np.argsort(-scores, kind="stable")[:int(NumKeywords)]
    return [vocab[i] for i in order], scores[order]


def fitlsa(counts, numComponents, *, Weighting="none"):
    """Latent semantic analysis by truncated singular value decomposition; returns a dict.

    counts is a documents-by-terms matrix or a bag dict from bagOfWords. Weighting 'tfidf' multiplies the
    columns by log(N/df) + 1 first. Keys: SingularValues, Components (k x terms, sign fixed so the largest entry
    is positive), DocumentScores (documents x k) and, for a bag, Vocabulary.

    Example: fitlsa([[2, 0, 1], [0, 3, 1], [1, 1, 0], [2, 1, 1]], 2)
    """
    vocab = None
    if isinstance(counts, dict):
        if "Counts" not in counts:
            raise ValueError("A bag needs a Counts entry")
        vocab = counts.get("Vocabulary", counts.get("Ngrams"))
        counts = counts["Counts"]
    a = np.asarray(counts)
    if a.dtype.kind not in "biuf" or a.ndim != 2 or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("counts must be a non-negative documents-by-terms matrix")
    a = a.astype(float)
    k = int(numComponents)
    if k != numComponents or not 1 <= k <= min(a.shape):
        raise ValueError("numComponents must be an integer from 1 to min(documents, terms)")
    kind = str(Weighting).lower()
    if kind not in ("none", "tfidf"):
        raise ValueError("Weighting must be 'none' or 'tfidf'")
    if kind == "tfidf":
        df = np.maximum((a > 0).sum(axis=0), 1)
        a = a * (np.log(a.shape[0] / df) + 1.0)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    u, s, vt = u[:, :k], s[:k], vt[:k]
    flip = np.sign(vt[np.arange(k), np.argmax(np.abs(vt), axis=1)])
    flip[flip == 0] = 1.0
    vt, u = vt * flip[:, None], u * flip[None, :]
    out = {"SingularValues": s, "Components": vt, "DocumentScores": u * s}
    if vocab is not None:
        out["Vocabulary"] = list(vocab)
    return out


def subwordTokenize(words, vocab, *, UnknownToken="[UNK]", Prefix="##"):
    """Greedy longest-match-first subword split (WordPiece style) of each word using a vocabulary of pieces.

    The first piece of a word is looked up as is, later pieces with Prefix in front; a word that cannot be
    covered becomes UnknownToken. words is a string (split on white space) or a list of words; returns a list of tokens.

    Example: subwordTokenize("unaffable", ["un", "##aff", "##able", "##a", "##ble"])
    """
    tokens = words.split() if isinstance(words, str) else [str(w) for w in words]
    pieces = set([vocab] if isinstance(vocab, str) else [str(v) for v in vocab])
    if not pieces:
        raise ValueError("vocab must not be empty")
    out = []
    for word in tokens:
        parts, start, ok = [], 0, True
        while start < len(word):
            end = len(word)
            found = None
            while end > start:
                candidate = (Prefix if start else "") + word[start:end]
                if candidate in pieces:
                    found = candidate
                    break
                end -= 1
            if found is None:
                ok = False
                break
            parts.append(found)
            start = end
        out.extend(parts if ok and parts else [UnknownToken])
    return out


def _vocab(vocab):
    items = [vocab] if isinstance(vocab, str) else [str(v) for v in vocab]
    if len(set(items)) != len(items):
        raise ValueError("vocab entries must be unique")
    return items


def word2ind(vocab, words):
    """1-based vocabulary positions of words; words that are not in the vocabulary give 0.

    Example: word2ind(["cat", "dog", "bird"], ["dog", "fish", "cat"])
    """
    index = {w: i + 1 for i, w in enumerate(_vocab(vocab))}
    if isinstance(words, str):
        return index.get(words, 0)
    return np.array([index.get(str(w), 0) for w in words], dtype=int)


def ind2word(vocab, indices):
    """Vocabulary words at 1-based positions; positions outside 1..size give an empty string.

    Example: ind2word(["cat", "dog", "bird"], [2, 0, 3])
    """
    items = _vocab(vocab)
    a = np.asarray(indices)
    if a.dtype.kind not in "iuf" or np.any(a != np.round(a)):
        raise ValueError("indices must be integers")
    words = [items[i - 1] if 1 <= i <= len(items) else "" for i in a.reshape(-1).astype(int)]
    return words[0] if a.ndim == 0 else words


def isVocabularyWord(vocab, words):
    """For each word, whether it appears in the vocabulary.

    Example: isVocabularyWord(["cat", "dog"], ["dog", "fish"])
    """
    known = set(_vocab(vocab))
    if isinstance(words, str):
        return words in known
    return np.array([str(w) in known for w in words], dtype=bool)


def numeric_bio_text_m34_functions():
    return (bagOfWords, bagOfNgrams, containsWords, containsNgrams, removeInfrequentWords, removeNgrams,
            replaceNgrams, doclength, splitSentences, splitGraphemes, extractHTMLText, rakeKeywords,
            textrankScores, lexrankScores, mmrScores, extractSummary, textrankKeywords, fitlsa, subwordTokenize,
            word2ind, ind2word, isVocabularyWord)
