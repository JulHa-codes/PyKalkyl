"""M32 segmentation and region commands: boundary tracing, Feret diameters, skeletons, geodesic weights, clustering."""

import heapq

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull

from .image_util_m32 import binary, choice, gray, outputs, real, scalar, vector

_DIRS = ("n", "ne", "e", "se", "s", "sw", "w", "nw")
_STEPS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def bwtraceboundary(BW, P, fstep, conn=8, N=np.inf, dir="clockwise"):
    """Trace one object contour from the boundary pixel P = [row col] and return its [row col] pixels.

    fstep is the compass direction (N, NE, E, SE, S, SW, W, NW) in which the search for the next
    object pixel begins; conn is 4 or 8; N limits the pixel count; dir is clockwise or counterclockwise.
    The contour begins at P and closes by repeating P at the end.

    Example: bwtraceboundary([[0,0,0,0],[0,1,1,0],[0,1,1,0],[0,0,0,0]], [2, 2], "E")
    """
    bw = binary(BW)
    p = vector(P, 2, "P").astype(int) - 1
    if conn not in (4, 8):
        raise ValueError("conn must be 4 or 8")
    start = _DIRS.index(choice(fstep, _DIRS, "fstep"))
    if conn == 4 and start % 2:
        raise ValueError("fstep must be N, E, S or W when conn is 4")
    limit = np.inf if N is None or (np.isscalar(N) and np.isinf(N)) else scalar(N, "N", 1, integer=True)
    sign = {"clockwise": 1, "counterclockwise": -1}[choice(dir, ("clockwise", "counterclockwise"), "dir")]
    if not (0 <= p[0] < bw.shape[0] and 0 <= p[1] < bw.shape[1]) or not bw[p[0], p[1]]:
        raise ValueError("P must be an object pixel inside BW")
    step = 2 if conn == 4 else 1
    rows, cols = bw.shape

    def inside(r, c):
        return 0 <= r < rows and 0 <= c < cols and bw[r, c]

    def advance(cur, first):
        for k in range(8 // step):
            idx = (first + sign * step * k) % 8
            r, c = cur[0] + _STEPS[idx][0], cur[1] + _STEPS[idx][1]
            if inside(r, c):
                prev = (first + sign * step * (k - 1)) % 8
                return (r, c), idx, (cur[0] + _STEPS[prev][0], cur[1] + _STEPS[prev][1]) if k else None
        return None, None, None

    path = [tuple(p)]
    cur, first_dir, first_move = tuple(p), start, None
    for _ in range(4 * bw.size + 8):
        if len(path) >= limit:
            break
        nxt, idx, last_bg = advance(cur, first_dir)
        if nxt is None:
            break
        if first_move is None:
            first_move = idx
        elif cur == tuple(p) and idx == first_move:
            break
        path.append(nxt)
        if step == 2:
            first_dir = (idx + sign * 6) % 8        # turn back one quarter after leaving a pixel
        else:
            if last_bg is None:
                last_bg = (cur[0] + _STEPS[(first_dir - sign) % 8][0], cur[1] + _STEPS[(first_dir - sign) % 8][1])
            delta = (last_bg[0] - nxt[0], last_bg[1] - nxt[1])
            first_dir = _STEPS.index(delta) if delta in _STEPS else (idx + sign * 5) % 8
        cur = nxt
    return np.array(path, dtype=float)[: int(min(len(path), limit))] + 1


def _components(bw, labels_in=None):
    if labels_in is not None:
        return labels_in, int(labels_in.max())
    return ndimage.label(bw, structure=np.ones((3, 3)))


def bwferet(BW, properties="all", *, nargout=1):
    """Compute maximum and minimum Feret diameters of every object, one entry per label.

    BW is binary (objects joined with 8-connectivity) or a label matrix. properties is 'all',
    'MaxFeretProperties' or 'MinFeretProperties'. The result is a dictionary of MaxDiameter, MaxAngle,
    MaxCoordinates ([x1 y1; x2 y2] per object) and the Min counterparts; angles are in degrees measured
    from the x axis with y pointing up. Pixels are treated as unit squares. The second output is the label matrix.

    Example: bwferet([[0,0,0,0],[0,1,1,0],[0,1,1,0],[0,0,0,0]])
    """
    raw = np.atleast_2d(real(BW, "BW"))
    if raw.ndim != 2:
        raise ValueError("BW must be a 2-D binary image or label matrix")
    mode = {"all": "all", "maxferetproperties": "max", "minferetproperties": "min"}.get(str(properties).lower())
    if mode is None:
        raise ValueError("properties must be 'all', 'MaxFeretProperties' or 'MinFeretProperties'")
    is_label = np.any((raw != 0) & (raw != 1)) or np.any(raw != np.round(raw)) or np.any(raw < 0)
    labels, count = _components(raw != 0, raw.astype(int) if is_label else None)
    maxd, maxa, maxc = np.zeros(count), np.zeros(count), np.zeros((count, 2, 2))
    mind, mina, minc = np.zeros(count), np.zeros(count), np.zeros((count, 2, 2))
    corners = np.array([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]])
    for k in range(1, count + 1):
        rr, cc = np.nonzero(labels == k)
        if not len(rr):
            continue
        pts = np.unique(np.concatenate([np.column_stack((cc + 1, rr + 1)) + c for c in corners]), axis=0)
        try:
            hull = pts[ConvexHull(pts).vertices]
        except Exception:  # degenerate hull cannot occur for unit squares, kept as a safety net
            hull = pts
        dist = np.linalg.norm(hull[:, None] - hull[None], axis=2)
        i, j = np.unravel_index(np.argmax(dist), dist.shape)
        i, j = min(i, j), max(i, j)
        a, b = hull[i], hull[j]
        maxd[k - 1] = dist[i, j]
        maxc[k - 1] = [a, b]
        maxa[k - 1] = _angle(a, b)
        best = (np.inf, None, None)
        for e in range(len(hull)):
            p0, p1 = hull[e], hull[(e + 1) % len(hull)]
            edge = p1 - p0
            norm = np.hypot(*edge)
            if norm == 0:
                continue
            normal = np.array([-edge[1], edge[0]]) / norm
            offsets = (hull - p0) @ normal
            far = int(np.argmax(np.abs(offsets)))
            width = abs(offsets[far])
            if width < best[0] - 1e-12:
                foot = hull[far] - offsets[far] * normal
                best = (width, hull[far], foot)
        mind[k - 1], (pa, pb) = best[0], (best[1], best[2])
        minc[k - 1] = [pa, pb]
        mina[k - 1] = _angle(pa, pb)
    out = {}
    if mode in ("all", "max"):
        out.update(MaxDiameter=maxd, MaxAngle=maxa, MaxCoordinates=maxc)
    if mode in ("all", "min"):
        out.update(MinDiameter=mind, MinAngle=mina, MinCoordinates=minc)
    return outputs(nargout, out, labels.astype(np.uint8 if count < 256 else np.uint32))


def _angle(a, b):
    ang = np.degrees(np.arctan2(-(b[1] - a[1]), b[0] - a[0]))
    if ang > 90:
        ang -= 180
    elif ang <= -90:
        ang += 180
    return float(ang)


def bwskel(BW, *, MinBranchLength=0):
    """Thin a 2-D binary image to a one-pixel-wide skeleton with Zhang-Suen iterations.

    The skeleton keeps the topology of each object and is 8-connected. Branch pruning is not supported,
    so MinBranchLength must stay 0. Output is logical.

    Example: bwskel(ones(5, 9))
    """
    bw = binary(BW)
    if scalar(MinBranchLength, "MinBranchLength", 0) != 0:
        raise ValueError("MinBranchLength other than 0 is not supported")
    img = np.pad(bw, 1).astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for phase in (0, 1):
            p = img
            n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
            total = sum(x.astype(int) for x in n)
            seq = sum(((n[i] == 0) & (n[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            if phase == 0:
                c1 = (n[0] * n[2] * n[4]) == 0
                c2 = (n[2] * n[4] * n[6]) == 0
            else:
                c1 = (n[0] * n[2] * n[6]) == 0
                c2 = (n[0] * n[4] * n[6]) == 0
            kill = (p[1:-1, 1:-1] == 1) & (total >= 2) & (total <= 6) & (seq == 1) & c1 & c2
            if kill.any():
                img[1:-1, 1:-1][kill] = 0
                changed = True
    return img[1:-1, 1:-1].astype(bool)


# ---------------------------------------------------------------- geodesic distance machinery
def _edges(shape, offsets):
    index = np.arange(int(np.prod(shape))).reshape(shape)
    src, dst, wts = [], [], []
    for off, w in offsets:
        s = tuple(slice(max(0, -o), shape[a] - max(0, o)) for a, o in enumerate(off))
        d = tuple(slice(max(0, o), shape[a] - max(0, -o)) for a, o in enumerate(off))
        src.append(index[s].ravel())
        dst.append(index[d].ravel())
        wts.append(np.full(src[-1].size, w))
    return np.concatenate(src), np.concatenate(dst), np.concatenate(wts)


def _seed_mask(shape, args, label):
    first = args[0]
    arr = np.asarray(first)
    if len(args) == 2:
        c, r = real(args[0], "C").astype(int).ravel(), real(args[1], "R").astype(int).ravel()
        if c.size != r.size or np.any(c < 1) or np.any(r < 1) or np.any(c > shape[1]) or np.any(r > shape[0]):
            raise ValueError("Seed coordinates are outside the image")
        m = np.zeros(shape, bool)
        m[r - 1, c - 1] = True
        return m
    if arr.shape == shape:
        return arr != 0
    ind = real(first, label).astype(int).ravel()
    if ind.size == 0 or np.any(ind < 1) or np.any(ind > np.prod(shape)):
        raise ValueError("Seed indices are outside the image")
    m = np.zeros(int(np.prod(shape)), bool)
    m[ind - 1] = True
    return m.reshape(shape, order="F")


def graydist(A, *args):
    """Gray-weighted geodesic distance from seed pixels.

    Forms: graydist(A, mask [, method]), graydist(A, C, R [, method]), graydist(A, ind [, method]); seeds
    are a logical mask, one-based column/row coordinates or column-major indices. Moving between neighbours
    costs the chamfer step times the mean of the two pixel values. method is chessboard (default),
    cityblock or quasi-euclidean.

    Example: graydist([[1, 1, 5], [1, 1, 5]], [[1, 0, 0], [0, 0, 0]], "cityblock")
    """
    a = np.atleast_2d(real(A, "A"))
    if a.ndim != 2 or np.any(a < 0):
        raise ValueError("A must be a non-negative 2-D array")
    args = list(args)
    method = "chessboard"
    if args and isinstance(args[-1], str):
        method = choice(args.pop(), ("chessboard", "cityblock", "quasi-euclidean"), "method")
    if len(args) not in (1, 2):
        raise ValueError("Supply seeds as mask, indices, or C and R")
    seeds = _seed_mask(a.shape, args, "ind")
    four = [((-1, 0), 1.0), ((1, 0), 1.0), ((0, -1), 1.0), ((0, 1), 1.0)]
    diag = [((-1, -1), 1.0), ((-1, 1), 1.0), ((1, -1), 1.0), ((1, 1), 1.0)]
    if method == "cityblock":
        offs = four
    elif method == "chessboard":
        offs = four + diag
    else:
        offs = four + [(o, np.sqrt(2)) for o, _ in diag]
    src, dst, w = _edges(a.shape, offs)
    flat = a.ravel()
    cost = w * 0.5 * (flat[src] + flat[dst])
    # a vanishing floor keeps zero-cost edges in the sparse structure
    graph = coo_matrix((np.maximum(cost, 1e-300), (src, dst)), shape=(a.size, a.size)).tocsr()
    result = dijkstra(graph, directed=True, indices=np.flatnonzero(seeds.ravel()), min_only=True)
    result[result < 1e-250] = 0.0
    return result.reshape(a.shape)


def gradientweight(I, sigma=1.5, *, RolloffFactor=3, WeightCutoff=0.25):
    """Edge-aware weights in [1e-3, 1]: large on flat areas, small near strong gradients.

    The gradient magnitude uses Gaussian derivatives of scale sigma and is scaled by its maximum g;
    the weight is (1 - g)^RolloffFactor, and values below WeightCutoff become 1e-3.

    Example: gradientweight([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]], 0.5)
    """
    img, _ = gray(I)
    s = scalar(sigma, "sigma", 0, exclusive_min=True)
    r = scalar(RolloffFactor, "RolloffFactor", 0, exclusive_min=True)
    cut = scalar(WeightCutoff, "WeightCutoff", 1e-3, 1)
    gx = ndimage.gaussian_filter(img, s, order=(0, 1), mode="nearest")
    gy = ndimage.gaussian_filter(img, s, order=(1, 0), mode="nearest")
    g = np.hypot(gx, gy)
    peak = g.max()
    g = g / peak if peak > 0 else g
    w = (1 - g) ** r
    w[w < cut] = 1e-3
    return w


def graydiffweight(I, *args, RolloffFactor=0.5, GrayDifferenceCutoff=np.inf):
    """Weights that grow as a pixel gets closer in value to a reference level.

    The reference is a scalar, the mean of a logical mask, or the mean at one-based column/row coordinates
    (C, R). With d the absolute difference in class-normalized units the weight is (d + 0.001)^-RolloffFactor;
    pixels with d above GrayDifferenceCutoff get the minimum weight 1.

    Example: graydiffweight([[0.1, 0.9], [0.1, 0.9]], 0.1)
    """
    img, _ = gray(I)
    if len(args) not in (1, 2):
        raise ValueError("Supply a reference value, a mask, or C and R")
    if len(args) == 2:
        ref = img[_seed_mask(img.shape, args, "C")].mean()
    else:
        arr = np.asarray(args[0])
        if arr.shape == img.shape:
            if not arr.any():
                raise ValueError("The mask must contain at least one pixel")
            ref = img[arr != 0].mean()
        else:
            ref = scalar(args[0], "refGrayVal")
    rolloff = scalar(RolloffFactor, "RolloffFactor", 0, exclusive_min=True)
    cutoff = np.inf if np.isinf(GrayDifferenceCutoff) else scalar(GrayDifferenceCutoff, "GrayDifferenceCutoff", 0)
    d = np.abs(img - ref)
    w = (d + 1e-3) ** -rolloff
    w[d > cutoff] = 1.0
    return w


def imsegfmm(W, *args, nargout=1):
    """Fast-marching foreground segmentation from seeds over a non-negative weight array.

    Forms: imsegfmm(W, mask, thresh) and imsegfmm(W, C, R, thresh) (3-D: C, R, P). Travel speed is
    W / max(W); the arrival-time map is scaled to a maximum of 1 and BW marks D <= thresh. Zero weights are
    unreachable (Inf). Outputs are BW and the normalized distance map D.

    Example: imsegfmm([[1, 1, 0.01, 0.01]], [[1, 0, 0, 0]], 0.5)
    """
    w = real(W, "W")
    if np.any(w < 0) or w.ndim not in (2, 3):
        raise ValueError("W must be a non-negative 2-D or 3-D array")
    w = np.atleast_2d(w)
    args = list(args)
    thresh = scalar(args.pop(), "thresh", 0, 1)
    if len(args) == 1:
        seeds = _seed_mask(w.shape, args, "mask")
    elif len(args) == w.ndim:
        m = np.zeros(w.shape, bool)
        idx = [real(a, "seed").astype(int).ravel() - 1 for a in args]
        if any(np.any(i < 0) for i in idx) or len({i.size for i in idx}) != 1:
            raise ValueError("Seed coordinates are invalid")
        axes = [1, 0] + ([2] if w.ndim == 3 else [])
        try:
            m[tuple(idx[axes.index(a)] for a in range(w.ndim))] = True
        except IndexError as exc:
            raise ValueError("Seed coordinates are outside the volume") from exc
        seeds = m
    else:
        raise ValueError("Supply a mask or one coordinate vector per dimension, then thresh")
    peak = w.max()
    if peak <= 0 or not seeds.any():
        raise ValueError("W needs positive weights and at least one seed")
    cost = np.full(w.shape, np.inf)
    np.divide(peak, w, out=cost, where=w > 0)          # travel time per unit length
    t = np.full(w.shape, np.inf)
    done = np.zeros(w.shape, bool)
    heap = []
    for s in zip(*np.nonzero(seeds & (w > 0))):
        t[s] = 0.0
        heapq.heappush(heap, (0.0, s))
    while heap:
        value, pos = heapq.heappop(heap)
        if done[pos]:
            continue
        done[pos] = True
        for ax in range(w.ndim):
            for sgn in (-1, 1):
                nb = list(pos)
                nb[ax] += sgn
                if not 0 <= nb[ax] < w.shape[ax]:
                    continue
                nb = tuple(nb)
                if done[nb] or not np.isfinite(cost[nb]):
                    continue
                known = []
                for ax2 in range(w.ndim):
                    best = np.inf
                    for s2 in (-1, 1):
                        q = list(nb)
                        q[ax2] += s2
                        if 0 <= q[ax2] < w.shape[ax2] and done[tuple(q)]:
                            best = min(best, t[tuple(q)])
                    if np.isfinite(best):
                        known.append(best)
                f = cost[nb]
                known.sort()
                new = known[0] + f
                for m in range(2, len(known) + 1):       # include another axis only while it can still lower the time
                    vals = known[:m]
                    if vals[-1] >= new:
                        break
                    s1, s2 = sum(vals), sum(v * v for v in vals)
                    disc = s1 * s1 - m * (s2 - f * f)
                    if disc < 0:
                        break
                    new = (s1 + np.sqrt(disc)) / m
                if new < t[nb]:
                    t[nb] = new
                    heapq.heappush(heap, (new, nb))
    finite = np.isfinite(t)
    d = t.copy()
    if finite.any() and d[finite].max() > 0:
        d[finite] /= d[finite].max()
    return outputs(nargout, d <= thresh, d)


# ---------------------------------------------------------------- k-means labelling
def _kmeans_labels(data, k, normalize, attempts, iterations, tol):
    if normalize:
        std = data.std(axis=0)
        z = (data - data.mean(axis=0)) / np.where(std > 0, std, 1)
    else:
        z = data
    if k > len(z):
        raise ValueError("k cannot exceed the number of pixels")
    best = (np.inf, None, None)
    for attempt in range(attempts):
        rng = np.random.default_rng(attempt)
        centers = [z[rng.integers(len(z))]]
        for _ in range(1, k):
            d2 = np.min(((z[:, None] - np.array(centers)[None]) ** 2).sum(2), axis=1)
            total = d2.sum()
            centers.append(z[rng.choice(len(z), p=d2 / total)] if total > 0 else z[rng.integers(len(z))])
        centers = np.array(centers)
        for _ in range(iterations):
            d2 = ((z[:, None] - centers[None]) ** 2).sum(2)
            lab = d2.argmin(1)
            new = centers.copy()
            for c in range(k):
                sel = lab == c
                new[c] = z[sel].mean(0) if sel.any() else z[d2.min(1).argmax()]
            moved = np.abs(new - centers).max()
            centers = new
            if moved < tol:
                break
        d2 = ((z[:, None] - centers[None]) ** 2).sum(2)
        lab = d2.argmin(1)
        cost = d2[np.arange(len(z)), lab].sum()
        if cost < best[0]:
            best = (cost, lab, centers)
    lab = best[1]
    cent = np.array([data[lab == c].mean(0) if (lab == c).any() else np.zeros(data.shape[1]) for c in range(k)])
    return lab, cent


def _label_dtype(k):
    return np.uint8 if k <= 255 else np.uint16 if k <= 65535 else np.uint32


def _kmeans_front(values, k, NormalizeInput, NumAttempts, MaxIterations, Threshold, nargout):
    k = scalar(k, "k", 1, integer=True)
    attempts = scalar(NumAttempts, "NumAttempts", 1, integer=True)
    iters = scalar(MaxIterations, "MaxIterations", 1, integer=True)
    tol = scalar(Threshold, "Threshold", 0, exclusive_min=True)
    spatial = values.shape[:-1]
    lab, cent = _kmeans_labels(values.reshape(-1, values.shape[-1]), k, bool(NormalizeInput), attempts, iters, tol)
    return outputs(nargout, (lab + 1).reshape(spatial).astype(_label_dtype(k)), cent)


def imsegkmeans(I, k, *, NormalizeInput=True, NumAttempts=3, MaxIterations=100, Threshold=1e-4, nargout=1):
    """Cluster the pixels of a grayscale, RGB or multichannel image into k labelled regions.

    Pixels (one feature per channel) are k-means clustered with seeded k-means++ starts, keeping the best of
    NumAttempts runs; NormalizeInput standardizes channels first. Returns labels 1..k and, as second output,
    the k-by-C cluster means in the input's units.

    Example: imsegkmeans([[0, 0, 9, 9], [0, 1, 9, 8]], 2)
    """
    a = np.asarray(I)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or a.ndim not in (2, 3):
        raise ValueError("I must be a finite 2-D image or M-by-N-by-C array")
    values = a.astype(float)[..., None] if a.ndim == 2 else a.astype(float)
    return _kmeans_front(values, k, NormalizeInput, NumAttempts, MaxIterations, Threshold, nargout)


def imsegkmeans3(V, k, *, NormalizeInput=True, NumAttempts=3, MaxIterations=100, Threshold=1e-4, nargout=1):
    """Cluster the voxels of a 3-D volume (optionally with a fourth channel dimension) into k labelled regions.

    Same procedure as imsegkmeans; returns a label volume of 1..k and the k-by-C centers.

    Example: imsegkmeans3(cat(3, zeros(2, 2), 9 * ones(2, 2)), 2)
    """
    a = np.asarray(V)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or a.ndim not in (3, 4):
        raise ValueError("V must be a finite M-by-N-by-P volume or M-by-N-by-P-by-C array")
    values = a.astype(float)[..., None] if a.ndim == 3 else a.astype(float)
    return _kmeans_front(values, k, NormalizeInput, NumAttempts, MaxIterations, Threshold, nargout)


# ---------------------------------------------------------------- superpixels
def superpixels(A, N, *, Compactness=10, Method="slic0", NumIterations=10, IsInputLab=False, nargout=1):
    """Oversegment a grayscale or RGB image into about N compact superpixels with SLIC.

    Method 'slic0' adapts the compactness per cluster, 'slic' keeps Compactness fixed. Labels are one-based,
    spatially connected, and returned with the realized count (second output). Grayscale input uses
    L = 100 * value.

    Example: superpixels(reshape(linspace(0, 1, 256), 16, 16), 4)
    """
    from .image_color import rgb2lab

    n_target = scalar(N, "N", 1, integer=True)
    m0 = scalar(Compactness, "Compactness", 0, exclusive_min=True)
    iters = scalar(NumIterations, "NumIterations", 1, integer=True)
    method = choice(Method, ("slic", "slic0"), "Method")
    arr = np.asarray(A)
    if arr.ndim == 2:
        img, _ = gray(A)
        lab = np.stack([100 * img, np.zeros_like(img), np.zeros_like(img)], axis=2)
    else:
        img, _ = _rgb_float(A)
        lab = img if IsInputLab else np.asarray(rgb2lab(img), dtype=float)
    rows, cols = lab.shape[:2]
    step = max(1.0, np.sqrt(rows * cols / n_target))
    ny, nx = max(1, int(round(rows / step))), max(1, int(round(cols / step)))
    cy = (np.arange(ny) + 0.5) * rows / ny
    cx = (np.arange(nx) + 0.5) * cols / nx
    centers = np.array([[*lab[int(y), int(x)], y, x] for y in cy for x in cx])
    yy, xx = np.mgrid[0:rows, 0:cols]
    comp = np.full(len(centers), float(m0))
    labels = np.zeros((rows, cols), int)
    for _ in range(iters):
        best = np.full((rows, cols), np.inf)
        maxc = np.full(len(centers), 1e-9)
        for ci, c in enumerate(centers):
            y0, y1 = max(0, int(c[3] - 2 * step)), min(rows, int(c[3] + 2 * step) + 1)
            x0, x1 = max(0, int(c[4] - 2 * step)), min(cols, int(c[4] + 2 * step) + 1)
            dc2 = ((lab[y0:y1, x0:x1] - c[:3]) ** 2).sum(2)
            ds2 = (yy[y0:y1, x0:x1] - c[3]) ** 2 + (xx[y0:y1, x0:x1] - c[4]) ** 2
            dist = dc2 + (comp[ci] / step) ** 2 * ds2
            win = best[y0:y1, x0:x1]
            upd = dist < win
            win[upd] = dist[upd]
            labels[y0:y1, x0:x1][upd] = ci
            if upd.any():
                maxc[ci] = max(maxc[ci], np.sqrt(dc2[upd].max()))
        for ci in range(len(centers)):
            sel = labels == ci
            if sel.any():
                centers[ci] = [*lab[sel].mean(0), yy[sel].mean(), xx[sel].mean()]
        if method == "slic0":
            comp = np.maximum(maxc, 1e-3)
            comp = np.minimum(comp, 40.0)
    labels = _connect(labels, int(step * step / 4) + 1)
    return outputs(nargout, labels.astype(float), float(labels.max()))


def _rgb_float(A):
    from .image_util_m32 import rgb
    return rgb(A)


def _connect(labels, min_size):
    out = np.zeros_like(labels)
    nxt = 1
    for value in np.unique(labels):
        comp, count = ndimage.label(labels == value)
        for c in range(1, count + 1):
            out[comp == c] = nxt
            nxt += 1
    sizes = np.bincount(out.ravel(), minlength=nxt)
    for lab_id in np.argsort(sizes[1:]) + 1:
        if sizes[lab_id] == 0 or sizes[lab_id] >= min_size:
            continue
        mask = out == lab_id
        ring = ndimage.binary_dilation(mask, structure=np.ones((3, 3))) & ~mask
        neighbours = out[ring]
        if neighbours.size:
            target = np.bincount(neighbours).argmax()
            out[mask] = target
            sizes[target] += sizes[lab_id]
            sizes[lab_id] = 0
    _, inv = np.unique(out, return_inverse=True)
    return inv.reshape(out.shape) + 1


# ---------------------------------------------------------------- 3-D region filtering
def bwpropfilt3(BW, prop, arg, keep="largest", conn=26):
    """Keep 3-D connected objects selected by a shape property.

    prop is Volume, EquivDiameter or Extent. arg is a [low high] range (objects inside it are kept) or a
    positive integer n, in which case the n largest (default) or smallest objects are kept according to
    keep. conn is 6, 18 or 26 (default).

    Example: bwpropfilt3(cat(3, [[1, 0, 0], [0, 0, 1]], [[1, 0, 0], [0, 0, 1]]), "Volume", [2, 2])
    """
    bw = binary(BW, "BW", 3)
    name = choice(prop, ("volume", "equivdiameter", "extent"), "prop")
    if conn not in (6, 18, 26):
        raise ValueError("conn must be 6, 18 or 26")
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[conn])
    labels, count = ndimage.label(bw, structure=structure)
    values = np.zeros(count)
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        vol = float(np.count_nonzero(labels[sl] == k))
        box = float(np.prod([s.stop - s.start for s in sl]))
        values[k - 1] = {"volume": vol, "equivdiameter": (6 * vol / np.pi) ** (1 / 3), "extent": vol / box}[name]
    a = real(arg, "range")
    if a.size == 2 and not isinstance(arg, (int, np.integer)):
        low, high = a.ravel()
        if low > high:
            raise ValueError("range must be nondecreasing")
        keep_ids = np.flatnonzero((values >= low) & (values <= high)) + 1
    else:
        n = scalar(arg, "n", 1, integer=True)
        order = np.argsort(-values if choice(keep, ("largest", "smallest"), "keep") == "largest" else values,
                           kind="stable")
        keep_ids = np.sort(order[:n]) + 1
    return np.isin(labels, keep_ids)
