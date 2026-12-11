"""Validation metrics, the network report and validation figures for Network Lab (STUDIO.md, WP4).

All report metrics are computed in original units: regression outputs are inverse-scaled before they are
compared with the raw targets; class metrics use the class labels of the dataset. Conventions:

* R² per target is 1 - SS_res / SS_tot (None when the target is constant); the overall `r2` is the mean
  over targets, `rmse`/`mae`/`mape` pool all targets (time steps of per-step targets are pooled too).
  `mape` is the mean absolute percentage error in percent over targets that are not zero.
* precision, recall and F1 are per class (one-vs-rest); `f1` (macro) and the macro precision/recall average
  the classes that occur in the split or are predicted; `f1_weighted` weights by support. `auc` is the macro
  one-vs-rest area under the ROC curve over classes with positive and negative samples (None otherwise).
* multi-label: every label is a binary problem at threshold 0.5; `accuracy` is the share of correct 0/1
  decisions.
"""

import math

import numpy as np

from . import nn_train
from .studio_files import json_safe

FIGURES = ("learning", "parity", "residuals", "histogram", "confusion", "roc", "pr", "sequence", "importance")
CURVE_POINTS = 500
SERIES_POINTS = 2000
HISTORY_POINTS = 2000
MAX_CURVE_CLASSES = 20


def _nan_none(v):
    return None if v is None or not math.isfinite(v) else float(v)


# ---------------------------------------------------------------- regression

def regression_metrics(y_true, y_pred, names=None):
    """{n, r2, rmse, mae, mape, per_target: [{name, r2, rmse, mae, mape}]} for (N,), (N, K) or (N, T, K) arrays.

    Example: regression_metrics([1, 2, 3], [1.1, 1.9, 3.2])
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size != yp.size:
        raise ValueError(f"Observed values {yt.shape} and predictions {yp.shape} differ in size")
    yp = yp.reshape(yt.shape)
    k = yt.shape[-1] if yt.ndim > 1 else 1
    yt, yp = yt.reshape(-1, k), yp.reshape(-1, k)
    err = yp - yt
    per = []
    for j in range(k):
        t, e = yt[:, j], err[:, j]
        sst = float(((t - t.mean()) ** 2).sum()) if t.size else 0.0
        ssr = float((e ** 2).sum())
        nz = t != 0
        per.append({"name": names[j] if names is not None and j < len(names) else f"y{j + 1}",
                    "r2": 1.0 - ssr / sst if sst > 0 else None,
                    "rmse": math.sqrt(ssr / t.size) if t.size else None,
                    "mae": float(np.abs(e).mean()) if t.size else None,
                    "mape": float(np.mean(np.abs(e[nz] / t[nz])) * 100) if nz.any() else None})
    r2s = [p["r2"] for p in per if p["r2"] is not None]
    nz = yt != 0
    return {"n": int(yt.shape[0]),
            "r2": float(np.mean(r2s)) if r2s else None,
            "rmse": math.sqrt(float((err ** 2).mean())) if err.size else None,
            "mae": float(np.abs(err).mean()) if err.size else None,
            "mape": float(np.mean(np.abs(err[nz] / yt[nz])) * 100) if nz.any() else None,
            "per_target": per}


def per_step_rmse(y_true, y_pred):
    """RMSE for every time step (horizon) of per-step outputs (N, T) or (N, T, K): list of length T."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(yt.shape)
    if yt.ndim < 2:
        raise ValueError("Per-step outputs need shape (N, T) or (N, T, K)")
    axes = (0,) + tuple(range(2, yt.ndim))
    return np.sqrt(((yp - yt) ** 2).mean(axis=axes)).tolist()


# ---------------------------------------------------------------- classification

def confusion_matrix(y_true_idx, y_pred_idx, k):
    """k x k counts: rows are true classes, columns predicted classes.

    Example: confusion_matrix([0, 1, 1], [0, 1, 0], 2)
    """
    t = np.asarray(y_true_idx, dtype=np.int64).ravel()
    p = np.asarray(y_pred_idx, dtype=np.int64).ravel()
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k)


def roc_curve(y_true_bin, score):
    """(fpr, tpr, thresholds) of a binary problem; starts at (0, 0) with threshold inf.

    Example: roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    """
    y = np.asarray(y_true_bin).ravel() > 0.5
    s = np.asarray(score, dtype=np.float64).ravel()
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), y.size - 1] if y.size else np.zeros(0, dtype=np.int64)
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    pos, neg = int(y.sum()), int(y.size - y.sum())
    tpr = np.r_[0.0, tp / pos] if pos else np.full(last.size + 1, np.nan)
    fpr = np.r_[0.0, fp / neg] if neg else np.full(last.size + 1, np.nan)
    return fpr, tpr, np.r_[np.inf, s[last]]


def auc(x, y):
    """Area under a curve by the trapezoidal rule (x monotone, increasing or decreasing).

    Example: auc([0, 0.5, 1], [0, 0.8, 1])
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None
    area = float(np.trapezoid(y, x))
    return -area if x[-1] < x[0] else area


def pr_curve(y_true_bin, score):
    """(recall, precision) of a binary problem by decreasing threshold; starts at recall 0, precision 1.

    Example: pr_curve([0, 1, 1], [0.2, 0.9, 0.6])
    """
    y = np.asarray(y_true_bin).ravel() > 0.5
    s = np.asarray(score, dtype=np.float64).ravel()
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), y.size - 1] if y.size else np.zeros(0, dtype=np.int64)
    tp = np.cumsum(y)[last]
    pos = int(y.sum())
    precision = tp / (last + 1)
    recall = tp / pos if pos else np.full(last.size, np.nan)
    return np.r_[0.0, recall], np.r_[1.0, precision]


def average_precision(y_true_bin, score):
    """Average precision: sum over thresholds of (recall increase) x precision; None without positives."""
    recall, precision = pr_curve(y_true_bin, score)
    if not np.isfinite(recall).all():
        return None
    return float(np.sum(np.diff(recall) * precision[1:]))


def _binary_auc(y_bin, score):
    y = np.asarray(y_bin) > 0.5
    if y.all() or not y.any():
        return None
    fpr, tpr, _ = roc_curve(y, score)
    return auc(fpr, tpr)


def classification_metrics(y_true, proba, classes=None, multi=False):
    """Accuracy, macro and weighted scores, AUC and per-class values (see the module notes).

    `y_true`: class indices (N,) / (N, T), one-hot rows, or 0/1 rows with `multi=True`; `proba`: class
    probabilities (N, K) / (N, T, K).

    Example: classification_metrics([0, 1, 1], [[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]], ["a", "b"])
    """
    p = np.asarray(proba, dtype=np.float64)
    k = p.shape[-1]
    p = p.reshape(-1, k)
    yt = np.asarray(y_true)
    labels = list(classes) if classes is not None else list(range(k))
    if multi:
        ybin = (yt.reshape(-1, k) > 0.5)
        pred = p > 0.5
        accuracy = float(np.mean(ybin == pred)) if ybin.size else None
    else:
        idx = np.argmax(yt.reshape(-1, k), axis=1) if yt.ndim >= 2 and yt.shape[-1] == k and \
            yt.reshape(-1, k).shape[0] == p.shape[0] else yt.reshape(-1).astype(np.int64)
        ybin = np.zeros((idx.size, k), dtype=bool)
        ybin[np.arange(idx.size), idx] = True
        pred_idx = np.argmax(p, axis=1)
        pred = np.zeros_like(ybin)
        pred[np.arange(pred_idx.size), pred_idx] = True
        accuracy = float(np.mean(pred_idx == idx)) if idx.size else None
    tp = (ybin & pred).sum(axis=0).astype(float)
    fp = (~ybin & pred).sum(axis=0).astype(float)
    fn = (ybin & ~pred).sum(axis=0).astype(float)
    support = ybin.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    per_class = []
    aucs = []
    for j in range(k):
        a = _binary_auc(ybin[:, j], p[:, j])
        if a is not None:
            aucs.append(a)
        per_class.append({"label": labels[j] if j < len(labels) else j, "precision": float(prec[j]),
                          "recall": float(rec[j]), "f1": float(f1[j]), "support": int(support[j]), "auc": a})
    active = (support > 0) | (pred.sum(axis=0) > 0)
    total = support.sum()
    return {"n": int(p.shape[0]), "accuracy": accuracy,
            "precision": float(prec[active].mean()) if active.any() else None,
            "recall": float(rec[active].mean()) if active.any() else None,
            "f1": float(f1[active].mean()) if active.any() else None,
            "f1_weighted": float((f1 * support).sum() / total) if total else None,
            "auc": float(np.mean(aucs)) if aucs else None,
            "per_class": per_class}


# ---------------------------------------------------------------- evaluation of a trained network

def _predict_split(net, dataset, split):
    """(z, outputs in original units or probabilities, y encoded, y raw) of a split, or None when empty."""
    x, y, y_raw = dataset.split(split)
    if x is None or x.shape[0] == 0:
        return None
    z = nn_train.forward_batches(net, nn_train._cast(net, x))
    out = net.head.predict_transform(z)
    if not dataset.classification:
        out = dataset.inverse_targets(out)
    return z, out, y, y_raw


def split_metrics(net, dataset, split, _pred=None):
    """Report metrics of one split ({} when the split is empty): loss plus regression or class metrics."""
    pred = _pred if _pred is not None else _predict_split(net, dataset, split)
    if pred is None:
        return {}
    z, out, y, y_raw = pred
    loss = float(net.loss(z, y)[0] + net.l2_penalty())
    if dataset.classification:
        m = classification_metrics(y_raw, out, dataset.classes, dataset.multi_label)
        keys = ("n", "accuracy", "precision", "recall", "f1", "f1_weighted", "auc")
    else:
        m = regression_metrics(y_raw, out, dataset.target_names)
        keys = ("n", "r2", "rmse", "mae", "mape")
    return {"loss": _nan_none(loss), **{key: m[key] for key in keys}}


def _focus_split(dataset):
    for split in ("test", "validation", "train"):
        if dataset.n(split):
            return split
    return None


def _score(net, dataset, x, y):
    z = nn_train.forward_batches(net, nn_train._cast(net, x))
    out = net.head.predict_transform(z)
    if dataset.classification:
        return nn_train.accuracy_score(y, out, dataset.multi_label)
    r2 = nn_train.r2_score(y, out)    # R² is unchanged by the per-target scaling
    return -math.inf if r2 is None else r2


def permutation_importance(net, dataset, split="test", n_repeats=5, seed=0, max_samples=2000):
    """Drop of the metric (R² or accuracy) when one input feature is shuffled across samples.

    Returns [{feature, mean, std}] sorted by decreasing mean. For windows and sequences a feature is shuffled
    as a whole sub-series (all time steps of a sample move together). Falls back to the validation or
    training split when `split` is empty; token inputs return [].

    Example: permutation_importance(net, dataset, n_repeats=3)
    """
    if dataset.tokens:
        return []
    if not dataset.n(split):
        split = _focus_split(dataset)
        if split is None:
            return []
    x, y, y_raw = dataset.split(split)
    rng = np.random.default_rng(seed)
    if x.shape[0] > max_samples:
        pick = np.sort(rng.choice(x.shape[0], max_samples, replace=False))
        x, y, y_raw = x[pick], y[pick], y_raw[pick]
    base = _score(net, dataset, x, y)
    names = dataset.feature_names
    f = x.shape[-1]
    out = []
    for j in range(f):
        drops = []
        for _ in range(int(n_repeats)):
            xp = x.copy()
            xp[..., j] = x[rng.permutation(x.shape[0])][..., j]
            drops.append(base - _score(net, dataset, xp, y))
        drops = np.asarray(drops, dtype=np.float64)
        out.append({"feature": names[j] if j < len(names) else f"x{j + 1}", "mean": float(drops.mean()),
                    "std": float(drops.std())})
    out.sort(key=lambda r: -r["mean"])
    return out


def _decimate(values, limit):
    values = list(values)
    if len(values) <= limit:
        return values
    idx = np.unique(np.linspace(0, len(values) - 1, limit).round().astype(int))
    return [values[i] for i in idx]


def _curve(xs, ys, limit=CURVE_POINTS):
    if xs.size > limit:
        idx = np.unique(np.linspace(0, xs.size - 1, limit).round().astype(int))
        xs, ys = xs[idx], ys[idx]
    return xs, ys


def _class_binary(dataset, y_raw, k):
    if dataset.multi_label:
        return np.asarray(y_raw).reshape(-1, k) > 0.5
    idx = np.asarray(y_raw).reshape(-1).astype(np.int64)
    out = np.zeros((idx.size, k), dtype=bool)
    out[np.arange(idx.size), idx] = True
    return out


def _series(dataset, split, out, y_raw):
    """First target in time order: observed and predicted (per-step targets: last step of every window)."""
    t = getattr(dataset, f"t_{dataset._key(split)}")
    order = np.argsort(t, kind="stable")
    if dataset.classification:
        if dataset.multi_label:
            obs = np.asarray(y_raw).reshape(len(t), -1, out.shape[-1])[:, -1, 0]
            pred = (out.reshape(len(t), -1, out.shape[-1])[:, -1, 0] > 0.5).astype(float)
        else:
            obs = np.asarray(y_raw).reshape(len(t), -1)[:, -1].astype(float)
            pred = np.argmax(out, axis=-1).reshape(len(t), -1)[:, -1].astype(float)
    else:
        k = out.shape[-1]
        obs = np.asarray(y_raw, dtype=np.float64).reshape(len(t), -1, k)[:, -1, 0]
        pred = np.asarray(out, dtype=np.float64).reshape(len(t), -1, k)[:, -1, 0]
    return t[order], obs[order], pred[order]


def _parts(net, dataset):
    """Everything report() and figures() share for the focus split."""
    split = _focus_split(dataset)
    if split is None:
        return None
    pred = _predict_split(net, dataset, split)
    return {"split": split, "pred": pred}


def report(net, dataset=None, history=None, *, figures=(), plots=None):
    """The network report of STUDIO.md as a JSON-safe dict, plus `figures` (ids of created figures).

    `dataset` and `history` default to the attributes that `nn_train.fit` attaches to the network.
    Confusion matrix, per-class values, curves, per-target values and the series use the test split, or the
    validation split without a test split.

    Example: report(net, dataset, history, figures=["learning", "parity"])
    """
    dataset = dataset if dataset is not None else getattr(net, "dataset", None)
    history = history if history is not None else getattr(net, "history", None)
    if dataset is None:
        raise ValueError("report() needs the dataset the network was trained on")
    rep = {"task": dataset.task, "status": history.status if history is not None else None,
           "epochs": len(history) if history is not None else 0,
           "best_epoch": history.best_epoch if history is not None else None,
           "elapsed": history.elapsed if history is not None else None,
           "total_params": net.total_params,
           "metrics": {}, "per_target": [], "classes": dataset.classes,
           "confusion": None, "per_class": [], "curves": {"roc": {}, "pr": {}},
           "history": {key: [] for key in ("epoch", "loss", "val_loss", "metric", "val_metric", "lr")},
           "importance": [], "series": {"observed": [], "predicted": []}}
    parts = _parts(net, dataset)
    for split in ("train", "validation", "test"):
        pred = parts["pred"] if parts is not None and parts["split"] == split else None
        rep["metrics"][split] = split_metrics(net, dataset, split, pred) or None
    if parts is not None:
        z, out, y, y_raw = parts["pred"]
        if dataset.classification:
            k = out.shape[-1]
            labels = dataset.classes if dataset.classes is not None else list(range(k))
            m = classification_metrics(y_raw, out, labels, dataset.multi_label)
            rep["per_class"] = m["per_class"]
            ybin = _class_binary(dataset, y_raw, k)
            p = out.reshape(-1, k)
            if not dataset.multi_label:
                rep["confusion"] = {"labels": labels,
                                    "matrix": confusion_matrix(np.argmax(ybin, axis=1), np.argmax(p, axis=1), k)}
            cols = range(k) if k > 2 or dataset.multi_label else range(1, 2) if k == 2 else range(k)
            for j in list(cols)[:MAX_CURVE_CLASSES]:
                if ybin[:, j].all() or not ybin[:, j].any():
                    continue
                key = str(labels[j])
                fpr, tpr, _ = roc_curve(ybin[:, j], p[:, j])
                fpr, tpr = _curve(fpr, tpr)
                rep["curves"]["roc"][key] = {"fpr": fpr, "tpr": tpr}
                rc, pc = pr_curve(ybin[:, j], p[:, j])
                rc, pc = _curve(rc, pc)
                rep["curves"]["pr"][key] = {"recall": rc, "precision": pc}
        else:
            rep["per_target"] = regression_metrics(y_raw, out, dataset.target_names)["per_target"]
        _, obs, prd = _series(dataset, parts["split"], out, y_raw)
        rep["series"] = {"observed": _decimate(obs, SERIES_POINTS), "predicted": _decimate(prd, SERIES_POINTS)}
        try:
            rep["importance"] = permutation_importance(net, dataset, parts["split"])
        except (ValueError, FloatingPointError):
            rep["importance"] = []
    if history is not None:
        for key in rep["history"]:
            rep["history"][key] = _decimate(getattr(history, key), HISTORY_POINTS)
    rep["figures"] = _make_figures(net, dataset, history, figures, plots) if figures else []
    return json_safe(rep)


# ---------------------------------------------------------------- figures

def session_plots():
    """The plot store of the PyKalkyl session that runs the calling code, or None.

    Scripts and console commands run in the session namespace, whose plotting commands are bound methods
    of the session's PlotStore; the caller frames are searched for that namespace.
    """
    import sys

    frame = sys._getframe(1)
    while frame is not None:
        g = frame.f_globals
        session = getattr(g, "session", None)
        store = getattr(session, "plots", None)
        if store is not None:
            return store
        frame = frame.f_back
    return None


_fallback = None


def _store(plots):
    global _fallback
    if plots is not None:
        return getattr(plots, "plots", plots)     # a PlotStore or a Session
    store = session_plots()
    if store is not None:
        return store
    if _fallback is None:
        from .plots import PlotStore

        _fallback = PlotStore()
    return _fallback


def figures(net, dataset=None, history=None, names=FIGURES, plots=None):
    """Create validation figures in the session's plot store; returns the new figure ids.

    `names` from learning, parity, residuals, histogram, confusion, roc, pr, sequence, importance; names that
    do not apply to the task are skipped. `plots` is a PlotStore or Session (default: the calling session).

    Example: figures(net, dataset, history, ["learning", "parity"])
    """
    return _make_figures(net, dataset, history, names, plots)


def _make_figures(net, dataset, history, names, plots):
    dataset = dataset if dataset is not None else getattr(net, "dataset", None)
    history = history if history is not None else getattr(net, "history", None)
    if isinstance(names, str):
        names = [names]
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise ValueError(f"Unknown figure {unknown[0]!r}; use {', '.join(FIGURES)}")
    store = _store(plots)
    parts = _parts(net, dataset) if dataset is not None else None
    ids = []
    for name in names:
        fid = _FIGURE_MAKERS[name](store, net, dataset, history, parts)
        if fid is not None:
            ids.append(fid)
    return ids


def _xy(values):
    return np.asarray([np.nan if v is None else float(v) for v in values], dtype=np.float64)


def _fig_learning(store, net, dataset, history, parts):
    if history is None or not len(history):
        return None
    fid = store.figure()
    epochs = np.asarray(history.epoch, dtype=np.float64)
    store.subplot(2, 1, 1)
    store.plot(epochs, _xy(history.loss), DisplayName="Training")
    if any(v is not None for v in history.val_loss):
        store.hold("on")
        store.plot(epochs, _xy(history.val_loss), DisplayName="Validation")
        store.hold("off")
    store.ylabel("Loss")
    store.title("Learning curves")
    store.legend()
    store.grid("on")
    store.subplot(2, 1, 2)
    store.plot(epochs, _xy(history.metric), DisplayName="Training")
    if any(v is not None for v in history.val_metric):
        store.hold("on")
        store.plot(epochs, _xy(history.val_metric), DisplayName="Validation")
        store.hold("off")
    store.xlabel("Epoch")
    store.ylabel("Accuracy" if history.metric_name == "accuracy" else "R²")
    store.legend()
    store.grid("on")
    return fid


def _regression_xy(dataset, parts):
    if parts is None or dataset.classification:
        return None
    _, out, _, y_raw = parts["pred"]
    k = out.shape[-1]
    obs = np.asarray(y_raw, dtype=np.float64).reshape(-1, k)[:, 0]
    pred = np.asarray(out, dtype=np.float64).reshape(-1, k)[:, 0]
    if obs.size > SERIES_POINTS:
        idx = np.unique(np.linspace(0, obs.size - 1, SERIES_POINTS).round().astype(int))
        obs, pred = obs[idx], pred[idx]
    return obs, pred


def _split_label(parts):
    return {"train": "training", "validation": "validation", "test": "test"}[parts["split"]]


def _fig_parity(store, net, dataset, history, parts):
    xy = _regression_xy(dataset, parts)
    if xy is None:
        return None
    obs, pred = xy
    fid = store.figure()
    store.scatter(obs, pred, 16, filled=True, DisplayName="Samples")
    lo, hi = float(min(obs.min(), pred.min())), float(max(obs.max(), pred.max()))
    store.hold("on")
    store.plot([lo, hi], [lo, hi], "--", DisplayName="Ideal")
    store.hold("off")
    name = dataset.target_names[0] if dataset.target_names else "target"
    store.xlabel(f"Observed {name}")
    store.ylabel(f"Predicted {name}")
    r2 = nn_train.r2_score(obs[:, None], pred[:, None])
    store.title(f"Parity ({_split_label(parts)} split" + (f", R² = {r2:.4f})" if r2 is not None else ")"))
    store.grid("on")
    return fid


def _fig_residuals(store, net, dataset, history, parts):
    xy = _regression_xy(dataset, parts)
    if xy is None:
        return None
    obs, pred = xy
    fid = store.figure()
    store.scatter(pred, pred - obs, 16, filled=True)
    store.yline(0)
    store.xlabel("Predicted")
    store.ylabel("Residual (predicted - observed)")
    store.title(f"Residuals ({_split_label(parts)} split)")
    store.grid("on")
    return fid


def _fig_histogram(store, net, dataset, history, parts):
    xy = _regression_xy(dataset, parts)
    if xy is None:
        return None
    obs, pred = xy
    fid = store.figure()
    store.histogram(pred - obs)
    store.xlabel("Residual (predicted - observed)")
    store.ylabel("Count")
    store.title(f"Residual distribution ({_split_label(parts)} split)")
    return fid


def _fig_confusion(store, net, dataset, history, parts):
    if parts is None or not dataset.classification or dataset.multi_label:
        return None
    _, out, _, y_raw = parts["pred"]
    k = out.shape[-1]
    ybin = _class_binary(dataset, y_raw, k)
    cm = confusion_matrix(np.argmax(ybin, axis=1), np.argmax(out.reshape(-1, k), axis=1), k)
    labels = [str(c) for c in (dataset.classes or range(k))]
    fid = store.figure()
    store.imagesc(cm.astype(np.float64))
    store.colorbar()
    store.xticks(list(range(1, k + 1)))
    store.yticks(list(range(1, k + 1)))
    store.xticklabels(labels)
    store.yticklabels(labels)
    store.xlabel("Predicted class")
    store.ylabel("True class")
    store.title(f"Confusion matrix ({_split_label(parts)} split)")
    return fid


def _binary_curves(dataset, parts, kind):
    if parts is None or not dataset.classification:
        return None
    _, out, _, y_raw = parts["pred"]
    k = out.shape[-1]
    ybin = _class_binary(dataset, y_raw, k)
    p = out.reshape(-1, k)
    labels = dataset.classes or list(range(k))
    cols = list(range(1, 2)) if k == 2 and not dataset.multi_label else list(range(k))
    curves = []
    for j in cols[:10]:
        if ybin[:, j].all() or not ybin[:, j].any():
            continue
        if kind == "roc":
            fpr, tpr, _ = roc_curve(ybin[:, j], p[:, j])
            curves.append((str(labels[j]), *_curve(fpr, tpr), auc(fpr, tpr)))
        else:
            r, pr = pr_curve(ybin[:, j], p[:, j])
            curves.append((str(labels[j]), *_curve(r, pr), average_precision(ybin[:, j], p[:, j])))
    return curves or None


def _fig_roc(store, net, dataset, history, parts):
    curves = _binary_curves(dataset, parts, "roc")
    if curves is None:
        return None
    fid = store.figure()
    store.hold("on")
    for label, x, y, a in curves:
        store.plot(x, y, DisplayName=f"{label} (AUC {a:.3f})" if a is not None else label)
    store.plot([0, 1], [0, 1], ":", DisplayName="Chance")
    store.hold("off")
    store.xlabel("False positive rate")
    store.ylabel("True positive rate")
    store.title(f"ROC curves ({_split_label(parts)} split)")
    store.legend(Location="southeast")
    store.grid("on")
    return fid


def _fig_pr(store, net, dataset, history, parts):
    curves = _binary_curves(dataset, parts, "pr")
    if curves is None:
        return None
    fid = store.figure()
    store.hold("on")
    for label, x, y, a in curves:
        store.plot(x, y, DisplayName=f"{label} (AP {a:.3f})" if a is not None else label)
    store.hold("off")
    store.xlabel("Recall")
    store.ylabel("Precision")
    store.title(f"Precision-recall curves ({_split_label(parts)} split)")
    store.legend(Location="southwest")
    store.grid("on")
    return fid


def _fig_sequence(store, net, dataset, history, parts):
    if parts is None:
        return None
    _, out, _, y_raw = parts["pred"]
    t, obs, pred = _series(dataset, parts["split"], out, y_raw)
    if t.size > SERIES_POINTS:
        idx = np.unique(np.linspace(0, t.size - 1, SERIES_POINTS).round().astype(int))
        t, obs, pred = t[idx], obs[idx], pred[idx]
    fid = store.figure()
    t = t.astype(np.float64) + 1.0
    store.plot(t, obs, DisplayName="Observed")
    store.hold("on")
    store.plot(t, pred, "--", DisplayName="Predicted")
    store.hold("off")
    store.xlabel("Time step" if dataset.layout == "windows" else "Sample")
    name = dataset.target_names[0] if dataset.target_names else "target"
    store.ylabel("Class index" if dataset.classification else name)
    store.title(f"Observed and predicted ({_split_label(parts)} split)")
    store.legend()
    store.grid("on")
    return fid


def _fig_importance(store, net, dataset, history, parts):
    if parts is None or dataset.tokens:
        return None
    imp = permutation_importance(net, dataset, parts["split"])
    if not imp:
        return None
    imp = imp[:30]
    fid = store.figure()
    store.bar([r["mean"] for r in imp])
    store.xticks(list(range(1, len(imp) + 1)))
    store.xticklabels([r["feature"] for r in imp])
    if len(imp) > 6:
        store.xtickangle(45)
    store.ylabel("Drop in " + ("accuracy" if dataset.classification else "R²"))
    store.title(f"Permutation importance ({_split_label(parts)} split)")
    return fid


_FIGURE_MAKERS = {"learning": _fig_learning, "parity": _fig_parity, "residuals": _fig_residuals,
                  "histogram": _fig_histogram, "confusion": _fig_confusion, "roc": _fig_roc, "pr": _fig_pr,
                  "sequence": _fig_sequence, "importance": _fig_importance}
