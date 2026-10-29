"""Classification, regression and ranking metrics from scratch."""
import numpy as np


# ---------- classification ----------

def confusion_matrix(y_true, y_pred, labels=None):
    labels = np.unique(np.concatenate([y_true, y_pred])) if labels is None else np.asarray(labels)
    index = {c: i for i, c in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)  # rows = actual, cols = predicted
    for t, p in zip(y_true, y_pred):
        cm[index[t], index[p]] += 1
    return cm


def precision_recall_f1(y_true, y_pred, average="binary", pos_label=1):
    if average == "binary":
        tp = np.sum((y_pred == pos_label) & (y_true == pos_label))
        fp = np.sum((y_pred == pos_label) & (y_true != pos_label))
        fn = np.sum((y_pred != pos_label) & (y_true == pos_label))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f1

    cm = confusion_matrix(y_true, y_pred)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    if average == "micro":
        p = tp.sum() / (tp.sum() + fp.sum())
        r = tp.sum() / (tp.sum() + fn.sum())
        return p, r, 2 * p * r / (p + r)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_c = np.nan_to_num(tp / (tp + fp))
        r_c = np.nan_to_num(tp / (tp + fn))
        f_c = np.nan_to_num(2 * p_c * r_c / (p_c + r_c))
    if average == "macro":
        return p_c.mean(), r_c.mean(), f_c.mean()
    support = cm.sum(axis=1)  # weighted
    w = support / support.sum()
    return np.sum(w * p_c), np.sum(w * r_c), np.sum(w * f_c)


def roc_curve(y_true, scores):
    order = np.argsort(-scores, kind="mergesort")
    y, s = y_true[order], scores[order]
    # keep the last index of each distinct score so ties move together
    distinct = np.where(np.diff(s))[0]
    thresh_idx = np.r_[distinct, len(s) - 1]
    tps = np.cumsum(y)[thresh_idx]
    fps = (thresh_idx + 1) - tps
    tpr = np.r_[0, tps / tps[-1]]
    fpr = np.r_[0, fps / fps[-1]]
    return fpr, tpr, np.r_[np.inf, s[thresh_idx]]


def roc_auc_trapezoid(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    return np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)


def average_ranks(x):
    # 1-based ranks, ties get the average rank
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def roc_auc_rank(y_true, scores):
    """Mann-Whitney U: P(score_pos > score_neg)."""
    ranks = average_ranks(scores)
    n_pos = np.sum(y_true == 1)
    n_neg = len(y_true) - n_pos
    return (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def average_precision(y_true, scores):
    # AP = sum_k (R_k - R_{k-1}) * P_k over distinct thresholds (tied scores move together)
    order = np.argsort(-scores, kind="mergesort")
    y, s = y_true[order], scores[order]
    thresh_idx = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[thresh_idx]
    precision = tps / (thresh_idx + 1)
    recall = tps / tps[-1]
    return np.sum(np.diff(np.r_[0, recall]) * precision)


def log_loss(y_true, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


# ---------- regression ----------

def regression_metrics(y, y_hat):
    err = y - y_hat
    mse = np.mean(err ** 2)
    return {
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": np.mean(np.abs(err)),
        "r2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2),
    }


# ---------- ranking ----------

def precision_at_k(ranked_relevance, k):
    return np.sum(np.asarray(ranked_relevance)[:k] > 0) / k


def recall_at_k(ranked_relevance, k, total_relevant):
    return np.sum(np.asarray(ranked_relevance)[:k] > 0) / total_relevant


def dcg_at_k(relevance, k, gain="exponential"):
    rel = np.asarray(relevance, dtype=float)[:k]
    discounts = np.log2(np.arange(2, len(rel) + 2))  # log2(i + 1) for i = 1..k
    gains = 2 ** rel - 1 if gain == "exponential" else rel  # "linear" matches sklearn.ndcg_score
    return np.sum(gains / discounts)


def ndcg_at_k(ranked_relevance, k, gain="exponential"):
    ideal = dcg_at_k(sorted(ranked_relevance, reverse=True), k, gain)
    return dcg_at_k(ranked_relevance, k, gain) / ideal if ideal > 0 else 0.0


def mean_reciprocal_rank(list_of_ranked_relevance):
    rr = []
    for rel in list_of_ranked_relevance:
        hits = np.flatnonzero(np.asarray(rel) > 0)
        rr.append(1 / (hits[0] + 1) if len(hits) else 0.0)
    return np.mean(rr)


def map_at_k(list_of_ranked_relevance, k):
    aps = []
    for rel in list_of_ranked_relevance:
        total = np.sum(np.asarray(rel) > 0)  # relevant items in the full list
        rel = (np.asarray(rel)[:k] > 0).astype(float)
        if total == 0:
            aps.append(0.0)
            continue
        prec_at_i = np.cumsum(rel) / np.arange(1, len(rel) + 1)
        aps.append(np.sum(prec_at_i * rel) / min(k, total))
    return np.mean(aps)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    scores = np.round(y * 0.6 + rng.normal(0, 0.4, 500), 1)  # rounding creates ties
    y_pred = (scores > 0.3).astype(int)

    print("confusion matrix:\n", confusion_matrix(y, y_pred))
    print("P/R/F1:", np.round(precision_recall_f1(y, y_pred), 4))
    print("AUC trapezoid:", round(roc_auc_trapezoid(y, scores), 4), "| AUC rank:", round(roc_auc_rank(y, scores), 4))
    print("Average precision:", round(average_precision(y, scores), 4))

    yc = rng.integers(0, 3, 200)
    pc = np.where(rng.random(200) < 0.7, yc, rng.integers(0, 3, 200))
    for avg in ("macro", "micro", "weighted"):
        print(f"{avg:8s} P/R/F1:", np.round(precision_recall_f1(yc, pc, average=avg), 4))

    ranked = [3, 2, 0, 1, 0]  # graded relevance of the items we ranked
    print("NDCG@5:", round(ndcg_at_k(ranked, 5), 4), "| P@3:", precision_at_k(ranked, 3))
    print("MRR:", mean_reciprocal_rank([[0, 1, 0], [1, 0, 0], [0, 0, 1]]))
