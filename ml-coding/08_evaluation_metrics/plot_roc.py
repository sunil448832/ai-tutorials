"""Draw the ROC / PR figures used in README.md (needs matplotlib: pip install matplotlib)."""
import matplotlib.pyplot as plt
import numpy as np

from metrics import average_precision, roc_auc_trapezoid, roc_curve

POS, NEG, GREY = "#1f77b4", "#d62728", "#7f7f7f"


def worked_example():
    # the 10 samples from the README table, already sorted by score
    scores = np.array([0.95, 0.85, 0.80, 0.70, 0.60, 0.55, 0.45, 0.40, 0.30, 0.20])
    y = np.array([1, 1, 0, 1, 1, 0, 0, 1, 0, 0])
    fpr, tpr, thr = roc_curve(y, scores)
    auc = roc_auc_trapezoid(y, scores)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.fill_between(fpr, tpr, step=None, color=POS, alpha=0.15, label=f"area = AUC = {auc:.2f}")
    ax.plot(fpr, tpr, "-o", color=POS, lw=2, label="ROC curve")
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="random guess (AUC = 0.5)")
    for f, t, s in zip(fpr[1:], tpr[1:], thr[1:]):
        ax.annotate(f"t={s:.2f}", (f, t), textcoords="offset points", xytext=(6, -12), fontsize=8)
    ax.set(xlabel="FPR = FP / N", ylabel="TPR = TP / P", xlim=(-0.02, 1.02), ylim=(-0.02, 1.05),
           title="Worked example: positive → step up, negative → step right")
    ax.set_xticks(np.linspace(0, 1, 6)); ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(alpha=0.3); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig("roc_worked_example.png", dpi=120, facecolor="white")


def separation():
    rng = np.random.default_rng(0)
    n = 20000
    neg = rng.normal(0, 1, n)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # left: score distributions and one threshold
    pos = rng.normal(1.5, 1, n)
    t = 1.0
    bins = np.linspace(-4, 5.5, 80)
    ax1.hist(neg, bins, color=NEG, alpha=0.45, density=True, label="negatives")
    ax1.hist(pos, bins, color=POS, alpha=0.45, density=True, label="positives")
    ax1.axvline(t, color="black", lw=2)
    ax1.text(t + 0.1, 0.44, f"threshold t = {t}\npredict 1 if score > t", fontsize=9)
    ax1.text(2.6, 0.16, f"TPR = {np.mean(pos > t):.2f}\n(positives right of t)", color=POS, fontsize=9)
    ax1.text(-3.9, 0.22, f"FPR = {np.mean(neg > t):.2f}\n(negatives right of t)", color=NEG, fontsize=9)
    ax1.set(xlabel="model score", ylabel="density", ylim=(0, 0.5), title="One threshold = one (FPR, TPR) point")
    ax1.legend(loc="upper left")

    # right: ROC curves as the two classes separate more
    y = np.r_[np.ones(n), np.zeros(n)]
    for gap, colour in [(0.0, GREY), (0.75, "#ff7f0e"), (1.5, POS), (3.0, "#2ca02c")]:
        s = np.r_[rng.normal(gap, 1, n), neg]
        fpr, tpr, _ = roc_curve(y, s)
        ax2.plot(fpr, tpr, color=colour, lw=2, label=f"gap {gap}: AUC = {roc_auc_trapezoid(y, s):.2f}")
    ax2.plot(np.mean(neg > t), np.mean(pos > t), "ko", ms=8)
    ax2.annotate(f"t = {t} (left plot)", (np.mean(neg > t), np.mean(pos > t)),
                 textcoords="offset points", xytext=(10, -15))
    ax2.plot([0, 0, 1], [0, 1, 1], ":", color="black", label="perfect: AUC = 1")
    ax2.set(xlabel="FPR", ylabel="TPR", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
            title="Sweep t from +∞ to −∞; more separation → bigger area")
    ax2.grid(alpha=0.3); ax2.legend(loc="lower right")
    fig.tight_layout(); fig.savefig("roc_separation.png", dpi=120, facecolor="white")


def pr_curve(y, s):
    order = np.argsort(-s)
    tps = np.cumsum(y[order])
    return tps / tps[-1], tps / np.arange(1, len(y) + 1)    # recall, precision


def imbalance():
    rng = np.random.default_rng(1)
    n_neg = 50000
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for n_pos, colour in [(n_neg, POS), (n_neg // 100, NEG)]:
        y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
        s = np.r_[rng.normal(2, 1, n_pos), rng.normal(0, 1, n_neg)]   # same model quality both times
        rate = n_pos / (n_pos + n_neg)
        fpr, tpr, _ = roc_curve(y, s)
        ax1.plot(fpr, tpr, color=colour, lw=2, label=f"{rate:.0%} positive: AUC = {roc_auc_trapezoid(y, s):.2f}")
        rec, prec = pr_curve(y, s)
        ax2.plot(rec, prec, color=colour, lw=2, label=f"{rate:.0%} positive: AP = {average_precision(y, s):.2f}")
    ax1.set(xlabel="FPR", ylabel="TPR", title="ROC: the two curves lie on top of each other")
    ax2.set(xlabel="Recall", ylabel="Precision", title="PR: rare positives drag precision down")
    for ax in (ax1, ax2):
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02)); ax.grid(alpha=0.3); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig("roc_vs_pr_imbalance.png", dpi=120, facecolor="white")


if __name__ == "__main__":
    worked_example()
    separation()
    imbalance()
