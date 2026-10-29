# 08 · Evaluation Metrics (Classification, Regression, Ranking)

"Implement ROC-AUC / F1 / NDCG from scratch" is one of the **most common** DS coding asks.

## 1. Confusion matrix (binary)

|  | Predicted 1 | Predicted 0 |
|---|---|---|
| **Actual 1** | TP | FN |
| **Actual 0** | FP | TN |

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ | misleading when classes are imbalanced |
| Precision | $\frac{TP}{TP+FP}$ | of the predicted positives, how many are right |
| Recall (TPR, Sensitivity) | $\frac{TP}{TP+FN}$ | of the actual positives, how many we caught |
| Specificity (TNR) | $\frac{TN}{TN+FP}$ | |
| FPR | $\frac{FP}{FP+TN} = 1 - \text{Specificity}$ | |
| F1 | $\frac{2PR}{P+R}$ | harmonic mean of precision and recall |
| F-beta | $(1+\beta^2)\frac{PR}{\beta^2 P + R}$ | β > 1 weights recall more |

**Multiclass averaging:**
- **Macro:** compute the metric per class, then take a simple mean, so every class counts equally.
- **Micro:** pool TP, FP and FN across classes first. Micro-F1 equals accuracy for single-label problems.
- **Weighted:** macro, but each class is weighted by its support (number of true samples).

## 2. ROC-AUC
- **ROC curve:** TPR (y-axis) against FPR (x-axis) as the threshold sweeps from +∞ down to −∞.
- **AUC:** the area under that curve.
- **Probabilistic meaning (key insight):**

$$AUC = P(\text{score}(x^+) > \text{score}(x^-))$$

  That is, the probability that a random positive is ranked above a random negative.
- **Rank formula (Mann–Whitney U), $O(n \log n)$:**

$$AUC = \frac{\sum_{i \in pos} \text{rank}_i - \frac{n_+(n_+ + 1)}{2}}{n_+ \cdot n_-}$$

  Ranks are 1-based in ascending order of score, and ties get their average rank.

### Pseudo-algorithm (curve + trapezoid)
```
sort samples by score descending
walk through the distinct thresholds:
    TPR = cumulative TP / P,  FPR = cumulative FP / N
prepend (0, 0)
AUC = sum over i of (FPR[i] - FPR[i-1]) * (TPR[i] + TPR[i-1]) / 2
```

**PR-AUC / Average Precision:** $AP = \sum_k (R_k - R_{k-1}) P_k$, summed over distinct score thresholds. Prefer it over ROC-AUC for **heavily imbalanced** data such as fraud or CTR, where ROC-AUC looks overly optimistic.

## 3. Probabilistic loss
| Metric | Formula |
|---|---|
| Log loss (BCE) | $-\frac{1}{n}\sum [y\log p + (1-y)\log(1-p)]$ |
| Multiclass cross-entropy | $-\frac{1}{n}\sum_i \log p_{i, y_i}$ |

## 4. Regression
| Metric | Formula | Note |
|---|---|---|
| MSE | $\frac{1}{n}\sum (y-\hat{y})^2$ | penalises large errors heavily |
| RMSE | $\sqrt{MSE}$ | in the same units as y |
| MAE | $\frac{1}{n}\sum \lvert y-\hat{y}\rvert$ | robust to outliers |
| MAPE | $\frac{100}{n}\sum \left\lvert\frac{y-\hat{y}}{y}\right\rvert$ | breaks when y ≈ 0 |
| R² | $1 - \frac{SS_{res}}{SS_{tot}}$ | fraction of variance explained |

## 5. Ranking / recommendation (very relevant to e-commerce)
| Metric | Formula |
|---|---|
| Precision@k | $\frac{\#\text{relevant in top-}k}{k}$ |
| Recall@k | $\frac{\#\text{relevant in top-}k}{\#\text{relevant total}}$ |
| DCG@k | $\sum_{i=1}^{k} \frac{2^{rel_i} - 1}{\log_2(i+1)}$ |
| DCG@k (linear gain, used by sklearn) | $\sum_{i=1}^{k} \frac{rel_i}{\log_2(i+1)}$; the same as above when relevance is binary |
| NDCG@k | $\frac{DCG@k}{IDCG@k}$, where IDCG is the DCG of the ideal (sorted) ranking |
| MRR | $\frac{1}{\lvert Q\rvert}\sum_q \frac{1}{\text{rank of first relevant}_q}$ |
| AP@k (per query) | $\frac{1}{\min(k, \#rel)}\sum_{i=1}^{k} P@i \cdot \mathbb{1}[\text{item } i \text{ relevant}]$; MAP = mean over queries |

## Interview follow-ups
- **Which metric for imbalanced data?** PR-AUC, F1, or recall at a fixed precision. Not accuracy.
- **Is ROC-AUC threshold-independent and scale-invariant?** Yes. It depends only on the **ranking** of scores, not on calibration.
- **Precision vs recall trade-off:** for fraud or disease detection, favour recall. For spam filtering or recommendations shown to users, favour precision.
- **Calibration:** log loss and Brier score measure probability quality. AUC does not.
