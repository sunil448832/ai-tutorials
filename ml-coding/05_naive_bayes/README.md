# 05 · Naive Bayes

## Definition
Naive Bayes is a **generative probabilistic classifier** based on **Bayes' theorem**. It makes the "naive" assumption that **features are conditionally independent given the class**. It picks the class with the highest posterior probability.

Variants differ in how they model $P(x_j \mid y)$:
- **Gaussian NB:** continuous features, each treated as normal within a class.
- **Multinomial NB:** counts, such as word counts in text.
- **Bernoulli NB:** binary features.

## Formulas

| Item | Formula |
|---|---|
| Bayes' theorem | $P(y \mid x) = \frac{P(x \mid y)\,P(y)}{P(x)}$ |
| Naive assumption | $P(x \mid y) = \prod_{j=1}^{d} P(x_j \mid y)$ |
| Decision rule | $\hat{y} = \arg\max_c \Big[\log P(c) + \sum_j \log P(x_j \mid c)\Big]$ |
| Prior | $P(c) = \frac{n_c}{n}$ |
| Gaussian likelihood | $P(x_j \mid c) = \frac{1}{\sqrt{2\pi\sigma_{cj}^2}} \exp\!\Big(-\frac{(x_j - \mu_{cj})^2}{2\sigma_{cj}^2}\Big)$ |
| Gaussian log-likelihood | $-\frac{1}{2}\log(2\pi\sigma_{cj}^2) - \frac{(x_j-\mu_{cj})^2}{2\sigma_{cj}^2}$ |
| Multinomial likelihood (Laplace smoothing) | $P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\sum_{w'} \text{count}(w', c) + \alpha V}$ |

**Why logs?** Multiplying many probabilities smaller than 1 **underflows** to 0. Summing logs is stable. $P(x)$ is the same for every class, so you can drop it from the argmax.

## Pseudo-algorithm (Gaussian NB)
```
fit(X, y):
    for each class c:
        Xc = X[y == c]
        prior[c] = len(Xc) / n
        mean[c]  = mean of Xc per feature
        var[c]   = variance of Xc per feature + epsilon   # avoid divide by 0

predict(x):
    for each class c:
        score[c] = log(prior[c])
                 + sum_j [ -0.5*log(2*pi*var[c,j]) - (x_j - mean[c,j])^2 / (2*var[c,j]) ]
    return argmax_c score[c]
```

## Pseudo-algorithm (Multinomial NB for text)
```
fit(X_counts, y):
    for each class c:
        prior[c] = n_c / n
        word_counts = sum of X_counts rows in class c          # length V
        log_lik[c] = log((word_counts + alpha) / (sum(word_counts) + alpha*V))
predict(x_counts):
    return argmax_c [ log(prior[c]) + x_counts @ log_lik[c] ]
```

## Complexity
Training is $O(n d)$ (a single pass). Prediction is $O(C \cdot d)$ per sample. Very fast.

## Interview follow-ups
- **Why does it work even though independence is false?** Classification only needs the **argmax** to be right, not well-calibrated probabilities.
- **Laplace smoothing ($\alpha$):** without it, one unseen word gives a probability of 0, which wipes out the whole product.
- **Generative vs discriminative:** NB models $P(x, y)$, while logistic regression models $P(y \mid x)$ directly. NB does well with little data. LR usually wins with a lot of data.
- **Use cases:** spam filtering, text classification, quick baselines.
