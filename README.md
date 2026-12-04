# AI Tutorials

A personal collection of study notes, code and reading material on machine learning and AI systems. Everything here is for **study purposes only**.

## Contents

| Folder | What's inside |
|---|---|
| [ai-system-design/](ai-system-design/) | The LLM stack end to end: transformer internals, modern architectures, training data and methods, inference and serving, agent architecture, agentic and ML system design, reinforcement learning (with code in `code/`) |
| [data-structure/](data-structure/) | Algorithm patterns grouped by idea: hashing, prefix sums, two pointers, sliding window, stacks, binary search, trees, heaps, graphs, union-find, shortest paths, backtracking, DP, linked lists, intervals and bits |
| [ecommerce-ml/](ecommerce-ml/) | Classical ML problems as solved at e-commerce companies (Meesho, Flipkart and similar), each with a tutorial and a runnable NumPy demo: search ranking, query understanding, recommendations, CTR/CVR and ads, demand forecasting, pricing, fraud and RTO, catalog understanding, delivery ETA, customer analytics |
| [fmcg-ml/](fmcg-ml/) | Analytics and ML for FMCG / consumer goods companies (Hindustan Unilever, P&G, Nestlé and similar), each with a tutorial and a runnable demo: sales data analysis and KPIs, demand forecasting and S&OP, price elasticity and price-pack architecture, trade promotions, marketing mix modelling, route-to-market and assortment, supply chain and inventory, experiments and decision-making |
| [ml-coding/](ml-coding/) | Classic ML algorithms implemented from scratch in NumPy, each with notes and a runnable demo: regression, KNN, k-means, naive Bayes, decision trees, PCA, metrics, neural nets and backprop, optimizers, self-attention, gradient boosting, matrix factorization, A/B testing |
| [ml-doc/](ml-doc/) | Chapter-wise notes on ML fundamentals (following Bishop, *Pattern Recognition and Machine Learning*): probability, regression, classification, neural networks, clustering and EM, PCA, kernels and SVMs, Gaussian processes, ensembles, plus a cheatsheet |
| [ml-slide/](ml-slide/) | Lecture slides (PDF) that the `ml-doc` notes are based on |
| [papers/](papers/) | Research papers on LLMs, evaluation, serving, agents and hallucination mitigation |

Each folder has its own `README.md` with a detailed index.

## Running the code

The `ml-coding` examples need only Python and NumPy:

```bash
pip install -r ml-coding/requirements.txt
python ml-coding/01_linear_regression/linear_regression.py
```

## Further reading

- *Pattern Recognition and Machine Learning*, Christopher Bishop
- *Designing Machine Learning Systems*, Chip Huyen
- [System Design Primer](https://github.com/donnemartin/system-design-primer)
- [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course)
