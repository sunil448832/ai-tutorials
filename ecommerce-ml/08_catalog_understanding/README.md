# 08 · Catalog Understanding: categorization, attribute extraction, duplicate detection

Every downstream model reads from the catalog: search ([../01_search_ranking/](../01_search_ranking/)), recommendations ([../03_recommendations/](../03_recommendations/)), ads ([../04_ctr_cvr_prediction/](../04_ctr_cvr_prediction/)) and pricing ([../06_pricing_and_discounts/](../06_pricing_and_discounts/)). If a saree sits under "Kurtis", or one product appears as 40 separate listings, those models get worse and you can't fix it from their side. This tutorial covers the modelling problems in that layer and how they're solved today. The main tools are multimodal (image + text) embeddings, fine-tuned transformer classifiers over a taxonomy, LLM/VLM attribute extraction, and embedding + ANN deduplication with a learned pair verifier. TF-IDF, naive Bayes and MinHash come in only as the baselines to beat.

Files:
- `catalog_understanding.py`: a NumPy-only demo. It trains a CLIP-style two-tower model with InfoNCE, compares zero-shot and linear-probe categorization against TF-IDF baselines, and runs near-duplicate detection with an IVF ANN index plus a pair verifier against a MinHash/LSH baseline.

---

## 1. The business problem

| Where it shows up | What goes wrong without it | Money metric it moves |
|---|---|---|
| Seller onboarding / listing upload (seller app, bulk catalog upload) | The seller picks the wrong leaf, or "Others" | Search conversion and the share of listings that are discoverable |
| Search filters ("Fabric: Cotton", "Sleeve: Half") | Attributes are missing or wrong, so filters return garbage | Filter usage leading to conversion, null-result rate |
| Product page "Similar products" | Duplicates fill the carousel | Click-through on the carousel, catalog diversity |
| Search results page | Ten identical kurtis from ten resellers | Session depth, buyers' sense of choice |
| Price comparison / buy box | You can't tell who sells the *same* item cheaper | GMV share of the buy box, price competitiveness |
| Trust & safety | Banned or counterfeit items hide in the wrong category | Policy violations, legal risk |

Why this is hard in Indian e-commerce in particular:
- **A huge long-tail seller base.** Lakhs of small sellers, many listing from a phone. Titles get keyword-stuffed ("new latest trendy saree kurti combo sale free delivery") to game search.
- **Vernacular and Hinglish spellings.** saree / sari / saadi, kurti / kurthi, dabba for container, khilona for toy, chadar for bedsheet. Spelling also drifts (coton, blutooth).
- **Reseller / social commerce.** The same supplier photo gets re-uploaded by many resellers with small edits: a crop, a watermark, a slightly different title. Some of these are legitimate separate offers of one product. They should be **clustered**, not deleted.
- **Images carry most of the signal** in fashion and home, which are the bulk of low-price-point catalogs. A blurry title with a clear photo of a Banarasi saree is still clearly a saree.
- **Variants vs duplicates.** The same kurti in red and in blue is two SKUs (variants). The same kurti photographed twice is one product. A model that merges variants breaks size and colour selection.

The money metric is rarely "accuracy". It's downstream: search conversion, the share of GMV coming from correctly categorized listings, filter-driven conversions, and the human moderation cost saved per 1,000 listings (auto-accept rate at fixed precision).

For the system-design view (pipelines, feature store, moderation queues), see [../../ai-system-design/08-ml-system-design.md](../../ai-system-design/08-ml-system-design.md). Case Study 4 (NER / information extraction) and Case Study 7 (multimodal content moderation) are the closest relatives. This file stays on the modelling.

---

## 2. Problem formulation

| Sub-problem | ML task | Unit of prediction | Label source | Label traps |
|---|---|---|---|---|
| Categorization | Multi-class over a **hierarchical** taxonomy (L1 → L2 → … → leaf, often 3–6k leaves) | Listing (title + images + description + seller) | Seller-chosen category (noisy), moderator corrections (clean, biased toward hard cases), LLM labels | The seller's own label is the input you're trying to fix. Taxonomy changes over time. Leaves are severely imbalanced. |
| Attribute extraction | Sequence tagging / generation into a schema (fabric, sleeve, pattern, compatible model, capacity) | Listing × attribute | Seller-filled forms (sparse, often wrong), moderator audits, LLM extraction | "Not present" vs "not stated". Values need normalisation (half sleeve = short sleeve). The schema differs per leaf. |
| Duplicate / same-product matching | Pairwise binary classification, then clustering | Pair of listings → cluster id | Moderator pair labels, buy-box merges, weak labels (same image hash) | Pairs are O(N²) and almost all negative. Variants are hard negatives. Transitivity errors chain into giant clusters. |
| Catalog quality score | Regression / ordinal | Listing | Downstream outcomes (CTR, return rate), audit grades | Gets confounded with seller quality and price. |

Units and splits:
- **Split by product (or seller), not by listing.** Duplicates of a test product sitting in train leak the answer. The demo splits by product group.
- **Train on noisy labels, evaluate on clean audited labels.** The demo flips 3% of training labels to simulate sellers choosing the wrong leaf, and scores against the clean ones.
- **Hierarchy consistency.** A leaf prediction implies the whole path. Report accuracy at every level, because a leaf mistake inside the right L1 does much less damage than a cross-L1 one.

---

## 3. Data & features

Tables you would have:

| Table | Key columns |
|---|---|
| `listings` | listing_id, seller_id, title, description, category_id (seller-chosen), price, mrp, created_at |
| `listing_images` | listing_id, image_url, position, perceptual hash, precomputed embedding |
| `seller_attributes` | listing_id, attribute_name, value (seller form) |
| `taxonomy` | node_id, parent_id, name, attribute schema per leaf |
| `moderation_labels` | listing_id, corrected_category, attribute fixes, duplicate_of, moderator_id, ts |
| `engagement` | listing_id, impressions, clicks, orders, returns (+ return reason) |

Feature families:

| Family | Examples | Used by |
|---|---|---|
| Text | Title tokens and subwords, description, seller attribute values, multilingual encoder embedding | All |
| Image | Vision-backbone embedding (CLIP/SigLIP image tower), perceptual hash (pHash/dHash), OCR text on the image | Categorization, dedup |
| Seller | Seller's historical category mix, seller-level error rate, catalog size | Categorization prior, quality |
| Price | log price, price relative to category median | Disambiguation (a ₹199 "silk saree" is rarely silk) |
| Behavioural | Queries that led to clicks on this listing (query→listing graph), co-click neighbours | Categorization, dedup |
| Pair features (dedup) | cos(text emb), cos(image emb), pHash Hamming distance, title shingle Jaccard, attribute agreement (colour, size, model code), price ratio, same seller | Pair verifier |

The behavioural features are surprisingly strong. A listing that keeps getting clicked from "cotton bedsheet double bed" queries is a bedsheet, whatever the seller wrote. They're only available after the listing has traffic, though, so the cold-start path has to rely on content alone.

---

## 4. Models

### 4.1 Baseline (the thing you must beat)

For **categorization**: TF-IDF on word uni+bigrams with multinomial naive Bayes or linear softmax regression. These are strong on clean, keyword-rich titles, train in seconds, and can be explained by looking at the weights (see [../../ml-coding/05_naive_bayes/](../../ml-coding/05_naive_bayes/), [../../ml-coding/09_softmax_regression/](../../ml-coding/09_softmax_regression/)). For **dedup**: MinHash signatures over title shingles with LSH banding. A pair becomes a candidate with probability $1-(1-s^r)^b$ for Jaccard $s$, $b$ bands and $r$ rows. Both baselines see only surface strings. They can't use the image, and they don't know that "dabba" and "container" mean the same thing.

### 4.2 Current industry approach

The pattern that has won since roughly 2021–2023 has four parts:
1. **One multimodal embedding per listing**, from a contrastively pretrained image–text model, adapted to your catalog.
2. **Light task heads** on top of it: a taxonomy classifier, attribute heads, a quality score. Where the accuracy is worth the cost, the text encoder is **fine-tuned end to end**.
3. **LLMs/VLMs for attribute extraction and for labelling**, often distilled into a smaller model for full-catalog throughput.
4. **ANN retrieval over the embeddings to get dedup candidates**, then a **learned pair verifier**, then clustering.

#### (a) Contrastive image–text embeddings (CLIP / SigLIP)

Take two towers: a text encoder $f_\theta$ (a transformer over title + attributes) and an image encoder $g_\phi$ (a ViT or CNN). Each maps into a shared $d$-dimensional unit sphere:
$$t_i = \frac{f_\theta(\text{title}_i)}{\lVert f_\theta(\text{title}_i)\rVert},\qquad v_i = \frac{g_\phi(\text{image}_i)}{\lVert g_\phi(\text{image}_i)\rVert}.$$

For a batch of $B$ aligned (title, image) pairs, let $S_{ij} = t_i^\top v_j / \tau$. **CLIP** (Radford et al. 2021) uses the symmetric InfoNCE loss with in-batch negatives:
$$\mathcal{L}_{\text{CLIP}} = -\frac{1}{2B}\sum_{i=1}^{B}\left[\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}} + \log\frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}\right].$$

Gradient w.r.t. the logits: $\partial\mathcal{L}/\partial S = \tfrac{1}{2B}\big[(\text{softmax}_\text{row}(S) - I) + (\text{softmax}_\text{col}(S) - I)\big]$. To go back through the L2 normalisation $u = a/\lVert a\rVert$, use $\partial \mathcal{L}/\partial a = (g - u\,(u^\top g))/\lVert a\rVert$. Both are implemented exactly that way in `TwoTowerCLIP._loss_grad`.

**SigLIP** (Zhai et al. 2023) replaces the batch softmax with an independent sigmoid per pair:
$$\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B}\sum_{i,j}\log\sigma\big(z_{ij}(t_i^\top v_j/\tau + b)\big),\qquad z_{ij}=\begin{cases}+1 & i=j\\-1 & i\neq j\end{cases}$$
It doesn't need a global normalisation across the batch, so it scales to large batches across devices more cheaply, and it works better at small batch sizes. Many current open product-embedding models start from SigLIP-family checkpoints.

Why it won in catalogs:
- **Unlabeled pairs are free.** Every listing is a (title, image) pair. You pretrain or adapt on tens of millions of them with no moderator labels.
- **Synonyms and transliterations get aligned through the image.** "saree", "sari" and "saadi" titles sit next to similar pictures, so their text embeddings are pulled together. A TF-IDF model has to see each spelling with a label.
- **Zero-shot categories.** Embed a prompt per category ("a photo of a banarasi silk saree") and pick the nearest one for each image embedding. That gives a classifier with no labelled data, which is useful for new taxonomy nodes and as an LLM-free weak labeller.
- **One embedding, many consumers.** The same vector feeds categorization, dedup, "similar products", visual search and the search retrieval tower.

Domain adaptation in practice: start from an open CLIP/SigLIP checkpoint and continue contrastive training on your own catalog pairs. Add **hard negatives** (same-category listings, variants), and use a **multilingual text tower** so Hinglish and Devanagari titles work. Train with a large batch, or a memory queue, because InfoNCE quality depends on how many negatives each step sees.

Cost: an encoder forward pass is $O(L^2 d)$ per title for a transformer with $L$ tokens, and one ViT pass per image. Embeddings are computed once per listing (and recomputed when it's edited) and stored, so this is a batch cost, not a request-time cost.

#### (b) Taxonomy classifier on top

Fused representation $z = [t; v]$, optionally concatenated with seller and price features. Three standard heads:

| Head | Formula | Notes |
|---|---|---|
| Flat leaf softmax | $p(\ell \mid z) = \text{softmax}(W z + b)_\ell$; derive the path from the leaf | The simplest option, and a strong one. Consistent by construction. |
| Multi-level loss | $\mathcal{L} = \sum_{k} \lambda_k\, \text{CE}\big(y^{(k)}, \text{softmax}(W_k z)\big)$ for levels $k = 1..K$ | The coarse levels regularise the rare leaves. Needs a consistency rule at inference. |
| Top-down conditional | $p(\ell) = \prod_{k} p(n_k \mid n_{k-1}, z)$, beam search over the tree | Works with very large taxonomies. Errors propagate down unless you keep a beam. |

Fine-tuning: replace the frozen text tower with a fine-tuned multilingual BERT-family encoder (or the CLIP text tower, unfrozen) trained with the hierarchical loss. Usually this is the biggest single accuracy gain on text-heavy categories like electronics and books. Image-heavy fashion gets most of its gain from the image tower.

**Confidence routing** is part of the model. Auto-accept when $\max_\ell p(\ell\mid z) \ge \theta$, and send everything else to moderators. Pick $\theta$ per L1 so that precision on accepted listings meets a target (for example 98%), and report **coverage** at that precision. This only works if the probabilities are calibrated (temperature scaling on a clean holdout).

#### (c) Attribute extraction: from taggers to LLMs/VLMs

- **Before LLMs:** sequence tagging with BIO labels (BiLSTM-CRF, then BERT-CRF; Amazon's OpenTag, Zheng et al. 2018, is the standard reference). The model tags `[B-FABRIC]` on "cotton". It works well, but every attribute needs labelled spans.
- **Now:** an LLM or VLM reads the title, description and image, and fills a **per-leaf JSON schema** (allowed attributes and allowed values), using constrained/structured decoding so the output always parses:
  ```
  schema(kurti) = {fabric: [cotton, rayon, silk, ...], sleeve: [full, half, 3/4, sleeveless],
                   pattern: [printed, solid, embroidered, ...], occasion: [...]}
  prompt  = system instructions + schema + few-shot examples + listing text (+ image)
  output  = {"fabric": "rayon", "sleeve": "3/4", "pattern": "printed", "occasion": null}
  ```
  A VLM can read the image for colour, pattern and neckline, where titles are often silent or wrong.
- **Production pattern (teacher → student):** run the big LLM/VLM on a sample, or on the uncertain tail, and have moderators audit a slice. Then **distill** into a small model (a fine-tuned encoder with attribute heads, or a small seq2seq) that can process every listing cheaply, and keep the LLM for low-confidence cases and new leaves.
- **Normalise to a controlled vocabulary:** map "short sleeve", "half sleeves" and "half-sleeve" to the one canonical value. Use embedding nearest-neighbour onto the allowed values, then human review of new values.

#### (d) Dedup: embedding + ANN candidates, learned verifier, clustering

Comparing all pairs is impossible ($N = 10^8$ gives $5\times 10^{15}$ pairs). The pipeline is:

```
for each listing i (batch, or on upload):
    e_i = normalise([text_emb_i ; image_emb_i])            # fused embedding
    C_i = ANN.search(e_i, k=50)                            # candidate generation (recall stage)
    for j in C_i:
        x_ij = pair_features(i, j)                         # cosines, pHash distance, attribute agreement,
                                                           # model-code overlap, colour match, price ratio
        p_ij = verifier(x_ij)                              # GBDT / LR / cross-encoder (precision stage)
    edges = {(i, j) : p_ij >= theta}
clusters = connected_components(edges)  or  correlation clustering / cluster-size caps
```

**ANN indexes** (see Johnson et al. 2019 for FAISS):

| Index | Idea | Query cost | Notes |
|---|---|---|---|
| Exact (flat) | Score every vector | $O(Nd)$ | The reference you compute recall@k against |
| IVF | k-means coarse quantizer with $n_\text{list}$ centroids; scan the `nprobe` nearest lists | $\approx O(n_\text{list} d + \frac{\text{nprobe}}{n_\text{list}} N d)$ | Recall rises with nprobe. The demo implements this. |
| IVF-PQ | IVF plus product quantization of the residuals into $m$ sub-codes | Same lists, with vectors compressed to $m$ bytes | Billion-scale vectors in memory (Jégou et al. 2011) |
| HNSW | Navigable small-world graph with hierarchical layers | $\approx O(\log N)$ hops | Best recall/latency in RAM, but costly to build and to delete from (Malkov & Yashunin 2018) |

**Why a learned verifier and not a cosine threshold?** One cosine threshold can't tell a re-shot photo of the same kurti (moderate image cosine, same model code) from a different-colour **variant** (very high image cosine, different colour and code). A small model over pair features learns that "same image *and* different colour" means variant. The verifier is trained on moderator-labelled candidate pairs, which are naturally hard negatives because they came out of the ANN stage.

**Image-only shortcut:** a perceptual hash (pHash/dHash: downscale, DCT or gradient, threshold to 64 bits, compare by Hamming distance) catches exact re-uploads and light crops very cheaply. It's a feature and a pre-filter. It isn't the whole solution, because re-shot photos and watermark-heavy edits break it.

**Clustering:** connected components are transitive. One bad edge merges two large clusters, and a "giant component" builds up around generic images such as white-background T-shirts. Cap the cluster size, require each new member to match several existing members, or use correlation clustering.

### 4.3 Where it's heading (2025–2026)

- **Generative categorization:** a VLM or LLM generates the taxonomy path as text ("Women > Ethnic > Sarees > Banarasi"), constrained to valid paths by a trie over the taxonomy. New leaves need only a prompt and a few examples.
- **LLM-as-labeller everywhere:** LLMs produce training labels for categorization, attributes and duplicate pairs, with human audits on a slice. The bottleneck moves from labelling to auditing the labeller (agreement rate, bias toward head categories).
- **Unified product foundation embeddings** trained with several objectives at once (image–text contrastive, query–product contrastive from search logs, co-purchase), shared across search, recs and catalog.
- **VLM-based catalog quality:** score image quality, title–image consistency and policy violations in one pass, and generate improved titles and attribute fills for sellers (with seller approval).

---

## 5. Worked example (`catalog_understanding.py`)

Synthetic world: 3,200 products in 8 leaves under 4 L1 nodes (fashion, electronics, home, kids). Each product has a latent vector; its "image" is a fixed random projection of that vector plus noise. The noise is tiny for a re-uploaded photo and larger for a re-shoot. Titles are sampled from concept lists with several surface forms each (saree / sari / saadi, container / dabba / jar, toy / khilona), plus noise words, colour, model/size codes and a brand. 30% of products have **generic, keyword-stuffed titles** with zero or one category word. 15% of products are **colour/size variants** of another product: nearly the same image, but a different SKU. Each product gets 1–4 listings. 3% of training labels are flipped.

Run it:
```bash
cd ecommerce-ml/08_catalog_understanding && python3 catalog_understanding.py
```

Actual output (about 36 s on a shared laptop CPU):
```
listings=5545  products=3200  train listings=4162  test=1383
  [earphones] 350gm bluetooth stylish 600gm wireless yellow pack of 2
  [earphones] wireless 600gm yellow gift cod big size bluetooth 350gm
  [earphones] bluetooth 350gm combo yellow trendz wireless 600gm best

==============================================================================
PART A  CLIP-style contrastive pretraining on (title, image) pairs
==============================================================================
text vocab=995  image dim=48  emb dim=32  InfoNCE loss 5.59 -> 1.95  (4.9s)
held-out text->image retrieval recall@1 among 500 = 0.010 (chance 0.002)
  nearest words to 'saree': a72, d43, zari
  nearest words to 'dabba': jar, d54, organiser
  nearest words to 'khilona': x49, toy, u19

==============================================================================
PART B  categorization (8 leaves under 4 L1 nodes)
==============================================================================
model                        labels  leaf acc  leaf macro-F1  L1 acc
majority class                    -     0.232          0.047   0.577
zero-shot image vs prompt         0     0.791          0.770   0.855
TF-IDF + naive Bayes            300     0.782          0.760   0.845
TF-IDF + softmax LR             300     0.824          0.821   0.888
CLIP text emb + linear          300     0.811          0.804   0.876
CLIP image emb + linear         300     0.848          0.827   0.899
CLIP fused emb + linear         300     0.884          0.868   0.918
TF-IDF + naive Bayes            all     0.879          0.884   0.926
TF-IDF + softmax LR             all     0.887          0.900   0.939
CLIP text emb + linear          all     0.825          0.825   0.886
CLIP image emb + linear         all     0.891          0.872   0.934
CLIP fused emb + linear         all     0.938          0.932   0.962

==============================================================================
PART C  near-duplicate listings (same product, different listing)
==============================================================================
evaluated on test products: listings=1383  pairs=955,653  true duplicate pairs=888
IVF candidates (fused emb, top-10, nprobe=4): 10,495 pairs, candidate recall=0.980, colour/size-variant pairs among them=68

method (threshold tuned on train)              thr precision  recall     F1
MinHash+LSH 32x4 on title shingles            0.54     0.689   0.300  0.418
IVF ANN + text emb cosine                     0.86     0.521   0.508  0.515
IVF ANN + image emb cosine                    0.80     0.836   0.731  0.780
IVF ANN + fused emb cosine                    0.78     0.898   0.755  0.820
IVF ANN + learned pair verifier (LR)          0.50     0.985   0.945  0.964
verifier weights (standardised): cos_text=+0.43, cos_img=+1.39, minhash_J=+0.51, code_overlap=+1.25, same_colour=+1.03

IVF recall@10 vs exact kNN (fused, nlist=48):
  nprobe=1   recall@10=0.597  vectors scanned per query=3.2%
  nprobe=4   recall@10=0.897  vectors scanned per query=10.2%
  nprobe=16  recall@10=0.988  vectors scanned per query=33.2%

total runtime 35.9s
```

How to read it:

**Part A: pretraining.** The InfoNCE loss falls from 5.59 (close to $\ln 256 = 5.55$, i.e. chance within a 256 batch) to 1.95. Instance-level text→image retrieval is weak (recall@1 = 0.010 among 500, five times chance) because many listings share almost the same words. The useful structure is category-level, and Part B uses that. The word neighbourhoods show both the promise and a trap:
- "dabba" → "jar", "organiser" and "khilona" → "toy": the model learned Hinglish synonyms **from images alone**. No labels mention them.
- "saree" → "a72", "d43": **instance-identifying tokens** (model codes) also get pulled close. In-batch negatives are mostly *other products*, so InfoNCE rewards any token that pins down the exact instance. Real systems see the same effect with SKU codes, seller watermarks and phone numbers in images. The fix is hard negatives from the same category, plus masking or normalising codes in the text the model is trained on.

**Part B: categorization.**
- *Zero-shot* (no labels, just image embedding vs category-prompt embedding) gets 0.791 leaf accuracy. That's level with TF-IDF + NB trained on 300 labels (0.782). This is why CLIP-style zero-shot is used for new categories and as a weak labeller.
- With **300 labels**, the fused embedding plus a linear head (0.884 acc / 0.868 macro-F1) beats the best TF-IDF model (0.824 / 0.821). Pretraining on unlabeled pairs does the heavy lifting, which is the label-efficiency argument for foundation embeddings.
- With **all labels**, TF-IDF + LR catches up on text (0.887), but the fused embedding still wins (0.938 / 0.932) because 30% of titles are generic and only the image identifies them. The *text-only* CLIP probe (0.825) is **below** TF-IDF here: a frozen 32-d text embedding throws away lexical detail that a supervised sparse model keeps. That's the reason production systems **fine-tune** the text encoder for classification instead of only training a linear probe on it.
- L1 accuracy is always higher than leaf accuracy. Most errors stay inside the right L1 (kurti vs saree), and those cost less than cross-L1 errors.

**Part C: dedup.** Thresholds for every unsupervised score are tuned on the *train* products and then frozen.
- MinHash on titles (F1 0.418) fails because resellers rewrite titles (sari vs saree, dropped codes, reordering, new noise words), so text Jaccard isn't a good proxy for "same product".
- Image cosine alone does much better (0.780). Adding text (fused, 0.820) helps a little.
- The **learned verifier** over pair features reaches **P = 0.985, R = 0.945, F1 = 0.964**. Its weights show why: image cosine counts the most (+1.39), but model-code overlap (+1.25) and colour agreement (+1.03) are what separate the 68 variant pairs among the candidates from true duplicates. A cosine threshold can't express that.
- The IVF stage scores only 10.2% of vectors per query (nprobe = 4) and keeps 98% of true duplicate pairs in its top-10 candidates. Against exact kNN, recall@10 rises from 0.597 to 0.988 as nprobe goes from 1 to 16. At real scale ($N = 10^8$), you tune `nlist`/`nprobe` (or HNSW `efSearch`) on exactly this curve.

What the demo leaves out, on purpose: a real ViT/transformer (here both towers are linear maps), the LLM attribute extraction step (it can't be reproduced in NumPy; see §4.2c), clustering of the verified pairs, and hierarchical losses (it uses a flat leaf softmax with a derived L1).

---

## 6. Evaluation

### Offline metrics

| Task | Metric | Formula / definition | Why this one |
|---|---|---|---|
| Categorization | Macro-F1 over leaves | $\frac{1}{C}\sum_c \frac{2P_cR_c}{P_c+R_c}$ | Leaves are imbalanced, and accuracy hides failure on rare leaves ([../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/)) |
| | Micro-F1 / accuracy | $\frac{\sum_c TP_c}{N}$ | Weighted by traffic, so closer to user impact |
| | Per-level accuracy | Accuracy of the predicted L1, L2, … node | A cross-L1 error is far worse |
| | Hierarchical F1 | Precision/recall on the *set of ancestors* of the predicted vs true leaf | Gives partial credit for near-misses |
| | Coverage @ precision | Share of listings auto-accepted when accepted-precision ≥ target | The metric moderation teams actually staff against |
| | ECE (calibration) | $\sum_b \frac{n_b}{N}\lvert \text{acc}_b - \text{conf}_b\rvert$ | Confidence routing needs calibrated probabilities |
| Attribute extraction | Per-attribute P/R/F1, with "null" as a class | An exact match after normalisation counts as TP | A model that always outputs a value inflates recall |
| Dedup (pairs) | Pair precision / recall / F1 | Over labelled pairs, or over all pairs on a synthetic or audited set | — |
| Dedup (clusters) | B-cubed P/R, adjusted Rand index | B-cubed: per-item precision of its cluster | Pair metrics over-weight large clusters |
| ANN | Recall@k vs exact kNN, QPS, memory | $\frac{\lvert \text{ANN}_k \cap \text{exact}_k\rvert}{k}$ | Separates index loss from embedding quality |
| Embeddings | Zero-shot accuracy, retrieval recall@k | — | Cheap health checks for every new checkpoint |

### Online metrics and guardrails
- **Primary:** search conversion and null/low-result rate for affected categories, filter-click → order rate, the share of the catalog categorized with confidence, and moderation hours per 1,000 new listings.
- **Dedup online:** diversity of results (distinct clusters in the top 20), clicks on "other sellers" for the buy box, and seller complaints about wrong merges.
- **Guardrails:** seller listing-rejection rate and appeals (wrong recategorization hurts sellers), GMV in the affected categories, latency of the upload flow.
- Measure through an A/B test on traffic, or for catalog changes, by holding out a random slice of listings from the new model ([../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/)).

### Why offline and online disagree
- Offline labels come from moderators, who saw *the hard cases*. Online traffic is dominated by head categories where every model is fine.
- A recategorization can be correct but still **lose** traffic. The listing moves from a crowded wrong leaf where it ranked well into a correct leaf where it ranks lower. Search ranking features keyed on the old category lag behind.
- Dedup that is "correct" offline can reduce clicks if users liked browsing the cheapest copies of one item. Cluster at the backend, then decide in the UI whether to collapse.
- Taxonomy drift: new leaves (festive collections, new phone models) are missing from the offline test set.

---

## 7. Serving & production notes

- **Categorization at upload:** embeddings are computed asynchronously (GPU batch) within seconds of upload. The classifier head is a cheap CPU call. The result is shown to the seller as a suggestion, or auto-applied above the confidence threshold. Re-scoring the whole catalog is a nightly or weekly batch job.
- **LLM extraction:** run it offline in batches, behind a cache keyed by a hash of the listing content. Use the distilled student for the full catalog and the LLM for low-confidence cases and new leaves. Budget by tokens: a 1,000-token prompt across $10^8$ listings is $10^{11}$ tokens, so you don't do it naively.
- **Dedup:** run an incremental ANN query for each new listing against the index (online), plus a periodic full re-cluster offline. HNSW handles deletes badly, so rebuild periodically or use IVF variants that support deletes.
- **Embedding versioning:** a new encoder checkpoint invalidates every stored vector and every downstream head. Re-embed the full catalog and the ANN index in one atomic cutover, and keep the old index until the switch is verified.
- **Cold start:** a new leaf gets zero-shot prompts plus LLM labels. A new seller has no history, so lean on content and add the seller prior later.
- **Monitoring:** watch the distribution of predicted leaves per day (a sudden jump in "Others" or one leaf means a broken input), the confidence histogram, the auto-accept rate, moderator override rate per leaf, and cluster-size distribution (to catch giant components).

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Random split by listing | Duplicates of the same product in train and test inflate accuracy | Split by product/cluster or by seller |
| Training on seller-chosen labels and evaluating on them too | You measure agreement with the noise you're trying to fix | Evaluate on moderator-audited clean labels; use noise-robust losses or relabelling |
| Accuracy on an imbalanced taxonomy | Head leaves dominate, and rare leaves silently fail | Macro-F1, per-leaf dashboards, class-balanced sampling or loss |
| One global confidence threshold | Precision varies a lot per L1 | Per-L1 thresholds on calibrated probabilities |
| Treating variants as duplicates | Size/colour selection breaks and stock gets merged wrongly | Variant-aware verifier features (colour, size, model code), hard-negative training |
| Connected components on noisy edges | One false edge merges large clusters, giving giant components | Cluster-size caps, multi-member agreement, correlation clustering |
| Contrastive model latching onto IDs/watermarks | The embedding encodes the seller or the SKU, not the product type | Same-category hard negatives, mask codes and phone numbers, image augmentations |
| ANN recall not measured | Missed duplicates get blamed on the verifier | Always report recall@k vs exact kNN on a sample |
| Re-embedding only part of the catalog | Old and new vectors aren't comparable, so similarity is garbage | Versioned indexes, full re-embed, atomic switch |
| LLM output not normalised or validated | 50 spellings of "half sleeve", hallucinated values | Schema-constrained decoding, controlled vocabulary, null option, audit sample |
| Keyword-stuffed titles fool text models | "saree kurti tshirt combo" gets confidently mislabelled | Image tower, seller prior, query-click features, penalties for stuffing |

---

## 9. Interview questions

**Q1. You have 5,000 leaf categories, noisy seller labels and only 20k moderator-verified labels. How do you build the classifier?**
Pretrain or adapt a multimodal embedding on millions of unlabeled (title, image) pairs with a contrastive loss. Train a hierarchical head on the 20k clean labels plus the noisy seller labels, either down-weighted or cleaned with confident learning (drop training points where the model's confident prediction disagrees). Use LLM labels for the rare leaves. Evaluate per level and with macro-F1 on a clean holdout split by product. Route low-confidence predictions to moderators.

**Q2. Flat softmax over leaves vs hierarchical top-down: which do you choose?**
Flat is simpler, consistent by construction, and usually as accurate when you have enough data per leaf. Top-down lets you use different features per branch and scales to huge taxonomies, but errors propagate. A middle path is a flat head trained with an extra loss at each coarse level, using the coarse heads for backoff when the leaf confidence is low.

**Q3. Write the CLIP loss. Why do in-batch negatives work, and what's their weakness?**
$\mathcal{L} = -\frac{1}{2B}\sum_i [\log \text{softmax}_\text{row}(S)_{ii} + \log\text{softmax}_\text{col}(S)_{ii}]$ with $S = TV^\top/\tau$. In-batch negatives are free, since the other items' embeddings are already computed, and a larger $B$ gives a tighter bound on mutual information. The weakness is that random negatives are easy (a saree vs a phone cover), so the model never learns fine distinctions such as variants. Add mined hard negatives. In-batch negatives are also popularity-biased (a logQ correction, as in two-tower retrieval; see [../03_recommendations/](../03_recommendations/)).

**Q4. CLIP vs SigLIP?**
CLIP normalises over the batch with a softmax in each direction, so every device needs all the embeddings (all-gather) and the result depends on batch size. SigLIP scores every pair with an independent sigmoid and a learnable bias, which removes the global normalisation. It's cheaper at scale and works better at small batches.

**Q5. How would you extract "fabric", "sleeve length" and "pattern" for 100M listings?**
Use a per-leaf schema with allowed values, and prompt an LLM/VLM with constrained JSON decoding on a stratified sample. Have moderators audit it to get precision and recall per attribute. Distill into a small encoder with one classification head per attribute, or a span tagger, and run that on everything. Send low-confidence cases back to the LLM. Normalise values to the controlled vocabulary, and treat "not stated" as an explicit class.

**Q6. Design near-duplicate detection. Why not just threshold cosine similarity?**
Use ANN top-k over fused embeddings for recall, then a learned verifier over pair features (cosines, pHash distance, attribute and model-code agreement, price ratio) for precision, then capped clustering. A single cosine threshold confuses variants (very similar image, different SKU) with duplicates. In the demo, the cosine threshold got F1 0.82 and the verifier got 0.96.

**Q7. Explain MinHash + LSH. When is it still the right tool?**
$P[\min h(A) = \min h(B)] = J(A, B)$, so a $k$-hash signature estimates Jaccard with standard error about $\sqrt{J(1-J)/k}$. Banding with $b$ bands of $r$ rows makes a pair a candidate with probability $1-(1-s^r)^b$, an S-curve with threshold near $(1/b)^{1/r}$. It's still right for exact or near-exact text copies at huge scale with no GPU: description plagiarism, review spam, web-scale text dedup for LLM pretraining data.

**Q8. How do you choose between IVF, IVF-PQ and HNSW?**
HNSW gives the best recall/latency when everything fits in RAM and updates are rare. IVF-PQ suits billions of vectors under a memory budget (compressed codes, with a re-rank on full vectors). Plain IVF is simple, easy to shard and handles deletes well. Always tune on recall@k vs exact kNN at your latency SLO.

**Q9. Your category model's offline macro-F1 went up 3 points, but search conversion in fashion fell. Why?**
Possible reasons: listings moved into correct leaves where search ranking features (category CTR priors) are cold; the gains are on rare leaves while the head got slightly worse; seller behaviour changed (more rejections); or a taxonomy-dependent filter UI broke. Check per-leaf traffic-weighted accuracy, the volume of recategorized listings, and the ranking features keyed on category.

**Q10. How do you handle Hinglish and transliterated titles?**
Use a multilingual or Indic-pretrained text encoder with subword tokenization, which handles misspellings gracefully. Contrastive alignment with images maps "dabba" near "container" with no labels (the demo shows this). Optionally normalise the script (Devanagari → Latin) before encoding, and add character n-gram features to the baseline.

**Q11. How would you build a catalog quality score?**
Define quality by downstream outcomes: CTR conditional on position, conversion, return rate for "not as described", and moderator grades. Model it from content features: image quality and count, title–image consistency (CLIP cosine between the listing's own title and its image), attribute completeness, keyword-stuffing score, and the seller's history. Watch for confounding with price and seller size, and use it for ranking boosts and seller nudges, not as hard filters.

**Q12. Why split by product for evaluation?**
Duplicate and near-duplicate listings of one product share almost the same features. If one copy is in train and another in test, the model scores on memorised items and the reported accuracy is inflated. The same applies to sellers who list many near-identical items.

---

## 10. References

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021. arXiv:2103.00020
- Zhai, Mustafa, Kolesnikov, Beyer, *Sigmoid Loss for Language Image Pre-Training* (SigLIP), ICCV 2023. arXiv:2303.15343
- van den Oord, Li, Vinyals, *Representation Learning with Contrastive Predictive Coding* (InfoNCE), 2018. arXiv:1807.03748
- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
- Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, EMNLP 2019.
- Li et al., *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*, ICML 2023. arXiv:2301.12597
- Zheng, Mukherjee, Dong, Li, *OpenTag: Open Attribute Value Extraction from Product Profiles*, KDD 2018.
- Brinkmann, Shraga, Bizer, *Product Attribute Value Extraction using Large Language Models*, 2023. arXiv:2310.12537
- Broder, *On the Resemblance and Containment of Documents*, 1997 (MinHash).
- Leskovec, Rajaraman, Ullman, *Mining of Massive Datasets*, ch. 3 (MinHash, LSH banding). http://www.mmds.org/
- Jégou, Douze, Schmid, *Product Quantization for Nearest Neighbor Search*, IEEE TPAMI 2011.
- Malkov & Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*, IEEE TPAMI 2018.
- Johnson, Douze, Jégou, *Billion-scale Similarity Search with GPUs* (FAISS), IEEE Trans. Big Data 2019. arXiv:1702.08734
- Deng et al., *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019 (the metric-learning loss widely used for product matching).
- Wang & Manning, *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification*, ACL 2012 (why NB/linear text baselines are strong).
- Northcutt, Jiang, Chuang, *Confident Learning: Estimating Uncertainty in Dataset Labels*, JAIR 2021.
- Kaggle, *Shopee – Price Match Guarantee* competition (2021): a public product-matching benchmark where image+text embeddings, ANN and thresholding/verification were the winning pattern.

Related notes: [../02_query_understanding/](../02_query_understanding/) (the query-side counterpart of categorization), [../07_fraud_and_rto/](../07_fraud_and_rto/) (seller fraud and counterfeit listings), [../../ml-coding/04_kmeans/](../../ml-coding/04_kmeans/) (the k-means behind IVF).
