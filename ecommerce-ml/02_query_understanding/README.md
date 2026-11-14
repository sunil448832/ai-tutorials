# 02 · Query Understanding & Autocomplete

> Demo: [`query_understanding.py`](query_understanding.py). It has three parts: (1) Hinglish spell and transliteration correction, comparing a noisy-channel baseline with a contrastive char-n-gram bi-encoder plus a learned candidate ranker; (2) query → category classification, comparing naive Bayes with a fastText-style subword classifier; (3) autocomplete, comparing an MPC trie with fuzzy trie candidates plus a learned re-ranker. NumPy only, about 25 s.

Query understanding (QU) is everything that happens between the keystroke and the retrieval call in [../01_search_ranking/](../01_search_ranking/). Its outputs (corrected query, category, attributes, rewrites) become retrieval filters and ranking features there. Related: catalog-side taxonomy and attribute extraction in [../08_catalog_understanding/](../08_catalog_understanding/). Naive Bayes from scratch is in [../../ml-coding/05_naive_bayes/](../../ml-coding/05_naive_bayes/), and metrics are in [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/).

---

## 1. The business problem

Every search starts here. A wrong correction, a missed category or a poor suggestion costs the whole session.

| Where it shows up | What goes wrong without QU |
|---|---|
| **Search bar autocomplete** (suggestions after every keystroke) | Users on small phone keyboards type 2–4 characters and pick a suggestion. Bad suggestions mean more typos and more abandoned searches. |
| **"Showing results for …"** (spell correction) | "kurtee", "chapal", "mangalsootra", "earfones" return zero or junk results. |
| **Hinglish and vernacular queries** | "lal saree shaadi ke liye", "bacchon ke kapde", Devanagari "लाल साड़ी", and voice queries transcribed with odd spellings. Sellers write English titles. |
| **Query → category / attributes** | "jhumka" should restrict to jewellery. "red kurti under 500" should become `{category: kurti, colour: red, price ≤ 500}`. |
| **Null and low-result queries** | Tail queries ("kanjeevaram silk saree pure zari") need rewriting or relaxation, not an empty page. |

Why this is sharper in India: a large share of new users are Tier-2/3, first-time smartphone shoppers who type phonetically in Latin script ("ee" vs "i", "w" vs "v", "z" vs "j"), mix Hindi and English, or speak to search instead of typing. No single spelling is "correct": *kurti, kurtee, kurthi* and *chappal, chapal, chappl* are all common.

**Money metric:** search conversion and GMV per search session. **QU-specific metrics:** null-result rate, query reformulation rate, autocomplete acceptance rate, keystrokes saved. **Guardrails:** over-correction rate (a valid query rewritten wrongly is worse than no correction), latency per keystroke, and offensive or unsafe suggestions.

---

## 2. Problem formulation

QU is a bundle of small models. Each has its own label source:

| Sub-task | ML task | Unit | Label source and traps |
|---|---|---|---|
| Spell correction / normalisation | Candidate generation + ranking, or seq2seq | query (or token in context) | **Reformulation pairs** from sessions: typed `x`, then within ~30 s typed `y` and clicked or ordered. *Trap:* not every reformulation is a correction ("kurti" → "anarkali kurti" is a refinement). Filter by edit distance or phonetic similarity and by `y` being more successful. |
| Transliteration (Devanagari ↔ Latin, Hinglish → English) | seq2seq at character level | word / query | Public parallel corpora (Aksharantar) plus your own reformulation and click pairs. *Trap:* one Hindi word has many valid romanisations. |
| Query → category | Multi-class or multi-label, hierarchical | query | **Click/order category distribution** per query: soft labels. *Traps:* position bias in which categories got clicked, ambiguous queries ("cover" means mobile cover, cushion cover or bedsheet cover), and new categories without history. |
| Attribute / entity extraction | Sequence tagging (BIO) | token | Weak labels from matching query tokens to catalog attribute values, plus LLM labels on the tail. |
| Query rewriting / expansion | Generation, or retrieval of similar successful queries | query | Session rewrites, co-click graphs, LLM-generated rewrites validated by downstream click rate. |
| Autocomplete (QAC) | Ranking of completions for a prefix | (prefix, user, time) | **The query the user eventually submitted.** *Traps:* suggestions shape what users submit (a feedback loop), and you only observe outcomes of what you suggested. |

Splits must be **time-based**. Query popularity shifts with seasons and sales, and randomly splitting a reformulation log leaks the same misspelling into train and test (the demo tests only on misspellings never seen in training).

---

## 3. Data and features

**Tables:** `query_log(user, session, ts, raw_query, lang_setting, input_mode[typed|voice|suggestion])`, `session_reformulations(q_from, q_to, dt, outcome)`, `query_category_stats(query, category, clicks, orders)`, `qac_log(prefix, shown[], accepted, final_query)`, `catalog vocabulary` (titles, attributes, brand list), `user_profile` (past categories, language).

| Model | Features |
|---|---|
| Spell candidate ranker | embedding cosine (char-n-gram or transformer), Damerau-Levenshtein distance, phonetic-key match (Soundex/Metaphone-style, adapted for Indic phonetics), log popularity of candidate, context LM score (does the candidate fit with neighbouring words?), result count and CTR if the candidate were searched, is-identity |
| Query classifier | subword or token embeddings of the query (transformer CLS or fastText mean), query length, presence of brand or attribute tokens, user's recent categories (for personalised disambiguation) |
| Autocomplete ranker | all-time count, recent (1-day / 7-day) count, trend ratio, user's category affinity, user's own past queries, edit distance for fuzzy matches, completion length, result count and conversion of the completed query, sale-event boost, safety flags |

---

## 4. Models

### 4.1 Baselines

**Noisy-channel spell correction** (Kernighan, Church & Gale 1990; Brill & Moore 2000): $\hat c=\arg\max_c P(c)\,P(w\mid c)$, with $P(c)$ a unigram (or n-gram) language model from query logs and $P(w\mid c)\propto e^{-\lambda\cdot\text{DL}(w,c)}$ from edit distance. Candidates are vocabulary words within distance ≤ 2. **Naive Bayes** for query → category: $\hat y=\arg\max_y \log P(y)+\sum_{t\in q}\log P(t\mid y)$ with Laplace smoothing. **Most Popular Completion (MPC)** for autocomplete: among logged queries that start with the prefix, suggest the top-$k$ by count (Bar-Yossef & Kraus 2011), served from a trie with cached top-$k$ at each node. All three are fast and still serve as fallbacks. They fail on the things Indian queries are full of: phonetic respellings that are far in raw edit distance, out-of-vocabulary inflections ("kurtiyan", "jhumke"), trends, and typos inside the prefix itself.

### 4.2 Current industry approach: spell correction and transliteration

The production pattern is **candidate generation → learned ranking**, with a seq2seq or LLM model for the hard tail:

1. **Candidate generation**, several sources merged:
   - edit-distance lookup with a symmetric-delete index (SymSpell-style): $O(1)$ lookups for distance ≤ 2,
   - **embedding nearest neighbours**: an encoder over character n-grams (or a small char-level transformer) trained so that a misspelling lands near its correction. This catches phonetic respellings ("mangalsootra" → "mangalsutra", "earfones" → "earphones") whose edit distance is large but whose sound and subword overlap is high,
   - phonetic keys and transliteration models (Hinglish ↔ English, Devanagari → Latin).
2. **Learned ranker** (GBDT or a small linear/softmax model) over the candidates, with the features in §3. The ranker also learns *when not to correct*, through the identity candidate and the context LM.
3. **seq2seq correction** (a character-level transformer encoder-decoder trained on reformulation pairs plus synthetic noise) for multi-word, context-dependent fixes ("red kurthi for womn" → "red kurti for women"). Beam search proposes candidates, and the same ranker decides.
4. **LLMs** handle the long tail offline: generate corrections or rewrites for low-frequency failing queries in batch, validate them (result count, click-through), and serve them from a lookup cache. Calling an LLM per keystroke or per query is usually too slow and expensive.

**Contrastive training of the char-n-gram encoder** (what the demo implements). Represent a word as the mean of embeddings of its word id plus hashed character 2–4-grams of `<word>` (fastText subwords, Bojanowski et al. 2017). For a batch of reformulation pairs $(w_i, c_i)$, minimise the in-batch softmax:

$$
\mathcal{L}=-\frac1B\sum_i\log\frac{\exp(\cos(e(w_i),e(c_i))/\tau)}{\sum_j\exp(\cos(e(w_i),e(c_j))/\tau)}
$$

Shared n-grams ("<ch", "chap", "pal>") make unseen variants land near their canonical word. Then rank the top-8 neighbours with a softmax over a linear score $s=\mathbf{w}^\top[\cos,\text{DL},\log P(c),\Delta\text{len},\text{first-char},\text{identity}]$, trained on held-out reformulation pairs.

**Transliteration.** A character-level seq2seq transformer trained on parallel word pairs (AI4Bharat's Aksharantar / IndicXlit cover 21 Indic languages). It is used both to map Devanagari queries into the Latin-script index and to generate Hinglish → English candidates ("safed" → "white") when a direct translation dictionary misses.

### 4.3 Current industry approach: query classification and attribute extraction

- **A fine-tuned multilingual encoder** (MuRIL, IndicBERT or XLM-R class models handle Hindi, Hinglish and English in both scripts) with a **multi-label sigmoid head over a hierarchical taxonomy** (L1 "Women Ethnic" → L2 "Kurtis" → L3 "Anarkali"). Train on soft labels from click distributions: $\mathcal{L}=-\sum_c \tilde p(c\mid q)\log\hat p(c\mid q)$, where $\tilde p$ is the de-biased share of orders in category $c$. A hierarchical consistency loss or top-down decoding keeps predictions on valid taxonomy paths.
- **Distilled for latency.** The transformer is the teacher. Serving uses a distilled small encoder, or even a fastText-style subword classifier for the per-query path, with the full model's predictions **cached for head queries** (a few lakh distinct queries cover most traffic). The demo's fastText-style model is this cheap student: word + subword embeddings → mean → softmax, trained end to end (Joulin et al. 2017).
- **Confidence gating.** Use the category as a *hard filter* only above a high calibrated confidence, as a *soft boost* (a ranking feature) in the middle range, and ignore it below. The demo shows the coverage vs accuracy trade-off.
- **Attribute extraction:** BIO sequence tagging (a transformer token classifier) for brand, colour, size, material, gender and price ("under 500" → `price_max=500`). Weak labels come from dictionary matching against catalog attribute values, and the tail is labelled by an LLM.

### 4.4 Current industry approach: query rewriting and expansion

- **Synonym and rewrite mining** from co-click and session graphs: queries that lead to clicks on the same products are rewrite candidates ("joote" ↔ "shoes", "chadar" ↔ "bedsheet"). Embedding similarity between queries (from the search bi-encoder of [01](../01_search_ranking/)) generalises this beyond observed co-clicks.
- **LLM query rewriting** for long-tail and null-result queries. Prompt or fine-tune an LLM to output a rewritten query and structured filters, then pick the rewrites that maximise downstream retrieval quality (Taobao's BEQUE, 2024, does this for long-tail queries). Query2doc (Wang et al. 2023) generates a pseudo-document to expand the query before retrieval. In production these run **offline in batch** and are cached. Online, only cheap models run.
- **Relaxation ladder** for zero results: drop the least important attribute, broaden the category, then fall back to dense-only retrieval.

### 4.5 Current industry approach: autocomplete

Production QAC is also **candidate generation → learned ranking**:

1. **Candidates:** an exact-prefix trie with cached top-$K$ per node (so lookup is $O(\lvert\text{prefix}\rvert)$), plus **fuzzy prefix matching** (Levenshtein automaton or DP-over-trie, distance ≤ 1–2) so "chpl" and "kurtee" still complete, plus personal history, plus (for unseen prefixes) a **neural language model** that generates completions (Park & Chiba 2017).
2. **Ranker** (GBDT or a small neural model) over around 50 candidates, using time-sensitive popularity (Shokouhi & Radinsky 2012), personalisation from the user's history and category affinity (Shokouhi 2013), result quality of the completed query, and fuzzy distance. It is trained with a listwise softmax over candidates, where the positive is the query the user finally submitted:

$$
\mathcal{L}=-\log\frac{e^{\mathbf w^\top x_{q^*}}}{\sum_{q\in\mathcal C(\text{prefix})}e^{\mathbf w^\top x_q}}
$$

3. **Filters:** safety blocklists, de-duplication of near-identical completions, and dropping completions with zero results (a suggestion that returns nothing is a broken promise).

### 4.6 Where it's heading (2025–2026)

- **One LLM call for all of QU.** A single fine-tuned small LLM emits `{corrected_query, language, category_path, attributes, rewrites}` as JSON. It is distilled for latency and cached for head queries, and it replaces several separately maintained models.
- **Generative and semantic autocomplete.** Completions conditioned on the session and user (generated, then validated against the catalog so nothing suggested returns zero results).
- **Voice-first and vernacular.** Speech recognition tuned on shopping vocabulary in Indic languages feeds the same QU stack. Errors look like phonetic respellings, which is another reason for phonetic-aware candidate generation.
- **Conversational shopping assistants** turn multi-turn requests ("shaadi ke liye lehenga, 3000 tak, delivery before 20th") into structured search calls. They are QU at a larger scale.

---

## 5. Worked example (the demo)

`python3 query_understanding.py` uses a 101-word Hinglish/English shopping vocabulary in 12 categories. Variants are generated mostly by **phonetic rules** (ee↔i, oo↔u, ph↔f, w↔v, z↔j, sh↔s, doubled or single consonants), plus vowel drops, fat-finger keyboard slips and transpositions. This matches how users actually misspell, rather than random edits.

Real output:

```
==============================================================================
PART 1  spell correction / transliteration normalisation (single words)
==============================================================================
reformulation pairs: 20000 train (3194 distinct misspellings), 2000 test (532 misspelt, all unseen in train)
  contrastive step   0  loss 2.042
  contrastive step 699  loss 0.020

method                                         fix rate keep valid  overall
no correction                                     0.000      1.000    0.734
noisy channel (uniform DL<=2 + prior)             0.887      1.000    0.970
char-n-gram bi-encoder, nearest neighbour         0.955      1.000    0.988
bi-encoder candidates + learned ranker            0.972      1.000    0.993
learned ranker weights [cos, edit_dist, log_prior, len_diff, first_char, identity]:
  +2.25 -1.09 +0.51 -0.30 +0.84 +0.66
examples: kurtee->kurti, chapal->chappal, jhumkaa->jhumka, lehnga->lehenga, mangalsootra->mangalsutra, bedshet->bedsheet, earfones->earphones, duppata->dupatta

==============================================================================
PART 2  query -> category classification (12 categories)
==============================================================================
train 12000 queries (labels = category of the clicked product); e.g. 'cooker'; 'green kurta wear baacchon'; 'saree ladies chiffon'
fastText-style classifier trained in 3.2s

model                                   test set                          acc  top3   mF1    ECE
naive Bayes (words)                     clean                           0.991 1.000 0.980  0.055
bi-encoder speller -> naive Bayes       clean                           0.991 1.000 0.980  0.055
fastText-style (words + char n-grams)   clean                           0.993 1.000 0.985  0.008
naive Bayes (words)                     noisy (40% of words misspelt)   0.854 0.907 0.858  0.137
bi-encoder speller -> naive Bayes       noisy (40% of words misspelt)   0.993 0.998 0.989  0.060
fastText-style (words + char n-grams)   noisy (40% of words misspelt)   0.980 0.997 0.971  0.028
naive Bayes (words)                     unseen inflections (kurtiyan)   0.298 0.488 0.251  0.058
bi-encoder speller -> naive Bayes       unseen inflections (kurtiyan)   0.991 0.992 0.984  0.056
fastText-style (words + char n-grams)   unseen inflections (kurtiyan)   0.992 1.000 0.985  0.032
fastText, noisy set, act only if confidence >= 0.5: coverage 97.8%, accuracy on covered 0.989
fastText, noisy set, act only if confidence >= 0.8: coverage 91.8%, accuracy on covered 0.997

==============================================================================
PART 3  autocomplete: MPC trie vs fuzzy candidates + learned re-ranker
==============================================================================
1500 distinct queries, 272,067 logged searches over 59 days, 131 trending; 4000 test sessions (20% of prefixes >=3 chars have a typo)

MRR@5                                             all   clean prefix    typo prefix trending query  prefix len<=2  prefix len>=3
MPC trie (all-time counts)                      0.353          0.402          0.045          0.283          0.271          0.386
MPC trie (last-7-day counts)                    0.396          0.451          0.046          0.483          0.315          0.428
fuzzy trie + learned re-ranker                  0.465          0.474          0.407          0.583          0.341          0.514
re-ranker weights [log_all_time, log_last7, log_trend, log_user_cat_affinity, edit_dist, length]:
  +0.48 +0.59 +0.36 +0.52 -3.59 -0.01
exact trie lookup with cached top-K: 0.7 us per call

total runtime 24.1s
```

Training time, lookup latency and runtime vary from machine to machine. The metrics are deterministic.

**Part 1: spelling.** There are 20k reformulation pairs; 25% are already-correct words, which the system must leave alone. The test set holds only misspellings never seen in training, so a lookup table would score zero. The uniform-cost noisy channel fixes 88.7%. Its failures are phonetic respellings that are ≥ 2 raw edits away, or where a more popular word sits at the same distance. The contrastive char-n-gram encoder (48-dim, hashed 2–4-grams, 700 steps of in-batch softmax, sparse Adagrad) fixes 95.5% by nearest neighbour. Re-ranking its top-8 with a learned model that adds edit distance, prior and first-character match reaches **97.2%**. The weights are sensible: cosine dominates, edit distance is negative, and the identity feature is positive, which keeps valid words unchanged (keep-valid 1.000 for every method here). In real logs, over-correction of valid rare words such as brand names is the main failure. That is what the identity and context-LM features guard against.

**Part 2: category.** The training queries carry 10% word noise, as real logs do. On clean queries everything is about 99%. With 40% of words misspelt, word-level naive Bayes drops to 0.854, because out-of-vocabulary tokens are silently ignored and the query falls back to the prior. On **unseen Hindi inflections** ("kurtiyan", "jhumke", "chappalen"), which never appear in training, naive Bayes collapses to 0.298. The subword classifier stays at 0.98–0.99 **with no separate speller**, because "kurtiyan" shares "<ku", "kur", "urt", "rti" with "kurti". It is also the best calibrated model (lowest ECE), which matters because the category is used as a confidence-gated filter. At confidence ≥ 0.8 it acts on 91.8% of noisy queries with 99.7% accuracy. A second lesson: putting a good normaliser in front of a simple classifier (speller → NB) matches or slightly beats the subword model on accuracy (0.993 vs 0.980 on the noisy set), though it is worse calibrated. In production you have both, and the normaliser also helps retrieval, not only classification.

**Part 3: autocomplete.** 1,500 queries follow a Zipf popularity, 8% of them festival or sale items trending over the last 10 days, plus 3,000 users with peaky category tastes. The all-time MPC trie gets MRR@5 0.353 and is nearly useless on typo'd prefixes (0.045), since the exact-prefix path does not exist. Switching to 7-day counts helps trending queries (0.283 → 0.483). Fuzzy (edit-distance-1) trie candidates plus a listwise re-ranker on all-time, 7-day, trend, user-affinity, edit-distance and length features reach **0.465 overall, 0.407 on typo prefixes and 0.583 on trending queries**. The large negative edit-distance weight means the model prefers exact matches when they exist and uses fuzzy ones only as a rescue. Short prefixes (≤ 2 characters) stay hard for everyone: there is simply not enough signal, which is why personalisation (user-affinity weight +0.52) matters most there.

---

## 6. Evaluation

### Offline

| Task | Metric | Formula / note |
|---|---|---|
| Spell correction | fix rate (recall on misspelt), keep-valid rate (1 − over-correction), precision of corrections | Report both. A model can buy fix rate with over-correction. Weight by query frequency. |
| Spell correction (downstream) | null-result rate and NDCG of results for corrected vs raw queries | What actually matters to users |
| Query classification | accuracy, top-k accuracy, macro-F1, **ECE** | $\text{ECE}=\sum_b \frac{n_b}{N}\lvert \text{acc}_b-\text{conf}_b\rvert$; macro-F1 so tail categories count |
| Classification (as a filter) | coverage vs accuracy at threshold, recall of the correct category in the top-k used for retrieval | |
| Autocomplete | MRR@k, success@k, **keystrokes saved** ($1-\frac{\text{chars typed}}{\text{chars of final query}}$), by prefix length | Slice by prefix length, typo vs clean, head vs trending |

Slice everything by language and script (English / Hinglish / Devanagari), by query frequency (head / torso / tail), and by input mode (typed / voice).

### Online

- **A/B on search conversion and null-result rate.** For spelling, also the "did you mean" click-through and the share of users who click "search instead for [original]" (a direct over-correction signal).
- **Autocomplete:** acceptance rate, keystrokes saved, conversion of sessions that started from a suggestion, latency per keystroke.
- **Guardrails:** p99 latency, offensive-suggestion reports, zero-result suggestions.

### Why offline and online disagree

- Offline spell tests use logged reformulations, which are biased towards errors the *current* system failed on (otherwise the user would not have re-typed).
- Autocomplete suggestions change what users type. Offline replay assumes the same final query would have been submitted, which ignores that users accept "good enough" suggestions.
- Category accuracy offline ignores how the category is *used*: a 99%-accurate hard filter can still hurt if the 1% of errors fall on high-GMV ambiguous queries.

---

## 7. Serving and production notes

- **Latency:** the QU budget is typically 10–30 ms of the search request. Autocomplete runs per keystroke with a p99 target of tens of ms. Debounce on the client and serve from in-memory tries with cached top-$K$ per node.
- **Caching:** head queries (a few lakh distinct strings) get the full QU result precomputed by the big models: transformer classifier, LLM rewrite, corrections. Only tail queries hit online models.
- **Refresh cadence:** trending autocomplete counts are refreshed every few minutes to hourly (sale events, festivals, viral products). Spell and transliteration vocab daily (new brands, new product names). Classifiers weekly or monthly, plus a taxonomy-change trigger.
- **Cold start:** new categories or brands have no query history. Seed the spelling vocabulary and autocomplete from catalog titles and attributes, and the classifier from catalog text (titles labelled with their category are free training data).
- **Monitoring:** null-result rate by language, the "search instead for" rate, suggestion acceptance by prefix length, classifier confidence distribution drift, and new-token rate (OOV spikes mean vocabulary is stale).

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Over-correcting valid rare words (brands, new products: "boult" → "bolt") | Correct query becomes wrong, and the user sees irrelevant results | Identity candidate + context features in the ranker, catalog vocab whitelist, higher threshold for correcting tokens that exist in the catalog |
| Uniform edit costs | Phonetic Hinglish variants are far in raw edits, and keyboard slips differ from sound-alike errors | Learned channel / embedding candidates (demo: 88.7% → 97.2%) |
| Testing on misspellings seen in training | Measures memorisation, not generalisation | Split by time and evaluate on unseen variants (as in the demo) |
| Treating every reformulation as a correction | "kurti" → "anarkali kurti" is a refinement, so the model learns to rewrite valid queries | Filter pairs by similarity and by improved outcome |
| Word-level classifiers on vernacular text | OOV inflections fall back to the prior (demo: 0.298 accuracy) | Subword / multilingual encoders, a normaliser in front |
| Category as a hard filter at any confidence | Wrong filter means zero relevant results | Calibrate, then use hard filter / soft boost / ignore by confidence band |
| Autocomplete on all-time counts only | Trends (Rakhi, Diwali, sale items) surface days late | Time-decayed counts, trend features, frequent refresh |
| Suggestions that return zero results, or are unsafe | Breaks trust; brand and PR risk | Filter completions by result count, safety blocklist |
| Calling an LLM synchronously per query | Latency and cost explode; outputs vary run to run | Batch offline for the tail, cache, and keep a deterministic fallback |
| Ignoring script | Devanagari queries miss a Latin-script index entirely | Transliterate at QU, or use script-agnostic multilingual encoders |

---

## 9. Interview questions

1. **Design spell correction for Hinglish queries.** Generate candidates from edit-distance lookup (symmetric delete), char-n-gram or embedding neighbours, phonetic keys and transliteration. Rank with GBDT on cosine, edit distance, prior, context LM and result count, including an identity candidate. Use seq2seq or LLM offline for the tail. Train on filtered session reformulations plus synthetic phonetic noise.
2. **What is the noisy channel model and where does it break?** $\arg\max_c P(c)P(w\mid c)$. It breaks when the channel is mis-specified (uniform edit costs vs phonetic respellings), when context matters ("jute bag" vs "joote"), and on valid rare words, which get over-corrected.
3. **How do you avoid over-correcting brand names?** A catalog vocabulary whitelist, an identity feature, requiring the correction to *increase* result quality, and per-token confidence thresholds. Monitor the "search instead for" click rate.
4. **Why char n-grams / subwords for Indian queries?** Unseen spellings and inflections share subwords with known words, so they get meaningful embeddings instead of being OOV. The demo shows NB at 0.30 vs subword at 0.99 on unseen inflections.
5. **How would you get labels for query → category?** Click and order category distributions per query as soft labels (position-debiased), catalog titles with their categories as extra training text, and an LLM or humans for tail and ambiguous queries. Evaluate on a human-labelled set.
6. **The classifier says "electronics" with 0.55 confidence for "cover". What do you do?** Do not hard-filter. Use the category distribution as a ranking feature or blend results across the top categories, and personalise with the user's recent categories.
7. **How does autocomplete differ from search ranking?** Much tighter latency (per keystroke), candidates from a prefix trie, very short and ambiguous input, strong time sensitivity, and a feedback loop where suggestions shape what users submit. It uses the same candidate-then-rank structure.
8. **How do you make autocomplete handle typos?** Fuzzy prefix matching (a Levenshtein automaton or DP over the trie with distance ≤ 1–2), with an edit-distance penalty in the ranker so exact matches win when they exist.
9. **Where do LLMs fit in QU today?** Offline batch rewriting of tail and null-result queries, generating training labels (categories, attributes, corrections), and acting as a teacher for distilled models. Online, they are used in the conversational assistant path. They are rarely called synchronously on the main search path, because of latency, cost and determinism.
10. **How would you evaluate spell correction offline?** On a time-split, held-out set of unseen misspellings plus valid queries: fix rate, keep-valid rate and correction precision, weighted by frequency. Then measure downstream null-result rate and NDCG on the corrected vs original query.
11. **Big Billion Days starts tomorrow. What changes in QU?** Refresh trending counts every few minutes, pre-seed suggestions for sale campaigns and deal names, add new brand and campaign tokens to the spelling whitelist, and pre-compute QU results for expected head queries.

---

## 10. References

- Kernighan, M., Church, K. & Gale, W. (1990). *A Spelling Correction Program Based on a Noisy Channel Model.* COLING.
- Brill, E. & Moore, R. (2000). *An Improved Error Model for Noisy Channel Spelling Correction.* ACL.
- Bojanowski, P., Grave, E., Joulin, A. & Mikolov, T. (2017). *Enriching Word Vectors with Subword Information.* TACL.
- Joulin, A., Grave, E., Bojanowski, P. & Mikolov, T. (2017). *Bag of Tricks for Efficient Text Classification.* EACL.
- Conneau, A. et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-R). ACL.
- Khanuja, S. et al. (2021). *MuRIL: Multilingual Representations for Indian Languages.* arXiv:2103.10730.
- Kakwani, D. et al. (2020). *IndicNLPSuite: Monolingual Corpora, Evaluation Benchmarks and Pre-trained Multilingual Language Models for Indian Languages.* Findings of EMNLP.
- Madhani, Y. et al. (2023). *Aksharantar: Open Indic-language Transliteration Datasets and Models for the Next Billion Users.* Findings of EMNLP.
- Bar-Yossef, Z. & Kraus, N. (2011). *Context-Sensitive Query Auto-Completion.* WWW.
- Shokouhi, M. & Radinsky, K. (2012). *Time-Sensitive Query Auto-Completion.* SIGIR.
- Shokouhi, M. (2013). *Learning to Personalize Query Auto-Completion.* SIGIR.
- Park, D. H. & Chiba, R. (2017). *A Neural Language Model for Query Auto-Completion.* SIGIR.
- Wang, L., Yang, N. & Wei, F. (2023). *Query2doc: Query Expansion with Large Language Models.* EMNLP.
- Peng, W. et al. (2024). *Large Language Model based Long-tail Query Rewriting in Taobao Search* (BEQUE). WWW Companion.
