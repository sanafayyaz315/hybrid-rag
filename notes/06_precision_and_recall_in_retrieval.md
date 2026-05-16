# Precision and Recall in Retrieval — Notes

How to measure retrieval quality, and how the two metrics interact in a two-stage pipeline (retrieve + rerank).

---

## 1. The Two Core Metrics

For a given query, suppose:
- Some docs in the corpus are **truly relevant** to the query (ground truth).
- Your retriever returns some **top-k docs**.

**Recall** answers: *"Did we find all the relevant docs?"*
**Precision** answers: *"Of what we returned, how much was actually relevant?"*

```
Recall@k    = (relevant docs in top-k) / (total relevant docs in corpus)
Precision@k = (relevant docs in top-k) / k
```

### Tiny example

Corpus has **3 truly relevant docs** for a query. You retrieve top-10. Of those 10, **2 are relevant**.

```
Recall@10    = 2 / 3  = 0.67   (missed 1 relevant doc)
Precision@10 = 2 / 10 = 0.20   (most of what we returned was noise)
```

Both metrics are at the same `k`, but they tell you different things.

---

## 2. How They Behave as k Grows

**Recall@k:** rises monotonically (or stays flat) — looking at more results can only find more relevant docs, never fewer. Saturates at 1.0 when all relevant docs are captured.

**Precision@k:** typically **falls** as k grows — the first few results are usually the best matches; deeper results have more noise.

```
       Recall                            Precision
1.0 ┤         ╭──────────         1.0 ┤╮
    │        ╱                        │ ╲
0.8 ┤       ╱                     0.8 ┤  ╲
    │      ╱                          │   ╲
0.6 ┤     ╱                       0.6 ┤    ╲___
    │    ╱                            │        ╲___
0.0 ┴────────────                  0.0 ┴────────────
     10  50  100  k                    10  50  100  k
```

You can't optimize both at the same time with a single retriever — increasing k trades precision for recall.

This is why we have two-stage pipelines.

---

## 3. Two-Stage Pipelines: Two Precision Metrics

In a retrieve-then-rerank pipeline (like this project's):

```
Retrieve top_k candidates (e.g., 50)
              ↓
Rerank with cross-encoder
              ↓
Keep top_n (e.g., 5)
              ↓
Pass to LLM
```

There are **two different precision metrics** to track. Don't conflate them.

### Retrieval-stage precision

```
Precision@top_k_retrieve = (relevant docs in top-k retrieve) / top_k_retrieve
```

- Measures the **noise level of the candidate pool**.
- Mostly diagnostic. Doesn't directly affect final answer quality.
- Drops as `top_k_retrieve` grows (mechanical — more candidates means smaller % relevant).

### Final precision (what reaches the LLM)

```
Final precision = (relevant docs passed to LLM) / top_k_rerank
```

- Measures the **quality of context the LLM actually sees**.
- This is the metric that matters for answer quality.

---

## 4. Why Retrieval Precision Drops But Final Precision Doesn't

This is the key insight that separates the two metrics. They both ask "% relevant," but **operate on different sets**:

- **Retrieval precision** measures the **candidate pool** (e.g., 50 or 100 docs).
- **Final precision** measures the **output of reranking** (e.g., top 5 docs sent to the LLM).

### What happens when you double the candidate pool

When you double `top_k_retrieve` (say 50 → 100):

- The **denominator** of retrieval precision doubles (you now have 100 candidates instead of 50).
- The **numerator** (number of relevant docs in the pool) barely changes — there are only so many relevant docs in the corpus.
- So the ratio drops.

But the **cross-encoder doesn't care about pool size**. It picks the best N docs from whatever pool it gets. As long as the relevant docs are **in the pool**, the reranker will promote them. The 50 extra (mostly irrelevant) candidates just get filtered out at the reranking stage.

So:
- Retrieval precision drops mechanically (more denominator, same numerator).
- Final precision is unaffected — the reranker filtered the noise.

### Concrete example

3 truly relevant docs exist in the corpus.

| top_k_retrieve | Pool composition       | Retrieval precision | Recall | Cross-encoder picks top 5 → relevant | Final precision |
|----------------|------------------------|---------------------|--------|--------------------------------------|-----------------|
| 10             | 2 relevant + 8 noise   | 2/10 = 0.20         | 0.67   | 2 relevant + 3 fillers               | 2/5 = **0.40**  |
| 50             | 3 relevant + 47 noise  | 3/50 = 0.06         | 1.00   | 3 relevant + 2 fillers               | 3/5 = **0.60**  |
| 100            | 3 relevant + 97 noise  | 3/100 = 0.03        | 1.00   | 3 relevant + 2 fillers               | 3/5 = **0.60**  |

Trace through it:
- **10 → 50:** recall improves (0.67 → 1.00) because the 3rd relevant doc finally enters the pool. Final precision improves (0.40 → 0.60). Retrieval precision drops (0.20 → 0.06) — looks worse, but doesn't matter.
- **50 → 100:** recall already saturated. Final precision flat. Retrieval precision keeps dropping (0.06 → 0.03) — totally fine, just diagnostic noise. Latency doubled for nothing.

**The takeaway:** retrieval precision is a diagnostic side effect of widening the net. Final precision is the metric you actually optimize.

### The most important rule in two-stage pipelines

> The cross-encoder can only promote relevant docs that are **in the pool**. If retrieval misses a relevant doc, the reranker can't bring it back.

So **final precision rises with `top_k_retrieve` only as long as recall is still climbing.** Once recall saturates, final precision plateaus.

---

## 5. How to Tune `top_k_retrieve` (the eval-curve approach)

Build an **eval set**: 50–500 queries with known relevant docs. Run the pipeline at multiple top_k values:

| top_k_retrieve | Recall | Final precision | Latency |
|----------------|--------|-----------------|---------|
| 10             | 0.55   | 0.55            | 50 ms   |
| 25             | 0.78   | 0.71            | 90 ms   |
| 50             | 0.92   | 0.84            | 180 ms  |
| 100            | 0.96   | 0.85            | 360 ms  |
| 200            | 0.97   | 0.85            | 720 ms  |

Look for the **knee of the recall curve**.

> "k=50 would be better because recall barely increased but latency doubled as k doubled. If recall isn't improving, precision at the final step is very less likely to increase."

The trade at 50 → 100: +0.04 recall, no final precision gain, 2× latency. Not worth it. Set top_k = 50.

This is one of the things RAGAS will automate.

---

## 6. Stage Ownership: Which Metric Belongs to Which Stage

Each stage of a two-stage pipeline owns a specific metric:

| Stage         | Owns     | Why                                                         |
|---------------|----------|-------------------------------------------------------------|
| Retrieval (bi-encoder + BM25 + RRF) | Recall   | Determines which docs are in the candidate pool. |
| Reranking (cross-encoder)           | Precision | Determines the ordering within that pool.        |

**Consequences:**
- A **better retriever** improves recall.
- A **better reranker** improves precision **only if recall was not the bottleneck**.

> "Retrieval recall is not related to cross-encoder so recall will remain the same. If the retrieval step performs poorly, a better cross-encoder model can't fix that, but it will improve precision of the reranking step."

This stage-by-stage decomposition is the foundation of RAG diagnostics:

- **Bad recall** (relevant docs missing from top_k) → fix retrieval (better embeddings, BM25 tuning, query rewriting).
- **Bad precision** (relevant docs in top_k but ranked low) → fix reranker.
- **Recall & precision fine but bad answers** → fix generation (prompt, LLM, context formatting).

---

## 7. Why Final Precision Matters

Why care about precision if the LLM "could just ignore" irrelevant docs?

1. **Cost.** LLM input is metered by token. More irrelevant context = higher cost per query.
2. **Latency.** Longer context = slower generation.
3. **Hallucinations.** Irrelevant context can seed plausible-sounding but wrong answers.
4. **Lost in the middle.** LLMs underweight info buried in long contexts. Noise pushes signal away from edges where it's most attended to.
5. **Distraction.** Tangentially-related docs pull answers off-topic.

Final precision is the closest retrieval-side metric to user-facing answer quality.

---

## 8. Mental Model

> Recall is "did we find what's there." Precision is "of what we returned, how much was useful." In a two-stage pipeline, the precision that matters is **of the final top-k passed to the LLM** — not the retrieval-stage precision. Increasing `top_k_retrieve` helps final precision only as long as recall was the bottleneck. Once recall saturates, more candidates just cost latency. Each stage owns its metric: retrieval owns recall, reranking owns precision.

---

## 9. Quick Reference

**Formulas:**
```
Recall@k         = (relevant in top-k) / (total relevant in corpus)
Precision@k      = (relevant in top-k) / k
Final precision  = (relevant passed to LLM) / top_k_rerank
```

**As k grows (retrieval-stage):**
- Recall: rises, then plateaus
- Retrieval precision: drops
- Final precision: tracks recall — rises while recall climbs, plateaus when it saturates
- Latency: linear

**Tuning rule:**
- Set `top_k_retrieve` at the **knee of the recall curve**.
- Anything beyond is wasted compute.

**Stage ownership:**
- Retrieval → recall
- Reranking → final precision
- A better reranker can't fix retrieval recall.

**Diagnostic:**
- Bad answers? Decompose: is recall low, is precision low, or is generation the issue? Fix that specific stage.
