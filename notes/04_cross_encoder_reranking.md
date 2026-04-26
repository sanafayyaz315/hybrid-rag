# Cross-Encoder Reranking — Notes

The precision-rescuing second stage of retrieval. Slow but accurate.

---

## 1. The Problem with Bi-Encoders

Bi-encoders (your dense embedder) encode query and doc **separately**:
```
query → model → q_vector
doc   → model → d_vector
score = cos(q_vector, d_vector)
```

Query and doc never see each other during encoding. Each gets compressed into a generic-purpose vector, hoping related pairs land near each other.

**Failure mode:** when two docs contain the same key terms but only one truly answers the query, a bi-encoder often can't tell them apart. It has no mechanism for asking "given *this* query, which words in *this* doc matter?"

---

## 2. Cross-Encoder Architecture

A cross-encoder takes the **query and doc concatenated** as a single sequence and runs them through a transformer together.

### Input format

```
[CLS] How do I deploy Python to AWS Lambda? [SEP] Deploying to AWS Lambda requires... [SEP]
```

- `[CLS]` — special token at position 0. The model is trained to put pair-level relevance info into this token's final vector.
- `[SEP]` — separator. Marks where query ends and doc begins.
- Treated as **one sequence**.

### Forward pass

```
[CLS] query [SEP] doc [SEP]                           single sequence
        ↓ tokenize → token IDs
N token IDs                                           shape: [N]
        ↓ embedding lookup
N × d matrix                                          shape: [N, d]
        ↓ transformer layers (full self-attention across query AND doc)
N × d matrix                                          shape: [N, d]
        ↓ take [CLS] vector (position 0) — CLS pooling
d-dim vector                                          shape: [d]
        ↓ linear projection: Linear(d → 1)
single relevance score                                shape: [1]
```

### Key differences from bi-encoder

| Aspect          | Bi-encoder                   | Cross-encoder                              |
|-----------------|------------------------------|--------------------------------------------|
| Input           | One text at a time           | Query + doc concatenated                   |
| Self-attention  | Within one text              | Across query AND doc tokens                |
| Pooling         | Mean over all tokens         | CLS only (just position 0)                 |
| Head            | None — output is the vector  | `Linear(d → 1)` — output is a scalar       |
| Output          | d-dim embedding              | Single relevance score                     |
| Compare via     | Cosine / dot product         | The score IS the comparison                |

**Bi-encoder ends at "a vector." Cross-encoder ends at "a number."** A vector can be compared to others. A number is the comparison.

---

## 3. Linear Projection (the head)

The "head" of a cross-encoder is a linear projection — a single matrix multiply + bias, with **no activation function**:

```
score = W @ cls_vector + b

where:
- cls_vector: [d]                  (e.g., 384 for MiniLM)
- W:          [1 × d]              (learned weights)
- b:          [1]                  (learned bias)
- score:      [1]                  (a single number)
```

PyTorch:
```python
linear_head = nn.Linear(in_features=d, out_features=1)
score = linear_head(cls_vector)
```

**"Projection"** is geometric language for "linear map" — projecting a d-dim vector down to 1-dim space. Same operation, more dramatic phrasing.

**Linear projections in transformers are everywhere:**
- Q, K, V projections in attention
- Output heads (like this one)
- Feedforward layers (project up, then back down)

The cross-encoder head is the simplest case: project from `d` to `1`.

`W` and `b` are learned during training on labeled (query, doc, relevance) triples (e.g., MS MARCO).

---

## 4. Why Cross-Encoders Are More Accurate

The bi-encoder asks: *"What's a generic representation of this text?"*
The cross-encoder asks: *"Given this specific query, how relevant is this specific doc?"*

The second question is much closer to what we actually want.

Because self-attention spans both query and doc, the cross-encoder can:
- Attend to the same word in both (e.g., "Lambda" in query and doc) and judge if the contexts match.
- Detect that doc B mentions the query's keyword only in passing while doc A discusses it directly.
- Capture fine-grained token-level interactions invisible to a bi-encoder's averaged vector.

Result: cross-encoders typically beat bi-encoders by 5–15 percentage points on retrieval benchmarks (nDCG, MRR).

---

## 5. Why Cross-Encoders Are Slow

Cost per query:

| Method        | Forward passes per query | Per-pass cost            |
|---------------|--------------------------|--------------------------|
| Bi-encoder    | 1 (encode query) + N dot products | dot product is trivial |
| Cross-encoder | N (one per doc)          | full transformer pass    |

For a 1M-doc corpus:
- Bi-encoder + HNSW: ~10 ms per query.
- Cross-encoder over full corpus: ~3 hours per query.

Cross-encoders **cannot precompute anything** — the (query, doc) pair must be evaluated together. So you can't run them as the primary retriever over a large corpus.

---

## 6. The Two-Stage Pattern (Retrieve-then-Rerank)

Standard solution:

```
Stage 1 (recall):    Bi-encoder + BM25 + RRF → top_k candidates (k ~ 50–100)
                      Fast. Wide net. Imperfect ranking.
                              ↓
Stage 2 (precision): Cross-encoder reranks the candidates
                      Slow per pair, but the pool is small.
                              ↓
                     Top-N for the LLM (N ~ 3–10)
```

- **Stage 1 owns recall** — getting the relevant docs into the candidate pool.
- **Stage 2 owns precision** — ranking the pool accurately.

Each stage has a job; you measure each independently. **A better cross-encoder can never improve recall** — it can only reorder what stage 1 found.

---

## 7. Precision and Recall in the Pipeline

Two precision metrics live in this pipeline. Don't conflate them.

### Retrieval-stage precision

```
Precision@top_k_retrieve = (relevant docs in top-k retrieve) / top_k_retrieve
```

Drops as `top_k_retrieve` grows. **Mostly diagnostic.** Not the metric that affects answer quality.

### Final precision (what the LLM sees)

```
Final precision = (relevant docs passed to LLM) / top_k_rerank
```

This is what matters for answer quality. Bigger context with mostly relevant docs → better answers; bigger context with noise → hallucinations and "lost in the middle."

### How metrics behave as `top_k_retrieve` grows

| Metric                | Behavior                                       |
|-----------------------|------------------------------------------------|
| Retrieval precision   | Drops (more candidates, more noise)            |
| Recall                | Rises, then plateaus                           |
| **Final precision**   | **Rises with recall, plateaus when recall does** |
| Latency               | Linear growth                                  |

**Key rule:** final precision is **bottlenecked by recall**. The cross-encoder can only promote relevant docs that are *in the pool*. Once recall saturates, more candidates buy nothing for final precision.

### Concrete example

3 truly relevant docs exist in the corpus.

| top_k_retrieve | Relevant in pool | Recall | Final precision (top-5 to LLM) |
|----------------|------------------|--------|--------------------------------|
| 10             | 2                | 0.67   | 2/5 = **0.40**                 |
| 50             | 3                | 1.00   | 3/5 = **0.60**                 |
| 100            | 3                | 1.00   | 3/5 = **0.60**                 |

Going 50 → 100: recall already saturated. Final precision flat. Latency doubled. **Don't do it.**

### The tuning rule

Set `top_k_retrieve` at the **knee of the recall curve**. That's where recall has saturated; anything beyond is wasted compute.

You can't find the knee by intuition — you have to measure on an eval set. (This is one of the things RAGAS will automate.)

---

## 8. Why Final Precision Matters

Why care about precision when the LLM "could just ignore" irrelevant docs?

1. **LLM context window is finite and expensive.** More tokens = higher cost, slower generation.
2. **Irrelevant context confuses the LLM.**
   - Hallucinations (LLM weaves in plausible-but-irrelevant facts).
   - "Lost in the middle" — LLMs underweight info buried in long contexts.
   - Distraction (tangentially-related docs pull answers off-topic).
3. **Final precision correlates with user-facing answer quality.** It's the closest retrieval metric to actual product quality.

---

## 9. In This Project

[src/rerank.py:15](../src/rerank.py#L15): `cross-encoder/ms-marco-MiniLM-L6-v2`
- 6-layer MiniLM backbone (~80 MB), CPU-friendly.
- Trained on MS MARCO (~530K query-passage relevance pairs).
- Output: scalar relevance score per (query, passage) pair.

### Pipeline integration

```
Dense + Sparse retrieval → RRF fusion → top-50 child chunks
        ↓
Parent chunk lookup (Postgres)
        ↓
Cross-encoder reranks the parent chunks       ← reranking happens at PARENT granularity
        ↓
Top-5 parents → LLM
```

[src/rag.py:217](../src/rag.py#L217):
```python
scores = self.reranker.rerank(query=query, docs=retrieved_parents, top_k=rerank_top_k)
retrieved_parents = self.reranker.get_ranked_docs(docs=retrieved_parents, scores=scores)
```

### Why rerank parents, not children

- Parent chunks have richer context (~2000 chars vs ~400).
- Cross-encoder benefits from richer context to make precise relevance judgments.
- Bonus: the same parent chunks get passed to the LLM, so the cross-encoder is judging exactly what the LLM will see.

This is the small-to-big pattern paying off across stages: small chunks for retrieval (avoid dilution), parent chunks for reranking and generation (richer context).

### Tuning knobs

| Config             | Default | Effect                                              |
|--------------------|---------|-----------------------------------------------------|
| `top_k`            | 50      | Retrieval candidate pool. Drives recall + latency.  |
| `rerank_top_k`     | 5       | How many docs reach the LLM. Drives context size.   |
| Reranker model     | MiniLM  | Quality vs speed. Stronger options: BGE-reranker-large, DeBERTa, Cohere rerank API. |

**When to skip reranking:**
- Tiny corpus (< 20 docs).
- Brutal latency budget (sub-100 ms total).
- Domain has highly distinctive vocabulary → recall already very high.

---

## 10. Mental Model

> A bi-encoder asks "what's a generic representation of this text?" and is fast but imprecise. A cross-encoder asks "given this specific query, how relevant is this specific doc?" and is precise but slow. The standard pattern is **retrieve with bi-encoder + BM25, rerank with cross-encoder**. Bi-encoders give recall; cross-encoders give precision. Each stage owns its metric. Final precision is bottlenecked by retrieval recall.

---

## 11. Quick Reference

**Architecture:** `[CLS] query [SEP] doc [SEP]` → transformer → CLS vector → `Linear(d → 1)` → score.

**Pooling:** CLS (position 0), not mean. Trained so [CLS] absorbs pair-level info.

**Head:** linear projection, no activation. Just `W @ cls_vector + b`.

**Cost:** N transformer passes per query for N docs. Linear in N, but per-pass cost is enormous → can't run over full corpus.

**Pattern:** retrieve top_k candidates → rerank with cross-encoder → keep top_n for LLM.

**Tuning:** sweep `top_k_retrieve` on an eval set, find the knee of the recall curve, set top_k there.

**Metric ownership:**
- Retrieval stage → recall
- Reranking stage → final precision
- Final precision is bottlenecked by recall.

**Models in this project:**
- Reranker: `cross-encoder/ms-marco-MiniLM-L6-v2`
- Reranks parent chunks (~2000 chars), not children (~400 chars).
- top_k=50, rerank_top_k=5.
