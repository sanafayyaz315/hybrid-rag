# RRF (Reciprocal Rank Fusion) — Notes

Combines ranked results from multiple retrievers (e.g., dense + sparse) into one unified ranking.

---

## 1. Why Fusion Is Hard

Dense and sparse retrievers produce scores on **incomparable scales**:

- Dense (cosine similarity): ~0.3–0.9
- BM25: unbounded positive, could be 3, 15, 72...

Adding scores directly → BM25 dominates. Normalizing is fragile (distributions differ per query and corpus).

**RRF's fix: throw away scores, use ranks.**

---

## 2. The Formula

```
RRF_score(doc) = Σ  1 / (k + rank_i(doc))
                 i
```

- `rank_i(doc)` = doc's rank in retriever `i`'s list (1-indexed, #1 = best)
- `k` = smoothing constant, default **60**
- If doc is absent from retriever `i`'s results → contribution is 0

---

## 3. Worked Example

Two retrievers return top-5. k=60.

| Doc | Dense rank | Sparse rank | RRF score           |
|-----|------------|-------------|---------------------|
| A   | 1          | 2           | 1/61 + 1/62 = **0.03252** |
| B   | 2          | 4           | 1/62 + 1/64 = **0.03176** |
| F   | —          | 1           | 1/61 = 0.01639       |
| C   | 3          | —           | 1/63 = 0.01587       |

**Fused top:** A > B > F > C

**Key insight:** Docs in **both** lists rise to the top, even if not #1 in either. Consensus beats single-retriever confidence.

---

## 4. The Role of `k`

Controls how much the top ranks dominate vs how much consensus matters.

| Rank | k=0   | k=60    |
|------|-------|---------|
| 1    | 1.000 | 0.01639 |
| 2    | 0.500 | 0.01613 |
| 10   | 0.100 | 0.01429 |
| 50   | 0.020 | 0.00909 |

- **k = 0** → rank 1 dominates. Single-retriever #1 beats any consensus. RRF loses its purpose.
- **k = 60** (default) → contributions are compressed → consensus across retrievers matters more than being #1 in one.
- **k → ∞** → all ranks look equal → fusion becomes noise.

`k = 60` is empirically the sweet spot.

---

## 5. Properties

**Pros**
- Score-scale invariant.
- Natural consensus boost.
- No tuning needed.
- Scales to N retrievers — just add terms to the sum.

**Cons**
- Ignores score magnitudes (confidence info lost).
- Equal-weights all retrievers by default.
- A doc at rank 1 and rank 1000 ≈ a doc at rank 500 and rank 501.

---

## 6. Variants

**Weighted RRF** — bias toward a stronger retriever:
```
RRF_weighted(doc) = Σ  w_i / (k + rank_i(doc))
```

**Multi-retriever** — works with any number N of retrievers by extending the sum:
```
e.g., three retrievers: 1/(k+r1) + 1/(k+r2) + 1/(k+r3)
```

---

## 7. In This Project

[src/qdrant_utils.py:324](../src/qdrant_utils.py#L324):

```python
client.query_points(
    query=FusionQuery(fusion=Fusion.RRF),
    prefetch=[
        Prefetch(query=dense_vec,  using="dense",  limit=50),
        Prefetch(query=sparse_vec, using="sparse", limit=50),
    ],
    limit=50,
)
```

- Qdrant runs both prefetches in parallel, applies RRF internally (`k=60`), returns fused top-50.
- The fused output feeds the parent-chunk lookup → cross-encoder reranker → LLM.
- RRF is the first-stage fusion; cross-encoder is the second-stage precise reranker.

---

## 8. Mental Model

> Each retriever votes with a ranked list. RRF adds up each doc's reciprocal ranks across all voters. Docs that multiple retrievers rank highly win. `k=60` keeps no single retriever's #1 from dominating.

---

## 9. Quick Reference

| | |
|---|---|
| **Formula** | `Σ 1 / (k + rank_i)` |
| **Default k** | 60 |
| **Input** | Ranked lists from N retrievers |
| **Output** | Single fused ranking |
| **Best for** | Combining retrievers with incomparable scores |
| **Avoid when** | Score magnitudes carry real info, or you have labels to train LTR |
