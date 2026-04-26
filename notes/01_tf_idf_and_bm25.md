# TF-IDF and BM25 — Notes

Sparse retrieval fundamentals and how they power the sparse half of hybrid retrieval in this project.

---

## 1. The Core Problem

Given a corpus of documents and a user query, rank documents by relevance.

Naive approach: count query-term occurrences per doc. Broken because:
- Long docs always win (more words = more matches).
- Common words like "the", "is" match everywhere but carry no signal.
- Seeing a term 100× isn't 100× more relevant than seeing it once.

TF-IDF and BM25 fix these, one by one.

---

## 2. TF — Term Frequency

**Definition:** How many times a term appears in a single document.

```
TF(term, doc) = count of term in doc
```

- **Per-document** metric.
- Precomputed at indexing time (stored in the inverted index / sparse vector).
- At query time, docs already have their TF baked in — no recomputation.

Some variants divide by doc length for a "percentage" form, but BM25 does **not** use that version.

---

## 3. DF and IDF — Document Frequency and Inverse Document Frequency

**DF (Document Frequency):** How many documents in the corpus contain the term.

**IDF (Inverse Document Frequency):** How *rare* / *informative* a term is.

```
IDF(term) = log(N / DF(term))
```

where:
- `N` = total docs in the corpus
- `DF(term)` = docs containing the term

### Intuition

| Term       | DF (out of 10,000) | IDF = log(N/DF) | Meaning               |
|------------|--------------------|-----------------| -----------------------|
| "the"      | 10,000             | log(1) = 0      | Useless for ranking   |
| "learning" | 1,000              | ≈ 2.3           | Medium signal         |
| "quantum"  | 50                 | ≈ 5.3           | Strong signal         |
| "xylophone"| 2                  | ≈ 8.5           | Very strong signal    |

### Key properties

- **Corpus-level** metric (not per-query, not per-doc).
- Precomputed at indexing time.
- Updates **incrementally** as docs are added/deleted.
- Why log: dampens the influence of ultra-rare terms so a term appearing in 1 vs 2 docs doesn't behave drastically differently.
- Why `N/DF` (not `DF/N`): puts rare terms at the top. Flipping is what makes "Inverse" in the name.

### Common confusion

**DF** is the raw count of docs containing the term.
**IDF** is `log(N / DF)` — what we actually use in scoring.

Don't confuse the two.

---

## 4. TF-IDF

The simplest combination:

```
TF-IDF(term, doc) = TF(term, doc) × IDF(term)

score(query, doc) = Σ  TF(t, doc) × IDF(t)    for each query term t
```

### Problem with plain TF-IDF

TF grows **linearly**. A term appearing 10× contributes 10×; appearing 100× contributes 100×.

In practice, the marginal value of the 100th occurrence is tiny. BM25 fixes this.

---

## 5. BM25 (Best Matching 25)

BM25 = IDF (shared with TF-IDF) + two improvements on the TF side.

### Improvement 1: TF saturation (diminishing returns)

```
TF_bm25 = (tf × (k1 + 1)) / (tf + k1)
```

With `k1 = 1.5` (typical):

| Raw tf | Plain TF | BM25 TF |
|--------|----------|---------|
| 1      | 1        | 1.0     |
| 2      | 2        | 1.43    |
| 5      | 5        | 2.12    |
| 10     | 10       | 2.39    |
| 100    | 100      | 2.48    |

The curve saturates. The 100th occurrence adds almost nothing.

### Improvement 2: Document length normalization (tunable)

```
length_factor = 1 - b + b × (dl / avgdl)
```

- `dl` = this doc's length
- `avgdl` = average doc length in the corpus
- `b` = tuning knob (typically **0.75**)
  - `b = 0` → ignore length entirely
  - `b = 1` → fully normalize (like dividing TF by doc length)
  - `b = 0.75` → balanced default

Longer-than-average doc → denominator grows → score decreases.
Shorter-than-average doc → denominator shrinks → score boosted.

### Full BM25 formula

```
BM25(term, doc) = IDF(term) × [ tf × (k1 + 1) ]
                              ─────────────────────────────────────
                              [ tf + k1 × (1 - b + b × (dl / avgdl)) ]

score(query, doc) = Σ  BM25(t, doc)    for each query term t
```

### Default constants

| Parameter | Typical value | Controls                       |
|-----------|---------------|--------------------------------|
| `k1`      | 1.2 – 2.0 (often 1.5) | How fast TF saturates   |
| `b`       | 0.75          | How much doc length matters    |

### Worked example

Query: `"quantum learning"`
- IDF(quantum) = 5.3, IDF(learning) = 2.3
- k1 = 1.5, b = 0.75, avgdl = 200

**Doc A** (150 words, quantum×3, learning×1):
```
length_factor = 1 - 0.75 + 0.75 × (150/200) = 0.8125

quantum:  5.3 × (3 × 2.5) / (3 + 1.5 × 0.8125) = 9.42
learning: 2.3 × (1 × 2.5) / (1 + 1.5 × 0.8125) = 2.59

BM25(A) = 12.01
```

**Doc B** (150 words, quantum×0, learning×10):
```
learning: 2.3 × (10 × 2.5) / (10 + 1.5 × 0.8125) = 5.13

BM25(B) = 5.13
```

**Doc A wins**, because the rare informative term "quantum" dominates and "learning" has saturated.

Under plain TF-IDF (without saturation), Doc B would have won — which is the wrong answer.

---

## 6. Indexing-Time vs Query-Time: What Happens Where

BM25 is fast because expensive work is **amortized into indexing**. Query time is just lookups + arithmetic.

| Quantity              | Level           | When computed       | Stored where                     |
|-----------------------|------------------|---------------------|----------------------------------|
| `TF(t, doc)`          | Per-(term, doc)  | Indexing time       | Inverted index / sparse vector   |
| `doc_length`          | Per-doc          | Indexing time       | Doc metadata                     |
| `avg_doc_length`      | Corpus-level     | Indexing (updated)  | Corpus statistics                |
| `DF(t)`               | Per-term         | Indexing (updated)  | Inverted index / postings        |
| `IDF(t)`              | Per-term         | Derived from DF, N  | Derived or stored                |
| `BM25(query, doc)`    | Per-(query, doc) | **Query time**      | Not stored — computed fresh      |

---

## 7. Stop Words

- Words like "the", "is", "a", "of" — appear in nearly every document.
- `IDF ≈ 0` for them → contribute nothing to BM25 score anyway.
- Still removed during tokenization as an **optimization** (smaller vocab, faster dot products, less noise in TF variants).
- Sparse retrievers remove them.
- Dense retrievers (transformer embeddings) do **not** — context-aware attention handles them naturally.

---

## 8. How TF-IDF and BM25 Relate

- Both use **IDF** (shared concept of term rarity).
- They differ on the **TF side**:
  - TF-IDF: raw TF (or simple normalized).
  - BM25: saturated TF + tunable length normalization.
- BM25 is a **replacement** for TF-IDF, not a layer on top of it.
- You don't compute TF-IDF then compute BM25 — BM25 is its own complete scoring formula.

---

## 9. End-to-End Flow in This Project

Everything connects to [src/embed.py:107](../src/embed.py#L107), [src/qdrant_utils.py](../src/qdrant_utils.py), and [src/rag.py](../src/rag.py).

### A. Indexing (when a file is uploaded)

**Entry point:** `POST /upload_files/` in [src/api/routes.py:120](../src/api/routes.py#L120)
or file upload in [frontend/app.py](../frontend/app.py).

1. File uploaded to MinIO.
2. Parsed (PyMuPDF) → plain text.
3. Text split into parent chunks (~2000 chars) and child chunks (~400 chars) via [src/chunker.py:77](../src/chunker.py#L77).
4. **Child chunks passed to `SparseEmbedder`** ([src/embed.py:107](../src/embed.py#L107)):
   - Uses FastEmbed's `Qdrant/bm25` model.
   - Tokenizes → lowercases → removes stop words → maps tokens to vocabulary indices.
   - Produces a `SparseEmbedding(indices, values)` per chunk, where values encode the **saturated TF component** of BM25 (per-chunk).
5. Child chunks upserted to Qdrant with both dense + sparse vectors ([src/qdrant_utils.py:144](../src/qdrant_utils.py#L144)):
   - `sparse_modifier="idf"` tells Qdrant to maintain corpus-wide IDF statistics.
   - Qdrant updates DF counts as each new chunk is added.
6. Parent chunks stored in Postgres for later retrieval by `parent_id`.

### B. Query (when a user asks a question)

**Entry point:** `on_message` in [frontend/app.py](../frontend/app.py)
or `POST /generate_response` in [src/api/routes.py](../src/api/routes.py).

1. Query rewritten by LLM ([src/rag_utils.py:122](../src/rag_utils.py#L122)).
2. Semantic cache checked ([src/rag.py:183](../src/rag.py#L183)); on hit, skip retrieval.
3. **Query embedded into sparse vector** ([src/rag.py:202](../src/rag.py#L202)):
   - Same tokenization pipeline as indexing: lowercase → tokenize → drop stop words → map to vocab indices.
   - Query-side TF weights are typically uniform (≈ 1 per term) — no saturation needed for short queries.
   - Output: `SparseEmbedding(indices, values)` for the query.
4. **Qdrant computes BM25 via sparse dot product** ([src/qdrant_utils.py:324](../src/qdrant_utils.py#L324)):
   ```
   BM25(query, doc) = Σ  query_value[i] × doc_value[i] × IDF[i]
                      for each term i present in BOTH
   ```
   - Docs with zero term overlap are skipped (inverted-index style).
   - Top-50 sparse hits returned.
5. In parallel, dense retrieval also returns top-50.
6. **RRF fusion** combines dense + sparse rankings into one hybrid list.
7. Parent chunks fetched from Postgres, reranked (cross-encoder), passed to LLM for generation.

### C. Why Qdrant's design matters

Traditional BM25 (Elasticsearch, Solr) uses specialized inverted-index algorithms.

Qdrant expresses BM25 as a **sparse dot product**, which means:
- Same vector-search infrastructure handles both dense and sparse retrieval.
- Hybrid fusion (RRF) is natural — both legs output ranked lists.
- No separate sparse index service needed.

This is why `sparse_modifier="idf"` exists in the Qdrant config — it tells Qdrant to treat the sparse values as BM25 TF components and apply IDF weighting at query time.

---

## 10. Quick Reference Card

**Formulas:**
```
IDF(t)     = log(N / DF(t))
TF_bm25    = tf × (k1 + 1) / (tf + k1 × (1 - b + b × dl/avgdl))
BM25 score = Σ  IDF(t) × TF_bm25(t, doc)    over query terms
```

**Defaults:** `k1 = 1.5`, `b = 0.75`

**Knobs:**
- `k1` ↑ → TF saturates slower → repeated terms matter more.
- `b` ↑ → length penalty stronger.
- `b = 0` → length ignored.

**What's precomputed (indexing):**
- Doc TFs (as sparse-vector values)
- Doc lengths, avg doc length
- DF per term → IDF derivable

**What's computed at query time:**
- Query tokenization + sparse vector
- BM25 score (weighted sparse dot product)
- Top-k ranking

**In this project:**
- Library: FastEmbed `Qdrant/bm25` (sparse embedder)
- Storage + scoring: Qdrant with `sparse_modifier="idf"`
- Indexed: child chunks (~400 chars)
- Combined with: dense retrieval via RRF fusion

---

## 11. Interview-Ready Talking Points

- "Hybrid retrieval combines BM25 (sparse) and dense embeddings because they process language differently — BM25 captures exact lexical matches and rare-term signal, while dense captures paraphrase and semantic similarity."
- "BM25 improves on TF-IDF by saturating term frequency (so repeated terms have diminishing returns) and adding tunable length normalization."
- "We express BM25 as a sparse dot product so Qdrant can use the same vector-search infrastructure for both sparse and dense retrieval, which makes RRF fusion natural."
- "IDF is maintained corpus-wide by Qdrant and updates incrementally as docs are added — we never compute it manually in application code."
