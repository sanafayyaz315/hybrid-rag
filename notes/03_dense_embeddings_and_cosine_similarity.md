# Dense Embeddings and Cosine Similarity — Notes

The semantic half of hybrid retrieval. How text becomes a fixed-size vector that encodes meaning, and how we compare two of those vectors.

---

## 1. What a Dense Embedding Is

A **dense embedding** is a fixed-length vector of real numbers that represents the **meaning of a whole piece of text** (a sentence, a chunk, a paragraph).

```
"I love dogs"         → [0.12, -0.34, 0.88, ..., 0.05]   (384 numbers)
"Puppies are great"   → [0.11, -0.31, 0.91, ..., 0.08]   (384 numbers)
"Quantum physics"     → [-0.45, 0.72, -0.13, ..., 0.92]  (384 numbers)
```

Two key properties:

1. **Fixed length** regardless of input length (e.g., 384-d for `all-MiniLM-L6-v2`).
2. **Semantic geometry** — similar meaning → vectors close in space.

Unlike sparse (BM25) vectors which encode *which words* are present, dense embeddings encode *meaning* — so paraphrases (different words, same meaning) still land near each other.

---

## 2. How a Dense Embedding Is Created

Dense embeddings are **sentence-level** representations built by **pooling token-level representations**.

### Full pipeline

```
"I love cute baby dogs"
       ↓
["I", "love", "cute", "baby", "dogs"]              (tokenize)
       ↓
[28, 782, 5203, 911, 3452]                         (token IDs)
       ↓
5 vectors of size d (static, lookup table)         (initial embedding)
       ↓  transformer layers apply self-attention
5 vectors of size d (contextualized)               (semantic enrichment)
       ↓  pooling (mean or max)
1 vector of size d                                 (sentence-level embedding)
       ↓  L2 normalize
1 unit vector of size d                            (final embedding)
```

### Step-by-step

**1. Tokenize → token IDs.** Text is split into subword tokens, each mapped to an integer ID from the model's vocabulary.

**2. Initial token embedding (lookup, not attention).** Each token ID indexes into a static embedding table → a d-dim vector per token. Still *context-free* ("bank" has the same vector everywhere).

**3. Transformer layers apply self-attention.** Each token's vector is updated based on all the other tokens in the sentence. After this, "bank" in "river bank" vs "money bank" has different vectors.

- **Self-attention = semantic contextualization.** This is what makes dense embeddings *semantic* rather than surface-level.
- The shape stays `N × d` through every layer. Attention enriches each row; it doesn't change dimensionality.

**4. Pool across tokens to produce one sentence vector.** See next section — this is the crucial step.

**5. Normalize to unit length.** So cosine similarity becomes a clean dot product.

---

## 3. Pooling — The Shape-Collapsing Step

After the transformer, you have a matrix:

```
                    feature_0   feature_1   feature_2   ...   feature_d-1
        token_0  [    a_0          a_1         a_2      ...       a_{d-1}   ]
        token_1  [    b_0          b_1         b_2      ...       b_{d-1}   ]
        token_2  [    c_0          c_1         c_2      ...       c_{d-1}   ]
        token_3  [    d_0          d_1         d_2      ...       d_{d-1}   ]
        token_4  [    e_0          e_1         e_2      ...       e_{d-1}   ]

                                  Shape: N × d
                                  (rows = tokens, columns = features)
```

### Mean pooling collapses ACROSS ROWS (tokens), preserving columns (features)

For **each feature column**, average the values across **all token rows**.

```
sentence_vec[0]   = mean(a_0, b_0, c_0, d_0, e_0)      ← avg of feature_0 across all tokens
sentence_vec[1]   = mean(a_1, b_1, c_1, d_1, e_1)      ← avg of feature_1 across all tokens
...
sentence_vec[d-1] = mean(a_{d-1}, b_{d-1}, ..., e_{d-1})

Output shape: d                                        (feature dimension preserved)
```

NumPy form:
```python
sentence_vec = token_matrix.mean(axis=0)   # axis=0 → collapse rows
# input:  shape (N, d)
# output: shape (d,)
```

### Why this direction

- Pooling across **rows (tokens)** → output shape = `d` → fixed regardless of N ✅
- Pooling across **columns (features)** → output shape = `N` → variable per input ❌ (and would destroy the semantic coordinate system)

**The whole point:** an arbitrary number of tokens gets flattened into one fixed-size vector, so any length of text ends up in the same `d`-dim vector space where comparisons are possible.

### Worked mini-example (d = 4, N = 5)

Matrix (5 × 4):

```
"I"     [ 0.1   0.3  -0.2   0.5 ]
"love"  [ 0.4  -0.1   0.2   0.7 ]
"cute"  [ 0.6   0.5   0.3  -0.2 ]
"baby"  [ 0.2   0.8  -0.1   0.3 ]
"dogs"  [ 0.5   0.2   0.6   0.1 ]
```

Mean pool (down each column):
```
dim_0: (0.1 + 0.4 + 0.6 + 0.2 + 0.5) / 5 = 0.36
dim_1: (0.3 - 0.1 + 0.5 + 0.8 + 0.2) / 5 = 0.34
dim_2: (-0.2 + 0.2 + 0.3 - 0.1 + 0.6) / 5 = 0.16
dim_3: (0.5 + 0.7 - 0.2 + 0.3 + 0.1) / 5 = 0.28

sentence_vec = [0.36, 0.34, 0.16, 0.28]              (shape: 4)
```

Normalize:
```
magnitude = √(0.36² + 0.34² + 0.16² + 0.28²) ≈ 0.591
final = [0.609, 0.575, 0.271, 0.474]                 (||v|| = 1)
```

This is the dense embedding.

### Pooling variants

- **Mean pooling** — default in `all-MiniLM-L6-v2`. Simple, robust.
- **CLS pooling** — BERT-style: prepend a `[CLS]` token, use only its final-layer vector. The model is trained so `[CLS]` absorbs sentence meaning.
- **Max pooling** — take the max of each column across tokens. Rare in sentence encoders.
- **Attention pooling** — learned weighted average.

---

## 4. Dense Embeddings Are Semantic — Why That Matters

Because self-attention contextualizes every token before pooling, the final vector captures meaning, not just surface words.

Consequences:

- **Paraphrases land nearby:** "I love dogs" ≈ "Puppies are great"
- **Exact keyword match not required:** a query about "cars" can retrieve a chunk about "automobiles"
- **Polysemy is handled:** "apple" (fruit) and "Apple" (company) get different vectors in context

This is the complement to BM25's lexical matching — and why hybrid retrieval (RRF-fusing both) outperforms either alone.

---

## 5. Dilution — The Main Weakness

Mean pooling is an **average**. The more tokens you average, the more the final vector drifts toward a generic "center of mass" and loses the sharpness of any individual token.

**Intuition:** one distinctive informative token (e.g., "quantum") dominates when averaged with 4 others. When averaged with 499 others, its contribution is drowned out.

**Example:**
- Embed *"Quantum mechanics is the study of atoms."* → strongly aligned with quantum-physics direction.
- Embed *"Quantum mechanics is the study of atoms. The cafeteria serves lunch at noon. The company was founded in 1995. Trees release oxygen."* → same "quantum" info is still in the average, but now mixed with three unrelated topics. Query *"what is quantum mechanics"* scores much lower against this chunk despite identical relevant content.

**Two effects compound:**
1. Mathematical dilution (signal / N drops as N grows).
2. Topic mixing (averaging unrelated content produces a muddled vector near none of the topics).

---

## 6. Token Limit — The Hard Cap

Beyond dilution, embedding models have a **max sequence length**:
- `all-MiniLM-L6-v2`: 512 tokens (config: `MAX_SEQ_LENGTH_EMBEDDING`).
- Anything past the limit is **truncated silently**.

A 5000-word doc fed to this model → only the first ~380 words are embedded. The rest is dropped.

---

## 7. Why We Chunk — The Link to Dilution

Chunking is the direct fix to both dilution and truncation.

**Sweet spot** for dense embeddings: ~100–500 tokens per chunk.
- Too small (< 50 tokens) → fragments lose local context.
- Too large (> 1000 tokens) → dilution wins, retrieval quality drops.
- Over the token limit → truncation, data loss.

**In this project** ([src/chunker.py:77](../src/chunker.py#L77)):
- **Child chunks (~400 chars ≈ 80 tokens)** — the unit that gets embedded. Small enough to stay sharp.
- **Parent chunks (~2000 chars)** — stored in Postgres, **NOT embedded**. Used to give the LLM richer context at generation time.

This is the **small-to-big / parent-child pattern**:
1. Embed small → precise retrieval (avoids dilution).
2. Retrieve small → look up parent chunk → pass parent to LLM (gives wider context).

Embedding at parent granularity would degrade retrieval (too diluted). Embedding at child granularity alone would give the LLM fragmented context. Doing both avoids both failure modes.

---

## 8. Cosine Similarity

Given two vectors `A` and `B`:

```
cos_sim(A, B) = (A · B) / (||A|| × ||B||)
```

- `A · B` = dot product = Σ A_i × B_i
- `||A||` = magnitude = √(Σ A_i²)

**Range:**
| Value | Geometric meaning       | Semantic meaning        |
|-------|-------------------------|-------------------------|
| +1    | Same direction (0° angle)| Identical meaning       |
| 0     | Orthogonal (90° angle)  | Unrelated               |
| -1    | Opposite (180° angle)   | "Opposite" meaning (rare)|

It measures **direction**, not **magnitude** — two vectors pointing the same way are maximally similar regardless of length.

### Why cosine, not Euclidean

Embedding magnitudes vary for uninteresting reasons (length effects, frequency effects). What matters is **direction** in semantic space. Cosine is magnitude-invariant; Euclidean is not.

### The normalization shortcut

If both vectors are pre-normalized to unit length (`||A|| = ||B|| = 1`):

```
cos_sim(A, B) = A · B
```

The denominator becomes 1. Cosine similarity collapses to a plain dot product — much faster to compute.

FastEmbed normalizes its output, which lets Qdrant use optimized dot-product kernels.

### Worked example (d = 3, normalized)

Query: "cute puppy" → `q = [0.8, 0.5, 0.2]`

| Doc | Vector             | Meaning             | cos = q · d                              |
|-----|--------------------|---------------------|------------------------------------------|
| D1  | [0.7, 0.6, 0.3]    | "adorable dog"      | 0.56 + 0.30 + 0.06 = **0.92**            |
| D2  | [-0.5, 0.2, 0.8]   | "quantum mechanics" | -0.40 + 0.10 + 0.16 = **-0.14**          |
| D3  | [0.9, 0.4, 0.1]    | "small baby animal" | 0.72 + 0.20 + 0.02 = **0.94**            |

Ranking: **D3 > D1 > D2**. Semantically related docs score high; unrelated topic scores near zero.

Real embeddings are 384-d or 768-d, but the math is identical — just longer dot products.

### Typical score ranges (for `all-MiniLM-L6-v2`)

- Same or near-identical text: 0.9+
- Topically relevant: 0.5–0.8
- Loosely related: 0.2–0.5
- Unrelated: near 0
- Negatively aligned: negative (uncommon)

Exact thresholds depend on the model — always calibrate to your own data.

---

## 9. Bi-Encoder Architecture (What Your Dense Model Is)

Query and doc are encoded **separately** by the same model:

```
query  → model → q_vector                  (at query time)
doc_1  → model → d1_vector                 (PRECOMPUTED at indexing time)
doc_2  → model → d2_vector                 (PRECOMPUTED)
...
score  = cos(q_vector, d_i_vector)         (fast dot product)
```

**Why it scales:**
- Doc vectors are computed **once** at indexing and stored in Qdrant.
- At query time, only the query is embedded.
- Similarity becomes a sub-linear ANN (HNSW) search — millions of docs searchable in ms.

**The limitation:**
- Query and doc never "see" each other during encoding. The model produces generic vectors hoping relevant pairs land near each other.
- No fine-grained interaction → some precision is lost.

This limitation motivates the **cross-encoder reranker** (separate note) — processes query+doc *together*, much better precision, but too slow to run on every doc → only reruns on top-k from the bi-encoder.

---

## 10. In This Project

**Model:** `sentence-transformers/all-MiniLM-L6-v2` via FastEmbed

**Implementation:** [src/embed.py:16](../src/embed.py#L16) — `DenseEmbedder` class.
- 384 dimensions
- Trained with contrastive loss on ~1B sentence pairs
- CPU-friendly (~80 MB)
- Output is L2-normalized

**Two modes** (most modern embedders differentiate):
```python
# Documents at indexing time (src/rag.py, ingestion path)
dense_embedder.embed(text=chunks, doc_type="documents")

# Queries at query time (src/rag.py:201)
dense_embedder.embed(text=query, doc_type="query")
```
Query vs doc prompts are slightly different so that a question and its answer passage (lexically dissimilar) still land near each other.

**Storage in Qdrant** ([src/qdrant_utils.py](../src/qdrant_utils.py)):
- Vector name: `dense`
- Distance: `Cosine`
- Stored per child chunk (~400 chars)

**Query-time search** ([src/qdrant_utils.py:324](../src/qdrant_utils.py#L324)):
```python
Prefetch(query=dense_query_vector, using="dense", limit=50)
```
Qdrant uses HNSW (approximate nearest neighbor) — sub-linear in corpus size, slight accuracy trade-off.

**Chunking parameters** ([src/chunker.py](../src/chunker.py), [src/config.py](../src/config.py)):
- Child chunks: 400 chars, 100 overlap — the unit that gets embedded.
- Parent chunks: 2000 chars, 250 overlap — retrieved after, not embedded.

---

## 11. Mental Model

> A dense embedding is a fixed-size vector that encodes meaning. It's built by tokenizing text, running tokens through transformer layers (self-attention → semantic context), then **pooling across the token axis** to collapse N token vectors into one d-dim sentence vector, then normalizing. Comparison uses **cosine similarity** (angle, not magnitude), which reduces to a dot product when vectors are unit-length. More tokens → more dilution, so we **chunk** before embedding.

---

## 12. Quick Reference

**Model:** `all-MiniLM-L6-v2`, d = 384, max 512 tokens

**Creation pipeline:**
```
tokenize → lookup → transformer (attention adds context) → pool across tokens → normalize
[N tokens]  [N × d]         [N × d]                        [d]            [d, ||=1]
```

**Pooling direction:**
- Collapse **rows** (tokens) ✅ → output shape `d`
- Preserve **columns** (features)

**Cosine similarity:**
```
cos_sim(A, B) = (A · B) / (||A|| × ||B||)
if normalized:  cos_sim(A, B) = A · B
```
Range: [-1, 1]. 1 = same direction (identical meaning). 0 = unrelated. -1 = opposite.

**Dilution rule of thumb:**
- Best chunk size: 100–500 tokens.
- Beyond ~1000 tokens: semantic signal averaged away.
- Beyond model max (512 for MiniLM): truncated.

**Sparse vs dense in one line:**
- Sparse (BM25) captures exact lexical matches and rare-term signal.
- Dense captures semantic similarity, paraphrase, polysemy.
