# Parent-Child Chunking (Small-to-Big Pattern) — Notes

Decouples retrieval granularity from generation granularity. Embed small chunks for sharp retrieval; pass large chunks to the LLM for rich context.

---

## 1. The Fundamental Tension

Every chunk-size choice is a tradeoff between two opposing needs:

| Chunk size                | Retrieval                       | Generation                     |
|---------------------------|---------------------------------|--------------------------------|
| Very small (~100 chars)   | Sharp embedding, precise match  | Fragmented context, weak answers |
| Medium (~400 chars)       | Decent, focused                 | Adequate but limited           |
| Large (~2000 chars)       | Diluted embedding, poor match   | Rich context, good answers     |

**You can't optimize both with a single chunk size.** Retrieval wants small; generation wants large.

---

## 2. The Solution: Two Chunk Sizes

Decouple the two concerns:

```
Document
   ↓
Split into PARENTS  (~2000 chars)         ← stored for generation
   ↓
Split each parent into CHILDREN (~400 chars)  ← embedded for retrieval
   ↓
Children link to parents via parent_id
```

**At indexing time:**
- Embed children → store in Qdrant with `parent_id` metadata.
- Store parents (full text) in Postgres, keyed by ID.

**At query time:**
- Search Qdrant → top-K children (precise match).
- Look up `parent_id` → fetch parents from Postgres.
- Pass parents to reranker, then to LLM.

**Result:** sharp retrieval from children, rich context from parents.

---

## 3. Why This Works

### Children avoid dilution
~400 chars ≈ 80 tokens — well within the dense-embedding sweet spot. Embeddings stay focused and discriminative.

### Children give localization
Even ignoring dilution, smaller chunks tell you *which part* of a doc matches, not just "this whole doc seems relevant." Useful for diagnostics, highlighting, debugging.

### Parents give context
The LLM gets ~2000 chars of surrounding context — enough to answer questions that need framing, lead-up, or follow-through, not just the matched fragment.

### Reranker sees what the LLM sees
Cross-encoder reranks **parents**, not children. So the relevance score is over the exact text the LLM will consume. No mismatch between "what was scored relevant" and "what gets used."

---

## 4. Concrete Example

Document: 6000-char chapter on AWS deployment.

**Parents (2000 chars, 250 overlap):**
```
Parent 0: chars 0–2000      (Lambda intro)
Parent 1: chars 1750–3750   (Lambda packaging + deployment)
Parent 2: chars 3500–5500   (Lambda monitoring + best practices)
Parent 3: chars 5250–6000   (closing)
```

**Children of Parent 1 (400 chars, 100 overlap):**
```
Child 1.0: chars 1750–2150
Child 1.1: chars 2050–2450
Child 1.2: chars 2350–2750
... etc
```

Each child carries `{parent_id: 1, source: "...", child_id: ...}`.

**Query:** *"How does Lambda package dependencies?"*
1. Query embedded → Qdrant returns Child 1.0 (sharp match).
2. `parent_id=1` → fetch Parent 1 from Postgres.
3. Cross-encoder reranks parents.
4. Parent 1 (full passage) → LLM.

LLM gets the **whole Lambda packaging passage**, not just one isolated sentence.

---

## 5. Overlaps

Both parents and children use overlapping windows:
- Parents: 2000 / 250 overlap (12.5%)
- Children: 400 / 100 overlap (25%)

**Why:** content at chunk boundaries would otherwise be split awkwardly. Overlap means a sentence near a boundary appears (mostly intact) in both adjacent chunks, so retrieval can't completely miss it.

**Tradeoff:** more overlap = redundant storage + slight compute, but better recall on boundary-spanning content.

---

## 6. Neighbor Expansion (third level)

Even after retrieving parents, sometimes the answer spans **multiple consecutive parents**.

[src/rag.py:224](../src/rag.py#L224) (`async_retrieve_parent_neighbors`) — for each retrieved parent, optionally fetch immediate neighbors (`parent_id ± 1` from the same source). Controlled by `GET_NEIGHBORS=True`.

Useful when:
- The relevant info sits at a parent boundary.
- The question needs context from before/after the match.

Tradeoff: more LLM tokens = higher cost + potential dilution if neighbors are off-topic.

---

## 7. Edge Cases

LangChain's `RecursiveCharacterTextSplitter` handles short docs gracefully:

| Doc size                  | Result                                        |
|---------------------------|-----------------------------------------------|
| < child_chunk_size (400)  | 1 parent + 1 child (same text, stored twice). Wasteful but works. |
| < parent_chunk_size (2000) | 1 parent + several children. Normal.         |
| > parent_chunk_size       | Multiple parents + multiple children per parent. Normal. |

No special-casing needed — splitting is "as needed," not forced. The splitter only splits when text exceeds `chunk_size`.

Minor inefficiency: short docs duplicate text across Qdrant and Postgres. Cleanliness optimization, not a bug.

---

## 8. In This Project

[src/chunker.py:77](../src/chunker.py#L77) — `parent_child_splitter`:
```python
def parent_child_splitter(self, texts, base_metadata):
    parents, children = [], []
    for source, text in texts:
        parent_chunks = self.split_text(text, metadata)        # large
        child_chunks = self.split_children(parent_chunks)      # small, with parent_id
        parents.extend(parent_chunks)
        children.extend(child_chunks)
    return parents, children
```

**Splitter:** `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", "."]`. Tries paragraph boundaries first, then sentences, then periods, falling back to character splits only if necessary. Gentler than fixed-size splits.

**Storage:**
| Where    | What                              | Used for                          |
|----------|-----------------------------------|-----------------------------------|
| Qdrant   | Children (vectors + metadata)     | Hybrid retrieval (dense + sparse) |
| Postgres | Parents (full text)               | Fetched after retrieval, reranked, passed to LLM |
| MinIO    | Original raw file                 | Source of truth for re-indexing   |

**Config** ([src/config.py](../src/config.py)):
```
PARENT_CHUNK_SIZE     = 2000
PARENT_CHUNK_OVERLAP  = 250
CHILD_CHUNK_SIZE      = 400
CHILD_CHUNK_OVERLAP   = 100
GET_NEIGHBORS         = True
```

---

## 9. Variants of Small-to-Big

The same insight shows up in multiple forms:

- **Parent-child** (this project): two-level. Embed small, retrieve, expand to big.
- **Auto-merging retrieval (LlamaIndex):** if multiple retrieved children share a parent, auto-merge into the parent.
- **Hierarchical retrieval (3+ levels):** section → paragraph → sentence. Embed at finest level, expand up multiple levels.
- **Sentence-window retrieval:** embed individual sentences, return sentence + N surrounding sentences.

All share the core idea: **retrieval and generation have different ideal granularities; decouple them.**

---

## 10. Mental Model

> Retrieval wants small chunks (sharp embeddings, precise matches). Generation wants large chunks (rich context). The parent-child pattern decouples the two: embed and search children, but pass parents to the LLM. Children point to parents via `parent_id`. The reranker scores parents (since that's what the LLM sees). Optional neighbor expansion fetches adjacent parents for boundary-spanning context.

---

## 11. Quick Reference

**Two splits, two purposes:**

| Chunk type | Size       | Stored where | Purpose                       |
|------------|------------|--------------|-------------------------------|
| Parent     | ~2000 chars | Postgres     | Generation context, reranker input |
| Child      | ~400 chars  | Qdrant       | Embedding & retrieval          |

**Why each size:**
- Children: ~80 tokens → embedding sweet spot, no dilution.
- Parents: rich enough for the LLM to answer well.

**Pipeline order:**
```
embed children → search children → fetch parents (via parent_id)
              → optionally expand to neighbors
              → rerank parents (cross-encoder)
              → top-N parents → LLM
```

**Overlaps:** parents 12.5%, children 25%. Helps boundary-spanning content.

**Edge cases:** short docs gracefully produce 1 parent + 1 child via the recursive splitter.
