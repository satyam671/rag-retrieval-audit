# rag-retrieval-audit

A standalone Python tool that audits the retrieval layer of a RAG pipeline independently of the LLM.

Most RAG evaluation tools measure end-to-end answer quality. This one asks an earlier question: are the right chunks actually being retrieved? End-to-end metrics are lagging indicators. By the time generation quality degrades, retrieval has usually been failing silently for weeks.

This audit checks three failure modes directly:

* **Chunk relevance** — are the retrieved chunks actually relevant to the query, and do the expected chunks appear in the top-K?
* **Embedding drift** — has the cosine similarity distribution shifted compared to a previous baseline? (Uses a two-sample KS test.)
* **Context window efficiency** — what fraction of the retrieved tokens appear in the LLM's answer?

\---

## Repository Structure

```
rag-retrieval-audit/
├── audit/
│   ├── \_\_init\_\_.py           # Package exports
│   ├── rag\_audit.py          # Main audit logic — all three checks
│   └── config.py             # All thresholds and model settings
├── examples/
│   ├── golden\_queries.json   # Sample golden set (10 queries)
│   └── run\_audit.py          # End-to-end demo — runs without an existing collection
├── tests/
│   └── test\_audit.py         # Unit tests for all scoring functions
├── requirements.txt
└── README.md
```

\---

## Requirements

* Python 3.10 or higher
* ChromaDB (persistent client)
* The embedding model used here must match the one used to build your collection

\---

## Setup

**1. Clone the repo**

```bash
git clone https://github.com/satyam671/rag-retrieval-audit.git
cd rag-retrieval-audit
```

**2. Create a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\\Scripts\\activate           # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

The first `sentence-transformers` call will download the `all-MiniLM-L6-v2` model (\~80 MB). This only happens once and is cached locally.

\---

## Quick Start: Run the Demo

The demo builds a small in-memory ChromaDB collection from sample data and runs the full audit. No existing collection required.

```bash
python -m examples.run\_audit
```

Expected output:

```
\[audit] Loading embedding model: all-MiniLM-L6-v2
\[audit] Connecting to ChromaDB at: /tmp/.../chroma
\[audit] Loading golden query set: examples/golden\_queries.json
\[audit] Running audit on 10 queries...
\[audit] Processed 10/10 queries...
\[audit] Running drift detection...
\[audit] Report written to: /tmp/.../rag\_audit\_report.json
\[audit] Baseline saved to: /tmp/.../rag\_audit\_report\_baseline.json

═══════════════════════════════════════════════════════
  RAG RETRIEVAL AUDIT  —  PASSED
═══════════════════════════════════════════════════════
  Timestamp        : 2025-01-15T10:32:44.123456+00:00
  Queries audited  : 10
  Flagged          : 0  (0.0%)
  Mean similarity  : 0.8412
───────────────────────────────────────────────────────
  \[i] No baseline file found. This run will be saved as the new baseline.
───────────────────────────────────────────────────────
  No queries flagged.

  Full report: rag\_audit\_report.json
═══════════════════════════════════════════════════════
```

\---

## Auditing Your Own Collection

### Step 1: Configure the audit

Edit `audit/config.py` to match your pipeline:

```python
EMBEDDING\_MODEL = "all-MiniLM-L6-v2"   # must match the model used to build your collection
TOP\_K           = 5                     # match your production top-K value
```

### Step 2: Build your golden query set

Create a JSON file with queries you know the correct answers for. Each entry needs at minimum a `query` string and a list of `expected\_chunk\_ids` — the chunk IDs from your collection that should appear in the top-K results for that query.

```json
\[
  {
    "query": "What is the refund policy for digital products?",
    "expected\_chunk\_ids": \["faq\_chunk\_12", "faq\_chunk\_13"],
    "notes": "Customer FAQ — policy updated Q1 2024"
  }
]
```

**How to find your chunk IDs:**

```python
import chromadb
client     = chromadb.PersistentClient(path="./your\_chroma\_db")
collection = client.get\_collection("your\_collection")

# Query and inspect what comes back
results = collection.query(
    query\_texts=\["your test query"],
    n\_results=5,
    include=\["documents", "ids"]
)
print(results\["ids"])       # these are your chunk IDs
print(results\["documents"]) # inspect the content
```

**Recommended golden set size:** 50+ queries minimum for reliable KS drift detection. 100+ for heterogeneous corpora.

### Step 3: Run the audit via CLI

```bash
python -m audit.rag\_audit \\
  --golden    examples/golden\_queries.json \\
  --collection  your\_collection\_name \\
  --chroma-dir  ./path/to/your/chroma\_db \\
  --output    rag\_audit\_report.json
```

### Step 4: Run with drift detection (second run onward)

On the first run, a baseline file is saved automatically alongside the report. Pass it in on subsequent runs:

```bash
python -m audit.rag\_audit \\
  --golden      examples/golden\_queries.json \\
  --collection  your\_collection\_name \\
  --chroma-dir  ./path/to/your/chroma\_db \\
  --baseline    rag\_audit\_report\_baseline.json \\
  --output      rag\_audit\_report.json
```

### Step 5: Run with efficiency scoring (optional)

Provide a JSON file mapping query strings to LLM answers:

```json
{
  "What is the refund policy for digital products?": "Refunds are available within 14 days...",
  "How do I reset my API key?": "Go to Settings > API Keys and click Revoke..."
}
```

```bash
python -m audit.rag\_audit \\
  --golden      examples/golden\_queries.json \\
  --collection  your\_collection\_name \\
  --chroma-dir  ./path/to/your/chroma\_db \\
  --answers     answers.json \\
  --output      rag\_audit\_report.json
```

\---

## Reading the Report

The report is a structured JSON file. Key fields:

|Field|What it means|
|-|-|
|`audit\_passed`|`true` if flag rate ≤ 20% and no drift detected|
|`flag\_rate`|Fraction of queries that triggered a failure condition|
|`overall\_mean\_similarity`|Average cosine similarity across all retrieved chunks|
|`drift\_analysis.drift\_detected`|`true` if KS test p-value fell below threshold|
|`drift\_analysis.ks\_statistic`|Higher = larger distributional shift|
|`drift\_analysis.mean\_delta`|How much mean similarity changed vs. baseline|
|`query\_results\[i].relevance.expected\_chunk\_hit`|`false` = expected chunk wasn't in top-K|
|`query\_results\[i].efficiency.efficiency\_score`|Fraction of retrieved tokens that appeared in the answer|

\---

## Interpreting Signals

|Signal|What it means|Recommended action|
|-|-|-|
|`flag\_rate > 0.20`|1 in 5 queries retrieves wrong or low-quality chunks|Review chunking strategy and top-K value|
|`drift\_detected = true`|Similarity distribution has shifted vs. baseline|Re-index corpus; consider upgrading the embedding model|
|`mean\_delta < -0.05`|Mean similarity declined >5 points vs. baseline|Prioritise re-indexing recently updated documents|
|`expected\_chunk\_hit = false`|Expected chunk wasn't in top-K|Check chunk boundaries for that document section|
|`efficiency\_score < 0.40`|>60% of context window is noise|Reduce top-K or tighten relevance threshold|
|`ks\_statistic > 0.20`|Strong distributional shift|Treat as re-index trigger regardless of p-value|

\---

## Running the Tests

```bash
python -m pytest tests/ -v
```

All tests run without an external ChromaDB instance. Expected output:

```
tests/test\_audit.py::TestCosineSim::test\_identical\_vectors\_return\_one PASSED
tests/test\_audit.py::TestCosineSim::test\_orthogonal\_vectors\_return\_zero PASSED
...
tests/test\_audit.py::TestEdgeCases::test\_score\_efficiency\_no\_retrieved\_docs PASSED

23 passed in 1.42s
```

\---

## Using a Different Vector Store

The vector store interface is isolated to two functions in `audit/rag\_audit.py`:

* `get\_collection(persist\_dir, collection\_name)` — returns a collection handle
* `retrieve\_chunks(query\_embedding, collection, top\_k)` — returns a dict with `ids`, `documents`, `embeddings`

Replace those two functions with your store's equivalent. Everything else (relevance scoring, drift detection, efficiency scoring, reporting) is store-agnostic.

\---

## Recommended Schedule

Run this audit weekly in production. Save each run's baseline. The delta between runs is more informative than any single run in isolation.

A practical setup: run the audit as part of your CI/CD pipeline or as a scheduled job. Fail the pipeline if `audit\_passed = false`.

\---

## Building Your Golden Set: Practical Notes

This is the step most teams skip or rush, and it's the most important one.

Start with your application logs. Pull the top 50-100 queries by frequency. For each one, run `collection.query()` manually, inspect the results, and note the chunk IDs that should be in the top-K. Save those to your golden set JSON.

Update the golden set when your corpus undergoes major structural changes (new document categories, large-scale re-chunking). Don't update it continuously — it's a stable reference, not a live dataset.

If your corpus spans multiple domains (billing docs, API docs, legal docs), build one golden set per domain. A single distribution across a mixed corpus can mask domain-specific degradation in the drift analysis.

\---

## License

MIT

