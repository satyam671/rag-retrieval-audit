# audit/rag_audit.py
#
# RAG Retrieval Quality Audit
# ===========================
# Checks:
#   1. Chunk Relevance   — are the retrieved chunks actually relevant?
#   2. Embedding Drift   — has retrieval quality shifted vs. a saved baseline?
#   3. Context Efficiency — what fraction of retrieved tokens are useful?
#
# Requires: sentence-transformers, chromadb, scipy, numpy
#
# To use a different vector store, replace get_collection() and
# retrieve_chunks() with your store's client calls. Everything else stays.

import json
import warnings
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from scipy import stats
from sentence_transformers import SentenceTransformer
import chromadb

from audit.config import (
    EMBEDDING_MODEL,
    TOP_K,
    RELEVANCE_THRESHOLD,
    DRIFT_P_THRESHOLD,
    EFFICIENCY_THRESHOLD,
    GOLDEN_SET_MIN_SIZE,
)


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------

def load_golden_set(path: str) -> list[dict]:
    """
    Load the golden query set from a JSON file.

    Expected format — a list of objects:
    [
      {
        "query": "What is the refund policy?",
        "expected_chunk_ids": ["doc_chunk_12", "doc_chunk_13"],
        "notes": "optional annotation"
      },
      ...
    ]

    expected_chunk_ids can be an empty list for negative-example queries
    (queries that should return no relevant result).
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Golden set not found: {path}")

    with open(path_obj, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("Golden set must be a non-empty JSON array.")

    if len(data) < GOLDEN_SET_MIN_SIZE:
        warnings.warn(
            f"Golden set has only {len(data)} queries. "
            f"KS drift test is unreliable below {GOLDEN_SET_MIN_SIZE}. "
            "Drift results should be treated as indicative only.",
            UserWarning,
            stacklevel=2,
        )

    return data


def load_answers(path: Optional[str]) -> dict:
    """
    Load optional LLM answers keyed by query string.
    Used for context window efficiency scoring.

    Format: { "query string": "answer string", ... }
    """
    if not path or not Path(path).exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# VECTOR STORE — ChromaDB
# ---------------------------------------------------------------------------

def get_collection(persist_dir: str, collection_name: str):
    """
    Connect to a persistent ChromaDB collection.
    Swap this function to connect to Pinecone, Weaviate, Qdrant, etc.
    """
    client = chromadb.PersistentClient(path=persist_dir)
    try:
        return client.get_collection(collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not open ChromaDB collection '{collection_name}' "
            f"at '{persist_dir}'. Did you run examples/run_audit.py --seed first?"
        ) from exc


def retrieve_chunks(
    query_embedding: np.ndarray,
    collection,
    top_k: int,
) -> dict:
    """
    Run a vector search against the ChromaDB collection.

    Returns a ChromaDB query result dict with keys:
        ids, documents, metadatas, distances, embeddings
    """
    return collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances", "embeddings"],
    )


# ---------------------------------------------------------------------------
# SCORING UTILITIES
# ---------------------------------------------------------------------------

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two vectors.

    We compute this explicitly from embeddings rather than converting
    ChromaDB's L2 distances, which avoids silent errors when the
    collection is configured with a non-cosine distance metric.
    """
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


# ---------------------------------------------------------------------------
# CHECK 1 — CHUNK RELEVANCE
# ---------------------------------------------------------------------------

def score_relevance(
    query_embedding: np.ndarray,
    chunk_embeddings: list[np.ndarray],
    expected_ids: list[str],
    retrieved_ids: list[str],
) -> dict:
    """
    Score the relevance of retrieved chunks against the query.

    Returns:
        similarity_scores      — cosine similarity for each chunk
        mean_similarity        — average across all retrieved chunks
        min_similarity         — worst chunk in the set
        expected_chunk_hit     — True if any expected chunk ID was retrieved
        below_threshold_count  — how many chunks fell below RELEVANCE_THRESHOLD
        retrieved_ids          — list of chunk IDs that were returned
    """
    if not chunk_embeddings:
        return {
            "similarity_scores": [],
            "mean_similarity": 0.0,
            "min_similarity": 0.0,
            "expected_chunk_hit": False,
            "below_threshold_count": 0,
            "retrieved_ids": [],
        }

    sims = [cosine_sim(query_embedding, ce) for ce in chunk_embeddings]
    hit  = bool(any(rid in expected_ids for rid in retrieved_ids)) if expected_ids else None

    return {
        "similarity_scores":     [round(s, 4) for s in sims],
        "mean_similarity":       round(float(np.mean(sims)), 4),
        "min_similarity":        round(float(np.min(sims)), 4),
        "expected_chunk_hit":    hit,
        "below_threshold_count": int(sum(1 for s in sims if s < RELEVANCE_THRESHOLD)),
        "retrieved_ids":         retrieved_ids,
    }


# ---------------------------------------------------------------------------
# CHECK 2 — EMBEDDING DRIFT
# ---------------------------------------------------------------------------

def detect_drift(
    current_sims: list[float],
    baseline_path: Optional[str],
) -> dict:
    """
    Compare the current similarity distribution against a saved baseline
    using the two-sample Kolmogorov-Smirnov test.

    A p-value below DRIFT_P_THRESHOLD means the distributions are
    statistically different — the embedding space has shifted.

    Returns a dict with:
        drift_detected   — boolean flag
        ks_statistic     — KS test statistic (0 to 1; higher = more different)
        p_value          — statistical significance
        mean_delta       — current mean minus baseline mean
        baseline_mean    — mean similarity from the baseline run
        current_mean     — mean similarity from this run
    """
    if not baseline_path or not Path(baseline_path).exists():
        return {
            "drift_detected": False,
            "ks_statistic": None,
            "p_value": None,
            "mean_delta": None,
            "baseline_mean": None,
            "current_mean": round(float(np.mean(current_sims)), 4),
            "baseline_timestamp": None,
            "note": (
                "No baseline file found. "
                "This run's similarity scores will be saved as the new baseline."
            ),
        }

    with open(baseline_path, encoding="utf-8") as f:
        baseline = json.load(f)

    baseline_sims = baseline.get("similarity_scores", [])
    if len(baseline_sims) < 10:
        return {
            "drift_detected": False,
            "note": "Baseline has too few data points for a reliable KS test.",
        }

    ks_stat, p_value = stats.ks_2samp(baseline_sims, current_sims)
    current_mean  = float(np.mean(current_sims))
    baseline_mean = float(np.mean(baseline_sims))

    return {
        "drift_detected":    bool(p_value < DRIFT_P_THRESHOLD),
        "ks_statistic":      round(float(ks_stat), 4),
        "p_value":           round(float(p_value), 4),
        "mean_delta":        round(current_mean - baseline_mean, 4),
        "baseline_mean":     round(baseline_mean, 4),
        "current_mean":      round(current_mean, 4),
        "baseline_timestamp": baseline.get("timestamp", "unknown"),
    }


# ---------------------------------------------------------------------------
# CHECK 3 — CONTEXT WINDOW EFFICIENCY
# ---------------------------------------------------------------------------

def score_efficiency(
    retrieved_docs: list[str],
    answer: Optional[str],
) -> dict:
    """
    Estimate what fraction of retrieved tokens appear in the LLM answer.

    This is a word-level overlap proxy. It is intentionally lightweight.
    Limitation: paraphrasing and stopword noise will depress the score
    even for correct retrievals. For higher accuracy, replace with
    a token-level overlap using your LLM's tokenizer.

    Returns None for efficiency_score if no answer is provided.
    """
    if not answer:
        return {
            "efficiency_score": None,
            "flagged": False,
            "note": "No answer provided — efficiency check skipped.",
            "retrieved_token_count": None,
            "answer_token_count": None,
            "overlap_token_count": None,
        }

    retrieved_tokens = " ".join(retrieved_docs).lower().split()
    answer_tokens    = set(answer.lower().split())
    overlap          = sum(1 for t in retrieved_tokens if t in answer_tokens)
    total            = max(len(retrieved_tokens), 1)
    score            = overlap / total

    return {
        "efficiency_score":      round(score, 4),
        "flagged":               bool(score < EFFICIENCY_THRESHOLD),
        "retrieved_token_count": len(retrieved_tokens),
        "answer_token_count":    len(answer_tokens),
        "overlap_token_count":   overlap,
    }


# ---------------------------------------------------------------------------
# RELEVANCE GATE HELPER  (production-ready pattern)
# ---------------------------------------------------------------------------

def build_gated_context(
    query: str,
    collection,
    model: SentenceTransformer,
    top_k: int = TOP_K,
    threshold: float = RELEVANCE_THRESHOLD,
) -> tuple[str, list[str]]:
    """
    Retrieves top-K chunks but only passes those that meet the cosine
    similarity threshold to the LLM context.

    Returns:
        context_string  — filtered chunks joined by double newline
        passed_ids      — list of chunk IDs that passed the gate

    An empty context_string means nothing met the threshold.
    It is better to return nothing than to fill the context with noise.
    """
    q_emb   = model.encode([query], normalize_embeddings=True)[0]
    results = retrieve_chunks(q_emb, collection, top_k)

    raw_embs       = results.get("embeddings", [[]])[0]
    retrieved_docs = results.get("documents", [[]])[0]
    retrieved_ids  = results.get("ids", [[]])[0]

    passed_chunks: list[str] = []
    passed_ids:    list[str] = []

    for i, chunk_emb in enumerate(raw_embs):
        sim = cosine_sim(q_emb, np.array(chunk_emb))
        if sim >= threshold:
            passed_chunks.append(retrieved_docs[i])
            passed_ids.append(retrieved_ids[i])

    return "\n\n".join(passed_chunks), passed_ids


# ---------------------------------------------------------------------------
# MAIN AUDIT RUNNER
# ---------------------------------------------------------------------------

def run_audit(
    golden_set_path:    str,
    collection_name:    str,
    chroma_persist_dir: str,
    baseline_path:      Optional[str] = None,
    answers_path:       Optional[str] = None,
    output_path:        str = "rag_audit_report.json",
) -> dict:
    """
    Run the full retrieval audit across all queries in the golden set.

    Args:
        golden_set_path     — path to golden_queries.json
        collection_name     — ChromaDB collection name
        chroma_persist_dir  — path to the ChromaDB persist directory
        baseline_path       — path to a previous audit's baseline JSON
                              (output of a prior run, saved automatically)
        answers_path        — optional path to a JSON dict of {query: answer}
                              for context window efficiency scoring
        output_path         — where to write the full JSON report

    Returns:
        The full audit report as a Python dict.
    """
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    model      = SentenceTransformer(EMBEDDING_MODEL)

    print(f"Connecting to ChromaDB collection: {collection_name}")
    collection = get_collection(chroma_persist_dir, collection_name)

    golden  = load_golden_set(golden_set_path)
    answers = load_answers(answers_path)

    print(f"Running audit on {len(golden)} queries...\n")

    all_sims:      list[float] = []
    query_results: list[dict]  = []
    flagged:       list[str]   = []

    for item in golden:
        query        = item["query"]
        expected_ids = item.get("expected_chunk_ids", [])

        # Embed the query
        q_emb = model.encode([query], normalize_embeddings=True)[0]

        # Retrieve chunks
        results = retrieve_chunks(q_emb, collection, TOP_K)

        retrieved_ids  = results.get("ids",       [[]])[0]
        retrieved_docs = results.get("documents", [[]])[0]
        raw_embs       = results.get("embeddings", [[]])[0]

        # Use returned embeddings if available; otherwise re-encode the docs
        if raw_embs:
            chunk_embeddings = [np.array(e) for e in raw_embs]
        else:
            chunk_embeddings = [
                model.encode([doc], normalize_embeddings=True)[0]
                for doc in retrieved_docs
            ]

        relevance  = score_relevance(q_emb, chunk_embeddings, expected_ids, retrieved_ids)
        efficiency = score_efficiency(retrieved_docs, answers.get(query))

        all_sims.extend(relevance["similarity_scores"])

        # A query is flagged if:
        #   - the expected chunk was not retrieved (when expected_ids are provided)
        #   - mean similarity is below the threshold
        #   - context window efficiency is below the threshold
        is_flagged = bool(
            (relevance["expected_chunk_hit"] is False)
            or (relevance["mean_similarity"] < RELEVANCE_THRESHOLD)
            or efficiency.get("flagged", False)
        )

        query_results.append({
            "query":      query,
            "relevance":  relevance,
            "efficiency": efficiency,
            "flagged":    is_flagged,
        })
        if is_flagged:
            flagged.append(query)

    # Run drift analysis across all similarity scores from this run
    drift = detect_drift(all_sims, baseline_path)

    timestamp = datetime.now(timezone.utc).isoformat()

    report = {
        "audit_timestamp":         timestamp,
        "output_path":             output_path,
        "total_queries":           len(golden),
        "flagged_count":           len(flagged),
        "flag_rate":               round(len(flagged) / max(len(golden), 1), 4),
        "overall_mean_similarity": round(float(np.mean(all_sims)), 4) if all_sims else None,
        "drift_analysis":          drift,
        "query_results":           query_results,
        "config": {
            "embedding_model":      EMBEDDING_MODEL,
            "top_k":                TOP_K,
            "relevance_threshold":  RELEVANCE_THRESHOLD,
            "drift_p_threshold":    DRIFT_P_THRESHOLD,
            "efficiency_threshold": EFFICIENCY_THRESHOLD,
        },
    }

    # Write full report
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save current run's similarity scores as the baseline for the next run
    baseline_out_path = output_path.replace(".json", "_baseline.json")
    with open(baseline_out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"similarity_scores": all_sims, "timestamp": timestamp},
            f,
            indent=2,
        )

    _print_summary(report, flagged, drift, baseline_out_path)
    return report


# ---------------------------------------------------------------------------
# TERMINAL SUMMARY
# ---------------------------------------------------------------------------

def _print_summary(
    report: dict,
    flagged: list[str],
    drift: dict,
    baseline_out_path: str,
) -> None:
    w = 52
    print("\n" + "=" * w)
    print("  RAG RETRIEVAL AUDIT — SUMMARY")
    print("=" * w)
    print(f"  Timestamp       : {report['audit_timestamp']}")
    print(f"  Queries audited : {report['total_queries']}")
    print(f"  Flagged         : {report['flagged_count']}  "
          f"({report['flag_rate'] * 100:.1f}%)")
    print(f"  Mean similarity : {report['overall_mean_similarity']}")
    print("-" * w)

    if drift.get("drift_detected"):
        print("  [!] EMBEDDING DRIFT DETECTED")
        print(f"      KS statistic  : {drift['ks_statistic']}")
        print(f"      p-value       : {drift['p_value']}")
        print(f"      Mean delta    : {drift['mean_delta']:+.4f}  "
              f"(vs baseline {drift['baseline_timestamp']})")
    elif drift.get("note"):
        print(f"  [i] {drift['note']}")
    else:
        print("  [ok] No significant embedding drift detected.")
        print(f"       KS stat={drift.get('ks_statistic')}  "
              f"p={drift.get('p_value')}")

    print("-" * w)
    if flagged:
        print(f"  Flagged queries ({len(flagged)}):")
        for q in flagged[:10]:   # cap display at 10
            print(f"    - {q}")
        if len(flagged) > 10:
            print(f"    ... and {len(flagged) - 10} more (see report JSON)")
    else:
        print("  No queries flagged.")

    print("-" * w)
    print(f"  Full report   : {report['output_path']}")
    print(f"  New baseline  : {baseline_out_path}")
    print("=" * w + "\n")
