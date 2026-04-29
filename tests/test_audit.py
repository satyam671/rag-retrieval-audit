# tests/test_audit.py
#
# Unit tests for the RAG Retrieval Audit scoring functions.
#
# Run with:
#   pytest tests/test_audit.py -v
#
# These tests are self-contained — they do NOT require a running ChromaDB
# or any external network access. All inputs are constructed in-memory.

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Ensure the repo root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit.rag_audit import (
    cosine_sim,
    score_relevance,
    detect_drift,
    score_efficiency,
    load_golden_set,
)


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture
def identical_vectors():
    v = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    return v, v.copy()


@pytest.fixture
def orthogonal_vectors():
    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    return a, b


@pytest.fixture
def opposite_vectors():
    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return a, b


@pytest.fixture
def zero_vector():
    return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# cosine_sim
# ---------------------------------------------------------------------------

class TestCosineSim:
    def test_identical_vectors_return_one(self, identical_vectors):
        a, b = identical_vectors
        result = cosine_sim(a, b)
        assert abs(result - 1.0) < 1e-5, f"Expected ~1.0, got {result}"

    def test_orthogonal_vectors_return_zero(self, orthogonal_vectors):
        a, b = orthogonal_vectors
        result = cosine_sim(a, b)
        assert abs(result) < 1e-5, f"Expected ~0.0, got {result}"

    def test_opposite_vectors_return_negative_one(self, opposite_vectors):
        a, b = opposite_vectors
        result = cosine_sim(a, b)
        assert abs(result - (-1.0)) < 1e-5, f"Expected ~-1.0, got {result}"

    def test_zero_vector_returns_zero_not_nan(self, identical_vectors, zero_vector):
        a, _ = identical_vectors
        result = cosine_sim(a, zero_vector)
        assert result == 0.0
        assert not np.isnan(result), "cosine_sim should not return NaN for zero vector"

    def test_result_is_float(self, identical_vectors):
        a, b = identical_vectors
        assert isinstance(cosine_sim(a, b), float)


# ---------------------------------------------------------------------------
# score_relevance
# ---------------------------------------------------------------------------

class TestScoreRelevance:
    def _make_vec(self, val: float, dim: int = 4) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        v[0] = val
        norm = np.linalg.norm(v)
        return v / (norm + 1e-9)

    def test_expected_chunk_hit_true_when_id_matches(self):
        q_emb  = self._make_vec(1.0)
        chunk1 = self._make_vec(0.9)
        chunk2 = self._make_vec(0.3)

        result = score_relevance(
            query_embedding  = q_emb,
            chunk_embeddings = [chunk1, chunk2],
            expected_ids     = ["chunk_A"],
            retrieved_ids    = ["chunk_A", "chunk_B"],
        )
        assert result["expected_chunk_hit"] is True

    def test_expected_chunk_hit_false_when_id_missing(self):
        q_emb  = self._make_vec(1.0)
        chunk1 = self._make_vec(0.9)

        result = score_relevance(
            query_embedding  = q_emb,
            chunk_embeddings = [chunk1],
            expected_ids     = ["chunk_Z"],
            retrieved_ids    = ["chunk_A"],
        )
        assert result["expected_chunk_hit"] is False

    def test_expected_chunk_hit_is_none_for_negative_query(self):
        """expected_ids=[] means it's a negative query; hit should be None."""
        q_emb  = self._make_vec(1.0)
        chunk1 = self._make_vec(0.9)

        result = score_relevance(
            query_embedding  = q_emb,
            chunk_embeddings = [chunk1],
            expected_ids     = [],
            retrieved_ids    = ["chunk_A"],
        )
        assert result["expected_chunk_hit"] is None

    def test_similarity_scores_length_matches_chunks(self):
        q_emb   = self._make_vec(1.0)
        chunks  = [self._make_vec(float(i) / 10) for i in range(1, 6)]
        result  = score_relevance(q_emb, chunks, [], [])
        assert len(result["similarity_scores"]) == 5

    def test_below_threshold_count_is_accurate(self):
        q_emb  = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # Two identical (sim=1.0), one orthogonal (sim=0.0)
        high   = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        low    = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        result = score_relevance(q_emb, [high, high, low], [], [])
        # low chunk has similarity ~0.0, which is below 0.70
        assert result["below_threshold_count"] == 1

    def test_empty_chunk_list_returns_safe_defaults(self):
        q_emb  = np.array([1.0, 0.0], dtype=np.float32)
        result = score_relevance(q_emb, [], [], [])
        assert result["similarity_scores"] == []
        assert result["mean_similarity"] == 0.0
        assert result["expected_chunk_hit"] is False


# ---------------------------------------------------------------------------
# detect_drift
# ---------------------------------------------------------------------------

class TestDetectDrift:
    def test_no_baseline_returns_no_drift_and_note(self):
        result = detect_drift([0.7, 0.8, 0.75], baseline_path=None)
        assert result["drift_detected"] is False
        assert "note" in result

    def test_identical_distributions_no_drift(self, tmp_path):
        sims = [0.75, 0.80, 0.72, 0.78, 0.74, 0.81, 0.76, 0.79, 0.73, 0.77,
                0.75, 0.80, 0.72, 0.78, 0.74, 0.81, 0.76, 0.79, 0.73, 0.77]
        baseline_file = tmp_path / "baseline.json"
        baseline_file.write_text(
            json.dumps({"similarity_scores": sims, "timestamp": "2024-01-01T00:00:00Z"})
        )
        # Current run is the same distribution
        result = detect_drift(sims, str(baseline_file))
        assert result["drift_detected"] is False

    def test_shifted_distribution_detects_drift(self, tmp_path):
        baseline_sims = [0.80] * 50
        current_sims  = [0.55] * 50   # large shift — should definitely trigger

        baseline_file = tmp_path / "baseline.json"
        baseline_file.write_text(
            json.dumps({"similarity_scores": baseline_sims, "timestamp": "2024-01-01T00:00:00Z"})
        )
        result = detect_drift(current_sims, str(baseline_file))
        assert result["drift_detected"] is True
        assert result["mean_delta"] < 0

    def test_mean_delta_is_current_minus_baseline(self, tmp_path):
        baseline_sims = [0.80] * 20
        current_sims  = [0.70] * 20

        baseline_file = tmp_path / "baseline.json"
        baseline_file.write_text(
            json.dumps({"similarity_scores": baseline_sims, "timestamp": "t"})
        )
        result = detect_drift(current_sims, str(baseline_file))
        assert abs(result["mean_delta"] - (-0.10)) < 0.01

    def test_missing_baseline_file_returns_no_drift(self, tmp_path):
        result = detect_drift([0.7, 0.8], str(tmp_path / "nonexistent.json"))
        assert result["drift_detected"] is False


# ---------------------------------------------------------------------------
# score_efficiency
# ---------------------------------------------------------------------------

class TestScoreEfficiency:
    def test_no_answer_skips_check(self):
        result = score_efficiency(["some text here"], answer=None)
        assert result["efficiency_score"] is None
        assert result["flagged"] is False

    def test_perfect_overlap_returns_one(self):
        docs   = ["apple banana cherry"]
        answer = "apple banana cherry"
        result = score_efficiency(docs, answer)
        assert result["efficiency_score"] == 1.0

    def test_zero_overlap_returns_zero(self):
        docs   = ["alpha beta gamma"]
        answer = "delta epsilon zeta"
        result = score_efficiency(docs, answer)
        assert result["efficiency_score"] == 0.0

    def test_below_threshold_is_flagged(self):
        docs   = ["word1 word2 word3 word4 word5 word6 word7 word8 word9 word10"]
        answer = "word1"   # only 1 of 10 tokens overlap → 0.10
        result = score_efficiency(docs, answer)
        assert result["flagged"] is True

    def test_above_threshold_not_flagged(self):
        # 8 of 10 tokens overlap → 0.80
        docs   = ["word1 word2 word3 word4 word5 word6 word7 word8 word9 word10"]
        answer = "word1 word2 word3 word4 word5 word6 word7 word8"
        result = score_efficiency(docs, answer)
        assert result["flagged"] is False

    def test_empty_docs_does_not_crash(self):
        result = score_efficiency([], answer="some answer")
        assert result["efficiency_score"] == 0.0


# ---------------------------------------------------------------------------
# load_golden_set
# ---------------------------------------------------------------------------

class TestLoadGoldenSet:
    def test_valid_file_loads_correctly(self, tmp_path):
        data = [
            {"query": "What is X?", "expected_chunk_ids": ["chunk_1"]},
            {"query": "How does Y work?", "expected_chunk_ids": []},
        ]
        p = tmp_path / "golden.json"
        p.write_text(json.dumps(data))
        loaded = load_golden_set(str(p))
        assert len(loaded) == 2
        assert loaded[0]["query"] == "What is X?"

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_golden_set(str(tmp_path / "nonexistent.json"))

    def test_empty_array_raises_value_error(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text("[]")
        with pytest.raises(ValueError):
            load_golden_set(str(p))

    def test_small_set_emits_warning(self, tmp_path):
        data = [{"query": f"Query {i}", "expected_chunk_ids": []} for i in range(5)]
        p = tmp_path / "small.json"
        p.write_text(json.dumps(data))
        with pytest.warns(UserWarning, match="KS drift test is unreliable"):
            load_golden_set(str(p))
