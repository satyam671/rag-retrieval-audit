# audit/config.py
#
# Central configuration for the RAG Retrieval Audit.
# Tune these values to match your pipeline before running.

# ---------------------------------------------------------------------------
# EMBEDDING MODEL
# ---------------------------------------------------------------------------
# Default: all-MiniLM-L6-v2 — fast, lightweight, good for prototyping.
# For production, swap to the same model you used to build your index.
# Examples:
#   "all-mpnet-base-v2"      — higher quality, slower
#   "text-embedding-3-small" — OpenAI (requires openai package)
#   "voyage-3-large"         — strong for production, requires voyageai
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# RETRIEVAL SETTINGS
# ---------------------------------------------------------------------------
# TOP_K: number of chunks retrieved per query.
# Keep this consistent with what your production pipeline uses.
TOP_K = 5

# ---------------------------------------------------------------------------
# AUDIT THRESHOLDS
# ---------------------------------------------------------------------------

# RELEVANCE_THRESHOLD: cosine similarity floor.
# Chunks below this score are considered low-quality.
# Typical range: 0.60 (lenient) to 0.80 (strict).
RELEVANCE_THRESHOLD = 0.70

# DRIFT_P_THRESHOLD: KS test significance level.
# If the p-value drops below this, drift is flagged as significant.
DRIFT_P_THRESHOLD = 0.05

# EFFICIENCY_THRESHOLD: context window efficiency floor.
# Fraction of retrieved tokens that should appear in the LLM answer.
EFFICIENCY_THRESHOLD = 0.40

# ---------------------------------------------------------------------------
# GOLDEN SET MINIMUM
# ---------------------------------------------------------------------------
# Warn if the golden query set has fewer than this many entries.
# The KS drift test is unreliable with small samples.
GOLDEN_SET_MIN_SIZE = 50
