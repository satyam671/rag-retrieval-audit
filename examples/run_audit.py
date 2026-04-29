# examples/run_audit.py
#
# End-to-end usage example for the RAG Retrieval Audit.
#
# This script does two things:
#   --seed   Seeds a local ChromaDB with sample documents so you can
#            run the audit without your own vector store.
#   --run    Runs the full audit against that seeded ChromaDB.
#
# Usage:
#   python examples/run_audit.py --seed   # seed the database first
#   python examples/run_audit.py --run    # then run the audit
#   python examples/run_audit.py --seed --run   # do both in one step
#
# To run against your own ChromaDB:
#   Edit CHROMA_PERSIST_DIR and COLLECTION_NAME below.
#   Skip --seed and go straight to --run.

import argparse
import json
import sys
from pathlib import Path

# Make sure the repo root is on the path when running from examples/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb
from sentence_transformers import SentenceTransformer

from audit.config import EMBEDDING_MODEL
from audit.rag_audit import run_audit

# ---------------------------------------------------------------------------
# SETTINGS — edit these to point at your own vector store
# ---------------------------------------------------------------------------
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME    = "rag_audit_demo"
GOLDEN_SET_PATH    = "examples/golden_queries.json"
OUTPUT_PATH        = "rag_audit_report.json"
BASELINE_PATH      = "rag_audit_report_baseline.json"

# ---------------------------------------------------------------------------
# SAMPLE DOCUMENTS
# Used only when --seed is passed. These match the golden_queries.json IDs.
# ---------------------------------------------------------------------------
SAMPLE_DOCUMENTS = [
    {
        "id": "faq_chunk_0",
        "text": (
            "Refund Policy for Digital Products: We offer a 30-day money-back guarantee "
            "on all digital product purchases. To request a refund, contact support with "
            "your order number. Refunds are processed within 5-7 business days to your "
            "original payment method. Refunds are not available for products that have "
            "been downloaded more than 3 times."
        ),
        "metadata": {"source": "faq", "section": "refund_policy"},
    },
    {
        "id": "faq_chunk_1",
        "text": (
            "Subscription Cancellation: You can cancel your subscription at any time from "
            "your account dashboard under Settings > Billing > Cancel Subscription. "
            "Your access continues until the end of the current billing period. "
            "We do not offer prorated refunds for partial months."
        ),
        "metadata": {"source": "faq", "section": "subscription"},
    },
    {
        "id": "faq_chunk_2",
        "text": (
            "Accepted Payment Methods: We accept Visa, Mastercard, American Express, "
            "PayPal, and bank transfers for annual plans. All transactions are processed "
            "in USD. Invoices are available for annual subscribers."
        ),
        "metadata": {"source": "faq", "section": "billing"},
    },
    {
        "id": "api_chunk_0",
        "text": (
            "API Authentication: The API uses Bearer token authentication. To reset your "
            "API key, navigate to Settings > API Keys > Regenerate Key. "
            "Your old key will be immediately invalidated. "
            "We support both API key and OAuth 2.0 authentication methods."
        ),
        "metadata": {"source": "api_docs", "section": "authentication"},
    },
    {
        "id": "api_chunk_1",
        "text": (
            "Rate Limits — Free Tier: Free tier accounts are limited to 100 requests per "
            "minute and 10,000 requests per month. Exceeding the monthly limit will result "
            "in HTTP 429 responses until the next billing cycle. "
            "Rate limit headers are included in every API response."
        ),
        "metadata": {"source": "api_docs", "section": "rate_limits"},
    },
    {
        "id": "privacy_chunk_0",
        "text": (
            "Data Retention: We retain your account data for as long as your account is "
            "active. After account deletion, personal data is purged within 30 days. "
            "Anonymised usage data may be retained for up to 24 months for analytics "
            "purposes."
        ),
        "metadata": {"source": "privacy_policy", "section": "data_retention"},
    },
    {
        "id": "privacy_chunk_1",
        "text": (
            "How We Use Your Data: Your personal data is used solely to provide and "
            "improve the service. We do not sell your data to third parties. "
            "We may share anonymised, aggregated data with partners for research. "
            "All data processing is governed by our Privacy Policy and GDPR compliance "
            "framework."
        ),
        "metadata": {"source": "privacy_policy", "section": "data_usage"},
    },
    {
        "id": "privacy_chunk_2",
        "text": (
            "Data Export: You can export all your personal data at any time from "
            "Settings > Privacy > Export My Data. The export is delivered as a ZIP "
            "archive containing JSON files within 48 hours. "
            "This right is guaranteed under GDPR Article 20."
        ),
        "metadata": {"source": "privacy_policy", "section": "data_export"},
    },
]


def seed_database() -> None:
    """
    Seed a local ChromaDB with sample documents.
    Safe to re-run — deletes and recreates the collection each time.
    """
    print(f"Seeding ChromaDB at '{CHROMA_PERSIST_DIR}' ...")
    print(f"Loading embedding model: {EMBEDDING_MODEL}")

    model  = SentenceTransformer(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    # Drop and recreate for a clean seed
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"  Deleted existing collection '{COLLECTION_NAME}'")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    texts     = [doc["text"]     for doc in SAMPLE_DOCUMENTS]
    ids       = [doc["id"]       for doc in SAMPLE_DOCUMENTS]
    metadatas = [doc["metadata"] for doc in SAMPLE_DOCUMENTS]

    embeddings = model.encode(texts, normalize_embeddings=True).tolist()

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"  Added {len(ids)} documents to '{COLLECTION_NAME}'")
    print("Seeding complete.\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Retrieval Audit — seed and/or run the audit."
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Seed a local ChromaDB with sample documents before running.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run the retrieval audit.",
    )
    args = parser.parse_args()

    if not args.seed and not args.run:
        parser.print_help()
        print("\nTip: run with --seed --run to seed the database and audit in one step.")
        sys.exit(0)

    if args.seed:
        seed_database()

    if args.run:
        # Check whether a baseline from a previous run exists
        baseline = BASELINE_PATH if Path(BASELINE_PATH).exists() else None
        if baseline:
            print(f"Found baseline: {baseline}")
        else:
            print("No baseline found — this run will create one.")

        run_audit(
            golden_set_path    = GOLDEN_SET_PATH,
            collection_name    = COLLECTION_NAME,
            chroma_persist_dir = CHROMA_PERSIST_DIR,
            baseline_path      = baseline,
            answers_path       = None,   # no LLM answers in this demo
            output_path        = OUTPUT_PATH,
        )


if __name__ == "__main__":
    main()
