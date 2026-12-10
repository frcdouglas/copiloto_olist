"""Idempotent ingestion of Olist unstructured reviews into MongoDB.

Enriches each raw review from PostgreSQL (`bronze.olist_order_reviews`) with
order/customer/seller/category context from `gold.fact_orders_enriched` and
persists documents into MongoDB (`order_reviews`) ready for Sprint 2 CPU NLP
batch processing with incremental checkpoints (`nlp_processed: false`).
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from typing import Any

import psycopg
from pymongo import ASCENDING, DESCENDING, MongoClient, ReplaceOne

from src.config.settings import get_settings

FETCH_REVIEWS_SQL = """
SELECT
    TRIM(r.review_id)                                            AS review_id,
    TRIM(r.order_id)                                             AS order_id,
    NULLIF(TRIM(r.review_score), '')::SMALLINT                   AS review_score,
    NULLIF(TRIM(r.review_comment_title), '')                     AS review_comment_title,
    NULLIF(TRIM(r.review_comment_message), '')                   AS review_comment_message,
    NULLIF(TRIM(r.review_creation_date), '')::TIMESTAMP          AS review_creation_date,
    NULLIF(TRIM(r.review_answer_timestamp), '')::TIMESTAMP       AS review_answer_timestamp,
    f.customer_unique_id,
    f.primary_seller_id,
    f.primary_category_pt,
    f.primary_category_en,
    f.customer_state,
    f.order_status,
    f.order_purchase_timestamp,
    f.delivery_delay_days::DOUBLE PRECISION                      AS delivery_delay_days,
    f.total_order_value::DOUBLE PRECISION                        AS total_order_value,
    f.is_churn_risk
FROM bronze.olist_order_reviews r
LEFT JOIN gold.fact_orders_enriched f
    ON TRIM(r.order_id) = f.order_id;
"""


def _build_review_document(row: tuple[Any, ...], ingested_at: datetime) -> dict[str, Any]:
    (
        review_id,
        order_id,
        review_score,
        title,
        message,
        creation_date,
        answer_ts,
        customer_unique_id,
        primary_seller_id,
        primary_category_pt,
        primary_category_en,
        customer_state,
        order_status,
        order_purchase_ts,
        delivery_delay_days,
        total_order_value,
        is_churn_risk,
    ) = row

    parts = [p.strip() for p in (title, message) if p and p.strip()]
    full_text = " — ".join(parts) if parts else ""
    has_text = bool(full_text)

    return {
        "_id": f"{review_id}::{order_id}",
        "review_id": review_id,
        "order_id": order_id,
        "customer_unique_id": customer_unique_id,
        "primary_seller_id": primary_seller_id,
        "primary_category_pt": primary_category_pt,
        "primary_category_en": primary_category_en,
        "customer_state": customer_state,
        "order_status": order_status,
        "order_purchase_timestamp": order_purchase_ts,
        "delivery_delay_days": delivery_delay_days,
        "total_order_value": total_order_value,
        "is_churn_risk": int(is_churn_risk) if is_churn_risk is not None else None,
        "review_score": int(review_score) if review_score is not None else None,
        "review_comment_title": title,
        "review_comment_message": message,
        "full_text": full_text,
        "has_text": has_text,
        "review_creation_date": creation_date,
        "review_answer_timestamp": answer_ts,
        "nlp_processed": False,
        "nlp_enrichment": None,
        "ingested_at": ingested_at,
    }


def ensure_indexes(db: Any) -> None:
    """Create indexes for order_reviews and copilot_interactions collections."""
    reviews = db["order_reviews"]
    reviews.create_index([("order_id", ASCENDING)], name="idx_order_id")
    reviews.create_index(
        [("customer_unique_id", ASCENDING), ("order_purchase_timestamp", DESCENDING)],
        name="idx_customer_latest",
    )
    reviews.create_index([("primary_seller_id", ASCENDING)], name="idx_seller_id")
    reviews.create_index([("primary_category_pt", ASCENDING)], name="idx_category_pt")
    reviews.create_index([("review_score", ASCENDING)], name="idx_review_score")
    reviews.create_index(
        [("has_text", ASCENDING), ("nlp_processed", ASCENDING)],
        name="idx_nlp_pending_batch",
    )

    interactions = db["copilot_interactions"]
    interactions.create_index(
        [("customer_unique_id", ASCENDING), ("created_at", DESCENDING)],
        name="idx_interaction_customer_date",
    )
    interactions.create_index([("endpoint", ASCENDING)], name="idx_interaction_endpoint")


def ingest_reviews_to_mongo(batch_size: int = 5000, drop_existing: bool = False) -> dict[str, int]:
    """Load enriched Olist reviews from PostgreSQL into MongoDB."""
    settings = get_settings()
    t0 = time.perf_counter()
    ingested_at = datetime.now(UTC)

    print(
        f"[MongoDB] Connecting to {settings.mongo_uri} (db={settings.mongo_db})..."
    )
    client: MongoClient[dict[str, Any]] = MongoClient(
        settings.mongo_uri, serverSelectionTimeoutMS=5000
    )
    client.admin.command("ping")
    db = client[settings.mongo_db]
    collection = db["order_reviews"]

    if drop_existing:
        collection.drop()
        print("[MongoDB] Dropped existing order_reviews collection.")

    ensure_indexes(db)

    print("[PostgreSQL] Streaming reviews + order metadata from bronze/gold...")
    total_written = 0
    total_with_text = 0

    with psycopg.connect(settings.postgres_dsn) as pg_conn, pg_conn.cursor() as cur:
        cur.execute(FETCH_REVIEWS_SQL)
        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break

            docs = [_build_review_document(r, ingested_at) for r in rows]
            total_with_text += sum(1 for d in docs if d["has_text"])

            if drop_existing:
                collection.insert_many(docs, ordered=False)
            else:
                ops = [ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs]
                collection.bulk_write(ops, ordered=False)

            total_written += len(docs)
            print(f"  - Processed {total_written:>7,} reviews...", flush=True)

    final_count = collection.count_documents({})
    text_count = collection.count_documents({"has_text": True})
    detractor_text_count = collection.count_documents(
        {"has_text": True, "review_score": {"$lte": 2}}
    )
    elapsed = time.perf_counter() - t0

    print("\n=== MongoDB Ingestion Summary ===")
    print(f"  Collection order_reviews total : {final_count:,} documents")
    print(f"  Reviews with PT-BR text        : {text_count:,} documents")
    print(f"  Detractor reviews with text    : {detractor_text_count:,} documents")
    print(f"  Elapsed time                   : {elapsed:.2f}s")

    client.close()
    return {
        "total_documents": final_count,
        "with_text": text_count,
        "detractor_with_text": detractor_text_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Olist reviews from PostgreSQL into MongoDB."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5000,
        help="Number of documents per MongoDB bulk write batch.",
    )
    parser.add_argument(
        "--drop",
        action="store_true",
        help="Drop existing order_reviews collection before fast insert_many.",
    )
    args = parser.parse_args()
    ingest_reviews_to_mongo(batch_size=args.batch_size, drop_existing=args.drop)


if __name__ == "__main__":
    main()
