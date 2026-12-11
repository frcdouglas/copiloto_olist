"""Sync enriched NLP signals from MongoDB to PostgreSQL silver.order_nlp_signals.

Deduplicates to 1 consolidated row per order_id (latest review timestamp wins)
and optionally rebuilds physical Gold marts (--refresh-gold) so historical NLP
features flow into gold.mart_churn_features without data leakage.
"""

from __future__ import annotations

import argparse
import csv
import io
import time
from datetime import datetime
from typing import Any

import psycopg
from pymongo import MongoClient

from src.config.settings import get_settings
from src.data.run_medallion import run_pipeline


def _sort_key(doc: dict[str, Any]) -> tuple[datetime, datetime, str]:
    min_dt = datetime(1970, 1, 1)
    c_dt = doc.get("review_creation_date") or min_dt
    a_dt = doc.get("review_answer_timestamp") or min_dt
    return (c_dt, a_dt, str(doc.get("review_id", "")))


def sync_nlp_signals_to_postgres(refresh_gold: bool = False) -> int:
    """Export enriched MongoDB reviews to silver.order_nlp_signals via COPY."""
    settings = get_settings()
    t0 = time.perf_counter()

    client: MongoClient[dict[str, Any]] = MongoClient(
        settings.mongo_uri, serverSelectionTimeoutMS=5000
    )
    client.admin.command("ping")
    collection = client[settings.mongo_db]["order_reviews"]

    cursor = collection.find(
        {"nlp_processed": True, "nlp_enrichment": {"$ne": None}},
        {
            "order_id": 1,
            "review_id": 1,
            "review_creation_date": 1,
            "review_answer_timestamp": 1,
            "nlp_enrichment": 1,
        },
    )

    latest_by_order: dict[str, dict[str, Any]] = {}
    raw_count = 0
    for doc in cursor:
        raw_count += 1
        order_id = doc.get("order_id")
        if not order_id:
            continue
        existing = latest_by_order.get(order_id)
        if existing is None or _sort_key(doc) > _sort_key(existing):
            latest_by_order[order_id] = doc

    client.close()
    print(
        f"[Sync] Read {raw_count:,} enriched MongoDB docs -> "
        f"{len(latest_by_order):,} unique order_ids"
    )

    if not latest_by_order:
        print("[Sync] No enriched documents found in MongoDB. Run sentiment_pipeline first.")
        return 0

    buf = io.StringIO()
    writer = csv.writer(buf)
    for order_id, doc in latest_by_order.items():
        enr = doc["nlp_enrichment"]
        processed_at = enr.get("processed_at")
        processed_iso = (
            processed_at.isoformat() if hasattr(processed_at, "isoformat") else str(processed_at)
        )
        writer.writerow(
            [
                order_id,
                enr["sentiment_label"],
                f"{float(enr['sentiment_score']):.4f}",
                enr.get("complaint_category") or "",
                enr.get("sentiment_model") or "unknown",
                processed_iso,
            ]
        )

    buf.seek(0)
    copy_sql = (
        "COPY silver.order_nlp_signals "
        "(order_id, sentiment_label, sentiment_score, complaint_category, model_name, processed_at) "
        "FROM STDIN WITH (FORMAT csv, NULL '')"
    )

    with psycopg.connect(settings.postgres_dsn) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE silver.order_nlp_signals;")
        with cur.copy(copy_sql) as copy:
            copy.write(buf.getvalue())
        cur.execute("SELECT COUNT(*) FROM silver.order_nlp_signals;")
        synced_count = cur.fetchone()[0]
        conn.commit()

    elapsed = time.perf_counter() - t0
    print(
        f"[Sync] Loaded {synced_count:,} rows into PostgreSQL silver.order_nlp_signals ({elapsed:.2f}s)"
    )

    if refresh_gold:
        print("[Sync] Refreshing physical Gold tables with historical NLP signals...")
        run_pipeline(only_gold=True)

    return synced_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync NLP enrichment signals from MongoDB into PostgreSQL silver.order_nlp_signals."
    )
    parser.add_argument(
        "--refresh-gold",
        action="store_true",
        help="Also rebuild physical Gold marts after syncing silver.order_nlp_signals.",
    )
    args = parser.parse_args()
    sync_nlp_signals_to_postgres(refresh_gold=args.refresh_gold)


if __name__ == "__main__":
    main()
