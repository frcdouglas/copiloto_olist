"""Orchestrator for the PostgreSQL Medallion pipeline (Bronze -> Silver -> Gold)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import psycopg

from src.config.settings import get_settings
from src.data.ingest_bronze import ingest_bronze

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SILVER_SQL_PATH = PROJECT_ROOT / "sql" / "02_silver_transform.sql"
GOLD_SQL_PATH = PROJECT_ROOT / "sql" / "03_gold_marts.sql"


def run_sql_file(conn: psycopg.Connection, sql_path: Path, label: str) -> None:
    """Execute a SQL script atomically inside a transaction."""
    sql_text = sql_path.read_text(encoding="utf-8")
    t0 = time.perf_counter()
    print(f"[{label}] Running {sql_path.relative_to(PROJECT_ROOT)}...")
    with conn.cursor() as cur:
        cur.execute(sql_text)
    conn.commit()
    elapsed = time.perf_counter() - t0
    print(f"[{label}] Completed in {elapsed:.2f}s")


def validate_medallion(conn: psycopg.Connection) -> None:
    """Print row counts across all schemas and run data quality / anti-leakage checks."""
    print("\n=== Medallion Table Inventory ===")
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_schema, table_name
            FROM information_schema.tables
            WHERE table_type = 'BASE TABLE'
              AND table_schema IN ('bronze', 'silver', 'gold')
            ORDER BY
                CASE table_schema
                    WHEN 'bronze' THEN 1
                    WHEN 'silver' THEN 2
                    WHEN 'gold' THEN 3
                END,
                table_name;
            """
        )
        tables = cur.fetchall()
        for schema_name, table_name in tables:
            cur.execute(f'SELECT COUNT(*) FROM "{schema_name}"."{table_name}";')
            count = cur.fetchone()[0]
            print(f"  {schema_name}.{table_name:<38} {count:>10,} rows")

        print("\n=== Gold Feature Store Checks (gold.mart_churn_features) ===")
        cur.execute(
            """
            SELECT
                dataset_split,
                COUNT(*) AS orders_count,
                SUM(is_churn_risk) AS churn_risk_positives,
                ROUND(AVG(is_churn_risk::NUMERIC) * 100, 2) AS churn_risk_pct,
                MIN(order_purchase_timestamp)::DATE AS min_date,
                MAX(order_purchase_timestamp)::DATE AS max_date
            FROM gold.mart_churn_features
            GROUP BY dataset_split
            ORDER BY MIN(order_purchase_timestamp);
            """
        )
        for split, n_orders, pos, pct, min_d, max_d in cur.fetchall():
            print(
                f"  split={split:<5} | orders={n_orders:>7,} | "
                f"positives={pos:>6,} ({pct:>5.2f}%) | {min_d} -> {max_d}"
            )

        # Anti-leakage sanity check: true earliest order per customer must have 0 prior orders
        cur.execute(
            """
            WITH true_first_orders AS (
                SELECT DISTINCT ON (customer_unique_id)
                    order_id
                FROM gold.fact_orders_enriched
                ORDER BY customer_unique_id, order_purchase_timestamp ASC, order_id ASC
            )
            SELECT COUNT(*)
            FROM gold.mart_churn_features m
            INNER JOIN true_first_orders tfo ON m.order_id = tfo.order_id
            WHERE m.customer_prior_orders_count > 0;
            """
        )
        leaked_first_orders = cur.fetchone()[0]
        print(
            f"  Anti-leakage check (first order with prior_orders > 0): "
            f"{leaked_first_orders} violations"
        )
        if leaked_first_orders != 0:
            raise RuntimeError(
                f"Data leakage detected: {leaked_first_orders} first orders have prior orders!"
            )


def run_pipeline(skip_bronze: bool = False, only_gold: bool = False) -> None:
    """Run Bronze -> Silver -> Gold Medallion pipeline end-to-end."""
    t_start = time.perf_counter()
    settings = get_settings()

    if not skip_bronze and not only_gold:
        ingest_bronze()

    with psycopg.connect(settings.postgres_dsn) as conn:
        if not only_gold:
            run_sql_file(conn, SILVER_SQL_PATH, "Silver")
        run_sql_file(conn, GOLD_SQL_PATH, "Gold")
        validate_medallion(conn)

    total_elapsed = time.perf_counter() - t_start
    print(f"\nMedallion pipeline finished successfully in {total_elapsed:.2f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PostgreSQL Medallion pipeline (Bronze -> Silver -> Gold)."
    )
    parser.add_argument(
        "--skip-bronze",
        action="store_true",
        help="Skip CSV ingestion into bronze and rebuild silver + gold.",
    )
    parser.add_argument(
        "--only-gold",
        action="store_true",
        help="Rebuild only physical gold tables (e.g. after Sprint 2 NLP enrichment).",
    )
    args = parser.parse_args()
    run_pipeline(skip_bronze=args.skip_bronze, only_gold=args.only_gold)


if __name__ == "__main__":
    main()
