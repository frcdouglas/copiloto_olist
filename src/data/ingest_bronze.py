"""Idempotent high-speed ingestion of Olist CSVs into PostgreSQL Bronze schema."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import psycopg

from src.config.settings import get_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "base_de_dados"
BRONZE_SQL_PATH = PROJECT_ROOT / "sql" / "01_bronze_schema.sql"


@dataclass(frozen=True)
class BronzeTableSpec:
    csv_filename: str
    table_name: str
    columns: tuple[str, ...]


BRONZE_TABLES: tuple[BronzeTableSpec, ...] = (
    BronzeTableSpec(
        csv_filename="olist_customers_dataset.csv",
        table_name="olist_customers",
        columns=(
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ),
    ),
    BronzeTableSpec(
        csv_filename="olist_geolocation_dataset.csv",
        table_name="olist_geolocation",
        columns=(
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        ),
    ),
    BronzeTableSpec(
        csv_filename="olist_orders_dataset.csv",
        table_name="olist_orders",
        columns=(
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
    ),
    BronzeTableSpec(
        csv_filename="olist_order_items_dataset.csv",
        table_name="olist_order_items",
        columns=(
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ),
    ),
    BronzeTableSpec(
        csv_filename="olist_order_payments_dataset.csv",
        table_name="olist_order_payments",
        columns=(
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
    ),
    BronzeTableSpec(
        csv_filename="olist_order_reviews_dataset.csv",
        table_name="olist_order_reviews",
        columns=(
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ),
    ),
    BronzeTableSpec(
        csv_filename="olist_products_dataset.csv",
        table_name="olist_products",
        columns=(
            "product_id",
            "product_category_name",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
    ),
    BronzeTableSpec(
        csv_filename="olist_sellers_dataset.csv",
        table_name="olist_sellers",
        columns=(
            "seller_id",
            "seller_zip_code_prefix",
            "seller_city",
            "seller_state",
        ),
    ),
    BronzeTableSpec(
        csv_filename="product_category_name_translation.csv",
        table_name="product_category_name_translation",
        columns=(
            "product_category_name",
            "product_category_name_english",
        ),
    ),
)


def ingest_bronze(data_dir: Path = DATA_DIR) -> dict[str, int]:
    """Create Bronze schema/tables and load all 9 Olist CSVs via PostgreSQL COPY."""
    settings = get_settings()
    schema_sql = BRONZE_SQL_PATH.read_text(encoding="utf-8")
    loaded_counts: dict[str, int] = {}

    print(
        f"[Bronze] Connecting to PostgreSQL ({settings.postgres_host}:"
        f"{settings.postgres_port}/{settings.postgres_db})..."
    )

    with psycopg.connect(settings.postgres_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
        conn.commit()

        for spec in BRONZE_TABLES:
            csv_path = data_dir / spec.csv_filename
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing CSV file: {csv_path}")

            t0 = time.perf_counter()
            col_list = ", ".join(spec.columns)
            copy_sql = (
                f"COPY bronze.{spec.table_name} ({col_list}) "
                "FROM STDIN WITH (FORMAT csv, HEADER true, NULL '')"
            )

            with conn.cursor() as cur:
                cur.execute(f"TRUNCATE TABLE bronze.{spec.table_name};")
                # utf-8-sig strips BOM transparently (e.g. product_category_name_translation.csv)
                with (
                    cur.copy(copy_sql) as copy,
                    csv_path.open("r", encoding="utf-8-sig", newline="") as f,
                ):
                    while chunk := f.read(1024 * 1024):
                        copy.write(chunk)

                cur.execute(f"SELECT COUNT(*) FROM bronze.{spec.table_name};")
                row_count = cur.fetchone()[0]
            conn.commit()

            elapsed = time.perf_counter() - t0
            loaded_counts[spec.table_name] = row_count
            print(
                f"  - bronze.{spec.table_name:<35} {row_count:>10,} rows ({elapsed:.2f}s)"
            )

    return loaded_counts


if __name__ == "__main__":
    ingest_bronze()
