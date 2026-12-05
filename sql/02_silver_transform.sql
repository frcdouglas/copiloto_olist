-- =============================================================================
-- 02_silver_transform.sql
-- Medallion Architecture - Silver Layer (Cleaned, Typed & Modeled)
-- Rebuilds core relational tables cleanly from bronze with PKs, FKs, indexes,
-- deduplicated geolocation/reviews, and corrected column names.
-- Preserves silver.order_nlp_signals (populated in Sprint 2 from MongoDB).
-- =============================================================================

CREATE SCHEMA IF NOT EXISTS silver;

-- Drop dependent tables in reverse dependency order for idempotent rebuilds
DROP TABLE IF EXISTS silver.order_reviews CASCADE;
DROP TABLE IF EXISTS silver.order_payments CASCADE;
DROP TABLE IF EXISTS silver.order_items CASCADE;
DROP TABLE IF EXISTS silver.orders CASCADE;
DROP TABLE IF EXISTS silver.products CASCADE;
DROP TABLE IF EXISTS silver.sellers CASCADE;
DROP TABLE IF EXISTS silver.customers CASCADE;
DROP TABLE IF EXISTS silver.geolocation_zip CASCADE;

-- 1. Deduplicated geolocation by 5-digit zip code prefix using median lat/lng
CREATE TABLE silver.geolocation_zip (
    zip_code_prefix CHAR(5) PRIMARY KEY,
    latitude        DOUBLE PRECISION NOT NULL,
    longitude       DOUBLE PRECISION NOT NULL,
    city            TEXT,
    state           CHAR(2),
    sample_count    INTEGER NOT NULL
);

INSERT INTO silver.geolocation_zip (
    zip_code_prefix,
    latitude,
    longitude,
    city,
    state,
    sample_count
)
SELECT
    LPAD(TRIM(geolocation_zip_code_prefix), 5, '0')                                       AS zip_code_prefix,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY geolocation_lat::DOUBLE PRECISION)        AS latitude,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY geolocation_lng::DOUBLE PRECISION)        AS longitude,
    MODE() WITHIN GROUP (ORDER BY UPPER(TRIM(geolocation_city)))                          AS city,
    MODE() WITHIN GROUP (ORDER BY UPPER(TRIM(geolocation_state)))::CHAR(2)                AS state,
    COUNT(*)::INTEGER                                                                     AS sample_count
FROM bronze.olist_geolocation
WHERE NULLIF(TRIM(geolocation_zip_code_prefix), '') IS NOT NULL
  AND NULLIF(TRIM(geolocation_lat), '') IS NOT NULL
  AND NULLIF(TRIM(geolocation_lng), '') IS NOT NULL
GROUP BY LPAD(TRIM(geolocation_zip_code_prefix), 5, '0');

-- 2. Customers
CREATE TABLE silver.customers (
    customer_id              TEXT PRIMARY KEY,
    customer_unique_id       TEXT NOT NULL,
    customer_zip_code_prefix CHAR(5) NOT NULL,
    customer_city            TEXT NOT NULL,
    customer_state           CHAR(2) NOT NULL
);

INSERT INTO silver.customers (
    customer_id,
    customer_unique_id,
    customer_zip_code_prefix,
    customer_city,
    customer_state
)
SELECT
    TRIM(customer_id)                              AS customer_id,
    TRIM(customer_unique_id)                       AS customer_unique_id,
    LPAD(TRIM(customer_zip_code_prefix), 5, '0')   AS customer_zip_code_prefix,
    UPPER(TRIM(customer_city))                     AS customer_city,
    UPPER(TRIM(customer_state))::CHAR(2)           AS customer_state
FROM bronze.olist_customers;

CREATE INDEX idx_silver_customers_unique_id ON silver.customers (customer_unique_id);
CREATE INDEX idx_silver_customers_state ON silver.customers (customer_state);
CREATE INDEX idx_silver_customers_zip ON silver.customers (customer_zip_code_prefix);

-- 3. Sellers
CREATE TABLE silver.sellers (
    seller_id              TEXT PRIMARY KEY,
    seller_zip_code_prefix CHAR(5) NOT NULL,
    seller_city            TEXT NOT NULL,
    seller_state           CHAR(2) NOT NULL
);

INSERT INTO silver.sellers (
    seller_id,
    seller_zip_code_prefix,
    seller_city,
    seller_state
)
SELECT
    TRIM(seller_id)                              AS seller_id,
    LPAD(TRIM(seller_zip_code_prefix), 5, '0')   AS seller_zip_code_prefix,
    UPPER(TRIM(seller_city))                     AS seller_city,
    UPPER(TRIM(seller_state))::CHAR(2)           AS seller_state
FROM bronze.olist_sellers;

CREATE INDEX idx_silver_sellers_state ON silver.sellers (seller_state);
CREATE INDEX idx_silver_sellers_zip ON silver.sellers (seller_zip_code_prefix);

-- 4. Products (fixes original CSV typos *_lenght and joins PT->EN category translation)
CREATE TABLE silver.products (
    product_id                 TEXT PRIMARY KEY,
    product_category_name_pt   TEXT NOT NULL,
    product_category_name_en   TEXT NOT NULL,
    product_name_length        INTEGER,
    product_description_length INTEGER,
    product_photos_qty         INTEGER,
    product_weight_g           INTEGER,
    product_length_cm          INTEGER,
    product_height_cm          INTEGER,
    product_width_cm           INTEGER,
    product_volume_cm3         INTEGER
);

INSERT INTO silver.products (
    product_id,
    product_category_name_pt,
    product_category_name_en,
    product_name_length,
    product_description_length,
    product_photos_qty,
    product_weight_g,
    product_length_cm,
    product_height_cm,
    product_width_cm,
    product_volume_cm3
)
SELECT
    TRIM(p.product_id)                                                            AS product_id,
    COALESCE(NULLIF(TRIM(p.product_category_name), ''), 'unknown')                AS product_category_name_pt,
    COALESCE(
        NULLIF(TRIM(t.product_category_name_english), ''),
        NULLIF(TRIM(p.product_category_name), ''),
        'unknown'
    )                                                                             AS product_category_name_en,
    NULLIF(TRIM(p.product_name_lenght), '')::INTEGER                              AS product_name_length,
    NULLIF(TRIM(p.product_description_lenght), '')::INTEGER                       AS product_description_length,
    NULLIF(TRIM(p.product_photos_qty), '')::INTEGER                               AS product_photos_qty,
    NULLIF(TRIM(p.product_weight_g), '')::INTEGER                                 AS product_weight_g,
    NULLIF(TRIM(p.product_length_cm), '')::INTEGER                                AS product_length_cm,
    NULLIF(TRIM(p.product_height_cm), '')::INTEGER                                AS product_height_cm,
    NULLIF(TRIM(p.product_width_cm), '')::INTEGER                                 AS product_width_cm,
    CASE
        WHEN NULLIF(TRIM(p.product_length_cm), '') IS NOT NULL
         AND NULLIF(TRIM(p.product_height_cm), '') IS NOT NULL
         AND NULLIF(TRIM(p.product_width_cm), '') IS NOT NULL
        THEN (
            NULLIF(TRIM(p.product_length_cm), '')::INTEGER
            * NULLIF(TRIM(p.product_height_cm), '')::INTEGER
            * NULLIF(TRIM(p.product_width_cm), '')::INTEGER
        )
        ELSE NULL
    END                                                                           AS product_volume_cm3
FROM bronze.olist_products p
LEFT JOIN bronze.product_category_name_translation t
    ON TRIM(p.product_category_name) = TRIM(t.product_category_name);

CREATE INDEX idx_silver_products_category_pt ON silver.products (product_category_name_pt);

-- 5. Orders
CREATE TABLE silver.orders (
    order_id                      TEXT PRIMARY KEY,
    customer_id                   TEXT NOT NULL REFERENCES silver.customers (customer_id),
    order_status                  TEXT NOT NULL,
    order_purchase_timestamp      TIMESTAMP NOT NULL,
    order_approved_at             TIMESTAMP,
    order_delivered_carrier_date  TIMESTAMP,
    order_delivered_customer_date TIMESTAMP,
    order_estimated_delivery_date TIMESTAMP NOT NULL
);

INSERT INTO silver.orders (
    order_id,
    customer_id,
    order_status,
    order_purchase_timestamp,
    order_approved_at,
    order_delivered_carrier_date,
    order_delivered_customer_date,
    order_estimated_delivery_date
)
SELECT
    TRIM(order_id)                                            AS order_id,
    TRIM(customer_id)                                         AS customer_id,
    LOWER(TRIM(order_status))                                 AS order_status,
    NULLIF(TRIM(order_purchase_timestamp), '')::TIMESTAMP     AS order_purchase_timestamp,
    NULLIF(TRIM(order_approved_at), '')::TIMESTAMP            AS order_approved_at,
    NULLIF(TRIM(order_delivered_carrier_date), '')::TIMESTAMP AS order_delivered_carrier_date,
    NULLIF(TRIM(order_delivered_customer_date), '')::TIMESTAMP AS order_delivered_customer_date,
    NULLIF(TRIM(order_estimated_delivery_date), '')::TIMESTAMP AS order_estimated_delivery_date
FROM bronze.olist_orders;

CREATE INDEX idx_silver_orders_customer_id ON silver.orders (customer_id);
CREATE INDEX idx_silver_orders_purchase_ts ON silver.orders (order_purchase_timestamp);
CREATE INDEX idx_silver_orders_status ON silver.orders (order_status);

-- 6. Order Items
CREATE TABLE silver.order_items (
    order_id            TEXT NOT NULL REFERENCES silver.orders (order_id),
    order_item_id       INTEGER NOT NULL,
    product_id          TEXT NOT NULL REFERENCES silver.products (product_id),
    seller_id           TEXT NOT NULL REFERENCES silver.sellers (seller_id),
    shipping_limit_date TIMESTAMP NOT NULL,
    price               NUMERIC(12, 2) NOT NULL,
    freight_value       NUMERIC(12, 2) NOT NULL,
    PRIMARY KEY (order_id, order_item_id)
);

INSERT INTO silver.order_items (
    order_id,
    order_item_id,
    product_id,
    seller_id,
    shipping_limit_date,
    price,
    freight_value
)
SELECT
    TRIM(order_id)                                   AS order_id,
    order_item_id::INTEGER                           AS order_item_id,
    TRIM(product_id)                                 AS product_id,
    TRIM(seller_id)                                  AS seller_id,
    NULLIF(TRIM(shipping_limit_date), '')::TIMESTAMP AS shipping_limit_date,
    price::NUMERIC(12, 2)                            AS price,
    freight_value::NUMERIC(12, 2)                    AS freight_value
FROM bronze.olist_order_items;

CREATE INDEX idx_silver_order_items_seller_id ON silver.order_items (seller_id);
CREATE INDEX idx_silver_order_items_product_id ON silver.order_items (product_id);

-- 7. Order Payments
CREATE TABLE silver.order_payments (
    order_id             TEXT NOT NULL REFERENCES silver.orders (order_id),
    payment_sequential   INTEGER NOT NULL,
    payment_type         TEXT NOT NULL,
    payment_installments INTEGER NOT NULL,
    payment_value        NUMERIC(12, 2) NOT NULL,
    PRIMARY KEY (order_id, payment_sequential)
);

INSERT INTO silver.order_payments (
    order_id,
    payment_sequential,
    payment_type,
    payment_installments,
    payment_value
)
SELECT
    TRIM(order_id)                AS order_id,
    payment_sequential::INTEGER   AS payment_sequential,
    LOWER(TRIM(payment_type))     AS payment_type,
    payment_installments::INTEGER AS payment_installments,
    payment_value::NUMERIC(12, 2) AS payment_value
FROM bronze.olist_order_payments;

CREATE INDEX idx_silver_order_payments_type ON silver.order_payments (payment_type);

-- 8. Consolidated Order Reviews (1 row per order_id; full text lives in MongoDB)
CREATE TABLE silver.order_reviews (
    order_id                TEXT PRIMARY KEY REFERENCES silver.orders (order_id),
    review_id               TEXT NOT NULL,
    review_score            SMALLINT NOT NULL CHECK (review_score BETWEEN 1 AND 5),
    has_comment_title       BOOLEAN NOT NULL,
    has_comment_message     BOOLEAN NOT NULL,
    has_any_comment         BOOLEAN NOT NULL,
    comment_length          INTEGER NOT NULL,
    review_creation_date    TIMESTAMP,
    review_answer_timestamp TIMESTAMP,
    reviews_count_for_order INTEGER NOT NULL
);

WITH ranked_reviews AS (
    SELECT
        TRIM(order_id)                                                               AS order_id,
        TRIM(review_id)                                                              AS review_id,
        review_score::SMALLINT                                                       AS review_score,
        NULLIF(TRIM(review_comment_title), '') IS NOT NULL                           AS has_comment_title,
        NULLIF(TRIM(review_comment_message), '') IS NOT NULL                         AS has_comment_message,
        (
            NULLIF(TRIM(review_comment_title), '') IS NOT NULL
            OR NULLIF(TRIM(review_comment_message), '') IS NOT NULL
        )                                                                            AS has_any_comment,
        LENGTH(
            COALESCE(TRIM(review_comment_title), '')
            || ' '
            || COALESCE(TRIM(review_comment_message), '')
        )::INTEGER                                                                   AS comment_length,
        NULLIF(TRIM(review_creation_date), '')::TIMESTAMP                            AS review_creation_date,
        NULLIF(TRIM(review_answer_timestamp), '')::TIMESTAMP                         AS review_answer_timestamp,
        COUNT(*) OVER (PARTITION BY TRIM(order_id))::INTEGER                         AS reviews_count_for_order,
        ROW_NUMBER() OVER (
            PARTITION BY TRIM(order_id)
            ORDER BY
                NULLIF(TRIM(review_creation_date), '')::TIMESTAMP DESC NULLS LAST,
                NULLIF(TRIM(review_answer_timestamp), '')::TIMESTAMP DESC NULLS LAST,
                TRIM(review_id) DESC
        )                                                                            AS rn
    FROM bronze.olist_order_reviews
)
INSERT INTO silver.order_reviews (
    order_id,
    review_id,
    review_score,
    has_comment_title,
    has_comment_message,
    has_any_comment,
    comment_length,
    review_creation_date,
    review_answer_timestamp,
    reviews_count_for_order
)
SELECT
    order_id,
    review_id,
    review_score,
    has_comment_title,
    has_comment_message,
    has_any_comment,
    CASE WHEN has_any_comment THEN comment_length ELSE 0 END AS comment_length,
    review_creation_date,
    review_answer_timestamp,
    reviews_count_for_order
FROM ranked_reviews
WHERE rn = 1;

CREATE INDEX idx_silver_order_reviews_score ON silver.order_reviews (review_score);

-- 9. NLP Enrichment Signals Table (populated from MongoDB in Sprint 2; preserved on rebuild)
CREATE TABLE IF NOT EXISTS silver.order_nlp_signals (
    order_id           TEXT PRIMARY KEY,
    sentiment_label    VARCHAR(16) NOT NULL CHECK (sentiment_label IN ('positive', 'neutral', 'negative')),
    sentiment_score    NUMERIC(5, 4) NOT NULL,
    complaint_category VARCHAR(64),
    model_name         VARCHAR(128) NOT NULL,
    processed_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
