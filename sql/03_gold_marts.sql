-- =============================================================================
-- 03_gold_marts.sql
-- Medallion Architecture - Gold Layer (Physical Analytical, ML & Serving Tables)
-- Materializes:
--   1. gold.fact_orders_enriched  -> 360 order table for EDA (Sprint 1)
--   2. gold.mart_churn_features   -> Strict anti-leakage ML Feature Store (Sprint 2)
--   3. gold.mart_customer_serving -> Latest customer snapshot for POST /predict
--   4. gold.kpi_monthly_health    -> Monthly product/logistics KPIs
--   5. gold.kpi_category_risk     -> Category risk & satisfaction ranking
--   6. gold.kpi_state_logistics   -> Regional logistics & churn risk by UF
-- =============================================================================

CREATE SCHEMA IF NOT EXISTS gold;

DROP TABLE IF EXISTS gold.kpi_state_logistics CASCADE;
DROP TABLE IF EXISTS gold.kpi_category_risk CASCADE;
DROP TABLE IF EXISTS gold.kpi_monthly_health CASCADE;
DROP TABLE IF EXISTS gold.mart_customer_serving CASCADE;
DROP TABLE IF EXISTS gold.mart_churn_features CASCADE;
DROP TABLE IF EXISTS gold.fact_orders_enriched CASCADE;

-- =============================================================================
-- 1. gold.fact_orders_enriched (1 row per order_id - 360 analytical view)
-- =============================================================================
CREATE TABLE gold.fact_orders_enriched AS
WITH item_agg AS (
    SELECT
        oi.order_id,
        COUNT(*)::INTEGER                                                           AS items_count,
        COUNT(DISTINCT oi.seller_id)::INTEGER                                       AS distinct_sellers_count,
        COUNT(DISTINCT oi.product_id)::INTEGER                                      AS distinct_products_count,
        SUM(oi.price)::NUMERIC(12, 2)                                               AS total_items_price,
        SUM(oi.freight_value)::NUMERIC(12, 2)                                       AS total_freight_value,
        SUM(oi.price + oi.freight_value)::NUMERIC(12, 2)                            AS total_order_value,
        ROUND(AVG(p.product_weight_g)::NUMERIC, 2)                                  AS avg_product_weight_g,
        ROUND(AVG(p.product_volume_cm3)::NUMERIC, 2)                                AS avg_product_volume_cm3,
        ROUND(AVG(p.product_photos_qty)::NUMERIC, 2)                                AS avg_product_photos_qty,
        ROUND(AVG(p.product_description_length)::NUMERIC, 2)                        AS avg_product_description_length
    FROM silver.order_items oi
    LEFT JOIN silver.products p ON oi.product_id = p.product_id
    GROUP BY oi.order_id
),
primary_item AS (
    -- Highest-priced item defines primary seller/product/category for multi-item orders
    SELECT DISTINCT ON (oi.order_id)
        oi.order_id,
        oi.seller_id                  AS primary_seller_id,
        oi.product_id                 AS primary_product_id,
        p.product_category_name_pt    AS primary_category_pt,
        p.product_category_name_en    AS primary_category_en
    FROM silver.order_items oi
    LEFT JOIN silver.products p ON oi.product_id = p.product_id
    ORDER BY oi.order_id, oi.price DESC, oi.order_item_id ASC
),
payment_agg AS (
    SELECT
        order_id,
        COUNT(DISTINCT payment_type)::INTEGER     AS payment_methods_count,
        MAX(payment_installments)::INTEGER        AS max_payment_installments,
        SUM(payment_value)::NUMERIC(12, 2)        AS total_payment_value
    FROM silver.order_payments
    GROUP BY order_id
),
primary_payment AS (
    SELECT DISTINCT ON (order_id)
        order_id,
        payment_type AS primary_payment_type
    FROM silver.order_payments
    ORDER BY order_id, payment_value DESC, payment_sequential ASC
)
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    pi.primary_seller_id,
    pi.primary_product_id,
    o.order_status,
    o.order_purchase_timestamp,
    DATE_TRUNC('month', o.order_purchase_timestamp)::DATE                           AS purchase_month,
    EXTRACT(DOW FROM o.order_purchase_timestamp)::SMALLINT                          AS purchase_day_of_week,
    EXTRACT(HOUR FROM o.order_purchase_timestamp)::SMALLINT                         AS purchase_hour,
    c.customer_city,
    c.customer_state,
    s.seller_city,
    s.seller_state,
    CASE
        WHEN s.seller_state IS NOT NULL THEN (c.customer_state = s.seller_state)
        ELSE NULL
    END                                                                             AS is_same_state,
    CASE
        WHEN cg.latitude IS NOT NULL AND sg.latitude IS NOT NULL THEN
            ROUND(
                (
                    2.0 * 6371.0 * ASIN(
                        SQRT(
                            LEAST(
                                1.0,
                                POWER(SIN(RADIANS(sg.latitude - cg.latitude) / 2.0), 2)
                                + COS(RADIANS(cg.latitude))
                                * COS(RADIANS(sg.latitude))
                                * POWER(SIN(RADIANS(sg.longitude - cg.longitude) / 2.0), 2)
                            )
                        )
                    )
                )::NUMERIC,
                2
            )
        ELSE NULL
    END                                                                             AS distance_km,
    COALESCE(ia.items_count, 0)                                                     AS items_count,
    COALESCE(ia.distinct_sellers_count, 0)                                          AS distinct_sellers_count,
    COALESCE(ia.distinct_products_count, 0)                                         AS distinct_products_count,
    COALESCE(pi.primary_category_pt, 'unknown')                                     AS primary_category_pt,
    COALESCE(pi.primary_category_en, 'unknown')                                     AS primary_category_en,
    ia.total_items_price,
    ia.total_freight_value,
    ia.total_order_value,
    CASE
        WHEN ia.total_items_price > 0
        THEN ROUND((ia.total_freight_value / ia.total_items_price)::NUMERIC, 4)
        ELSE NULL
    END                                                                             AS freight_to_price_ratio,
    ia.avg_product_weight_g,
    ia.avg_product_volume_cm3,
    ia.avg_product_photos_qty,
    ia.avg_product_description_length,
    COALESCE(pp.primary_payment_type, 'unknown')                                    AS primary_payment_type,
    COALESCE(pa.payment_methods_count, 0)                                           AS payment_methods_count,
    pa.max_payment_installments,
    pa.total_payment_value,
    ROUND(
        (EXTRACT(EPOCH FROM (o.order_approved_at - o.order_purchase_timestamp)) / 3600.0)::NUMERIC,
        2
    )                                                                               AS approval_hours,
    ROUND(
        (EXTRACT(EPOCH FROM (o.order_delivered_carrier_date - o.order_purchase_timestamp)) / 86400.0)::NUMERIC,
        2
    )                                                                               AS carrier_handoff_days,
    ROUND(
        (EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_purchase_timestamp)) / 86400.0)::NUMERIC,
        2
    )                                                                               AS actual_delivery_days,
    ROUND(
        (EXTRACT(EPOCH FROM (o.order_estimated_delivery_date - o.order_purchase_timestamp)) / 86400.0)::NUMERIC,
        2
    )                                                                               AS estimated_delivery_days,
    ROUND(
        (EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_estimated_delivery_date)) / 86400.0)::NUMERIC,
        2
    )                                                                               AS delivery_delay_days,
    CASE
        WHEN o.order_delivered_customer_date IS NOT NULL
        THEN (o.order_delivered_customer_date > o.order_estimated_delivery_date)
        ELSE NULL
    END                                                                             AS is_late_delivery,
    (o.order_status = 'delivered')                                                  AS is_delivered,
    (o.order_status IN ('canceled', 'unavailable'))                                 AS is_canceled_or_unavailable,
    r.review_score,
    COALESCE(r.has_any_comment, FALSE)                                              AS has_any_comment,
    COALESCE(r.comment_length, 0)                                                   AS comment_length,
    COALESCE(r.reviews_count_for_order, 0)                                          AS reviews_count_for_order,
    CASE
        WHEN r.review_score IS NOT NULL THEN (r.review_score <= 2)
        ELSE NULL
    END                                                                             AS is_detractor,
    nlp.sentiment_label                                                             AS nlp_sentiment_label,
    nlp.sentiment_score                                                             AS nlp_sentiment_score,
    nlp.complaint_category                                                          AS nlp_complaint_category,
    -- Churn / Detraction risk target:
    -- 1 = canceled/unavailable OR severe detractor (review_score <= 2)
    -- 0 = non-canceled order with review_score >= 3
    -- NULL = in-flight order without review and without cancellation
    CASE
        WHEN o.order_status IN ('canceled', 'unavailable') THEN 1::SMALLINT
        WHEN r.review_score <= 2 THEN 1::SMALLINT
        WHEN r.review_score >= 3 THEN 0::SMALLINT
        ELSE NULL
    END                                                                             AS is_churn_risk
FROM silver.orders o
INNER JOIN silver.customers c
    ON o.customer_id = c.customer_id
LEFT JOIN item_agg ia
    ON o.order_id = ia.order_id
LEFT JOIN primary_item pi
    ON o.order_id = pi.order_id
LEFT JOIN silver.sellers s
    ON pi.primary_seller_id = s.seller_id
LEFT JOIN silver.geolocation_zip cg
    ON c.customer_zip_code_prefix = cg.zip_code_prefix
LEFT JOIN silver.geolocation_zip sg
    ON s.seller_zip_code_prefix = sg.zip_code_prefix
LEFT JOIN payment_agg pa
    ON o.order_id = pa.order_id
LEFT JOIN primary_payment pp
    ON o.order_id = pp.order_id
LEFT JOIN silver.order_reviews r
    ON o.order_id = r.order_id
LEFT JOIN silver.order_nlp_signals nlp
    ON o.order_id = nlp.order_id;

ALTER TABLE gold.fact_orders_enriched ADD PRIMARY KEY (order_id);
CREATE INDEX idx_gold_fact_customer_unique ON gold.fact_orders_enriched (customer_unique_id);
CREATE INDEX idx_gold_fact_purchase_month ON gold.fact_orders_enriched (purchase_month);
CREATE INDEX idx_gold_fact_purchase_ts ON gold.fact_orders_enriched (order_purchase_timestamp);
CREATE INDEX idx_gold_fact_seller ON gold.fact_orders_enriched (primary_seller_id);
CREATE INDEX idx_gold_fact_category ON gold.fact_orders_enriched (primary_category_pt);
CREATE INDEX idx_gold_fact_state ON gold.fact_orders_enriched (customer_state);
CREATE INDEX idx_gold_fact_target ON gold.fact_orders_enriched (is_churn_risk);

-- =============================================================================
-- 2. gold.mart_churn_features (Anti-Leakage ML Feature Store via Window Functions)
-- All historical aggregations strictly use RANGE ... INTERVAL '1 second' PRECEDING
-- so no same-timestamp or future observation ever leaks into order t.
-- =============================================================================
CREATE TABLE gold.mart_churn_features AS
WITH base_orders AS (
    SELECT
        f.*,
        CASE WHEN f.is_late_delivery IS TRUE THEN 1.0 ELSE 0.0 END                 AS late_flag_num,
        CASE WHEN f.is_detractor IS TRUE THEN 1.0 ELSE 0.0 END                     AS detractor_flag_num,
        CASE WHEN f.nlp_sentiment_label = 'negative' THEN 1.0
             WHEN f.nlp_sentiment_label IS NOT NULL THEN 0.0
             ELSE NULL END                                                         AS nlp_neg_flag_num,
        LAG(f.order_purchase_timestamp) OVER (
            PARTITION BY f.customer_unique_id
            ORDER BY f.order_purchase_timestamp, f.order_id
        )                                                                          AS customer_prev_order_ts
    FROM gold.fact_orders_enriched f
),
windowed_features AS (
    SELECT
        b.order_id,
        b.customer_unique_id,
        b.primary_seller_id,
        b.order_purchase_timestamp,
        b.purchase_month,
        CASE
            WHEN b.order_purchase_timestamp < TIMESTAMP '2018-05-01' THEN 'train'
            WHEN b.order_purchase_timestamp < TIMESTAMP '2018-06-16' THEN 'val'
            ELSE 'test'
        END                                                                        AS dataset_split,

        -- Target (labeled orders only are filtered below)
        b.is_churn_risk,

        -- Order / Product / Payment / Logistics features (zero review leakage)
        b.purchase_day_of_week,
        b.purchase_hour,
        b.customer_state,
        b.seller_state,
        b.is_same_state,
        b.distance_km,
        b.items_count,
        b.distinct_sellers_count,
        b.distinct_products_count,
        b.primary_category_pt,
        b.primary_category_en,
        b.total_items_price,
        b.total_freight_value,
        b.total_order_value,
        b.freight_to_price_ratio,
        b.avg_product_weight_g,
        b.avg_product_volume_cm3,
        b.avg_product_photos_qty,
        b.avg_product_description_length,
        b.primary_payment_type,
        b.payment_methods_count,
        b.max_payment_installments,
        b.total_payment_value,
        b.approval_hours,
        b.carrier_handoff_days,
        b.actual_delivery_days,
        b.estimated_delivery_days,
        b.delivery_delay_days,
        b.is_late_delivery,

        -- Customer historical signals strictly BEFORE order timestamp t
        (COUNT(b.order_id) OVER w_cust_past)::INTEGER                              AS customer_prior_orders_count,
        ROUND(
            (EXTRACT(EPOCH FROM (b.order_purchase_timestamp - b.customer_prev_order_ts)) / 86400.0)::NUMERIC,
            2
        )                                                                          AS customer_days_since_last_order,
        COALESCE(SUM(b.total_order_value) OVER w_cust_past, 0)::NUMERIC(12, 2)     AS customer_prior_total_spend,
        ROUND(AVG(b.total_order_value) OVER w_cust_past, 2)                        AS customer_prior_avg_spend,
        COALESCE(SUM(b.total_order_value) OVER w_cust_90d, 0)::NUMERIC(12, 2)      AS customer_prior_90d_spend,
        ROUND(
            (b.total_order_value - AVG(b.total_order_value) OVER w_cust_past)::NUMERIC,
            2
        )                                                                          AS customer_spend_delta_vs_prior_avg,
        ROUND(AVG(b.detractor_flag_num) OVER w_cust_past, 4)                       AS customer_prior_detractor_rate,
        ROUND(AVG(b.nlp_sentiment_score) OVER w_cust_past, 4)                      AS customer_prior_avg_sentiment_score,

        -- Seller historical signals strictly BEFORE order timestamp t
        CASE
            WHEN b.primary_seller_id IS NOT NULL
            THEN (COUNT(b.order_id) OVER w_seller_past)::INTEGER
            ELSE 0
        END                                                                        AS seller_prior_orders_count,
        CASE
            WHEN b.primary_seller_id IS NOT NULL
            THEN (COUNT(b.order_id) OVER w_seller_90d)::INTEGER
            ELSE 0
        END                                                                        AS seller_prior_90d_orders_count,
        CASE
            WHEN b.primary_seller_id IS NOT NULL
            THEN ROUND(AVG(b.late_flag_num) OVER w_seller_past, 4)
            ELSE NULL
        END                                                                        AS seller_prior_late_rate,
        CASE
            WHEN b.primary_seller_id IS NOT NULL
            THEN ROUND(AVG(b.delivery_delay_days) OVER w_seller_past, 2)
            ELSE NULL
        END                                                                        AS seller_prior_avg_delay_days,
        CASE
            WHEN b.primary_seller_id IS NOT NULL
            THEN ROUND(AVG(b.detractor_flag_num) OVER w_seller_past, 4)
            ELSE NULL
        END                                                                        AS seller_prior_detractor_rate,
        CASE
            WHEN b.primary_seller_id IS NOT NULL
            THEN ROUND(AVG(b.nlp_sentiment_score) OVER w_seller_past, 4)
            ELSE NULL
        END                                                                        AS seller_prior_avg_sentiment_score,
        CASE
            WHEN b.primary_seller_id IS NOT NULL
            THEN ROUND(AVG(b.nlp_neg_flag_num) OVER w_seller_past, 4)
            ELSE NULL
        END                                                                        AS seller_prior_negative_nlp_rate,

        -- Category historical signals strictly BEFORE order timestamp t
        (COUNT(b.order_id) OVER w_cat_past)::INTEGER                               AS category_prior_orders_count,
        ROUND(AVG(b.late_flag_num) OVER w_cat_past, 4)                             AS category_prior_late_rate,
        ROUND(AVG(b.detractor_flag_num) OVER w_cat_past, 4)                        AS category_prior_detractor_rate,
        ROUND(AVG(b.nlp_sentiment_score) OVER w_cat_past, 4)                       AS category_prior_avg_sentiment_score
    FROM base_orders b
    WINDOW
        w_cust_past AS (
            PARTITION BY b.customer_unique_id
            ORDER BY b.order_purchase_timestamp
            RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 second' PRECEDING
        ),
        w_cust_90d AS (
            PARTITION BY b.customer_unique_id
            ORDER BY b.order_purchase_timestamp
            RANGE BETWEEN INTERVAL '90 days' PRECEDING AND INTERVAL '1 second' PRECEDING
        ),
        w_seller_past AS (
            PARTITION BY b.primary_seller_id
            ORDER BY b.order_purchase_timestamp
            RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 second' PRECEDING
        ),
        w_seller_90d AS (
            PARTITION BY b.primary_seller_id
            ORDER BY b.order_purchase_timestamp
            RANGE BETWEEN INTERVAL '90 days' PRECEDING AND INTERVAL '1 second' PRECEDING
        ),
        w_cat_past AS (
            PARTITION BY b.primary_category_pt
            ORDER BY b.order_purchase_timestamp
            RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL '1 second' PRECEDING
        )
)
SELECT *
FROM windowed_features
WHERE is_churn_risk IS NOT NULL;

ALTER TABLE gold.mart_churn_features ADD PRIMARY KEY (order_id);
CREATE INDEX idx_gold_mart_churn_split ON gold.mart_churn_features (dataset_split);
CREATE INDEX idx_gold_mart_churn_customer ON gold.mart_churn_features (customer_unique_id);
CREATE INDEX idx_gold_mart_churn_ts ON gold.mart_churn_features (order_purchase_timestamp);

-- =============================================================================
-- 3. gold.mart_customer_serving (1 row per customer_unique_id for FastAPI /predict)
-- =============================================================================
CREATE TABLE gold.mart_customer_serving AS
WITH customer_lifetime AS (
    SELECT
        customer_unique_id,
        COUNT(*)::INTEGER                           AS lifetime_orders_count,
        COALESCE(SUM(total_order_value), 0)::NUMERIC(12, 2) AS lifetime_total_spend,
        ROUND(AVG(review_score)::NUMERIC, 2)        AS lifetime_avg_review_score,
        MIN(order_purchase_timestamp)               AS first_order_timestamp,
        MAX(order_purchase_timestamp)               AS latest_order_timestamp
    FROM gold.fact_orders_enriched
    GROUP BY customer_unique_id
),
latest_feature_row AS (
    SELECT DISTINCT ON (customer_unique_id)
        *
    FROM gold.mart_churn_features
    ORDER BY customer_unique_id, order_purchase_timestamp DESC, order_id DESC
)
SELECT
    l.customer_unique_id,
    l.order_id AS latest_order_id,
    cl.lifetime_orders_count,
    cl.lifetime_total_spend,
    cl.lifetime_avg_review_score,
    cl.first_order_timestamp,
    cl.latest_order_timestamp,
    l.primary_seller_id,
    l.customer_state,
    l.seller_state,
    l.is_same_state,
    l.distance_km,
    l.items_count,
    l.distinct_sellers_count,
    l.distinct_products_count,
    l.primary_category_pt,
    l.primary_category_en,
    l.total_items_price,
    l.total_freight_value,
    l.total_order_value,
    l.freight_to_price_ratio,
    l.avg_product_weight_g,
    l.avg_product_volume_cm3,
    l.avg_product_photos_qty,
    l.avg_product_description_length,
    l.primary_payment_type,
    l.payment_methods_count,
    l.max_payment_installments,
    l.total_payment_value,
    l.approval_hours,
    l.carrier_handoff_days,
    l.actual_delivery_days,
    l.estimated_delivery_days,
    l.delivery_delay_days,
    l.is_late_delivery,
    l.purchase_day_of_week,
    l.purchase_hour,
    l.customer_prior_orders_count,
    l.customer_days_since_last_order,
    l.customer_prior_total_spend,
    l.customer_prior_avg_spend,
    l.customer_prior_90d_spend,
    l.customer_spend_delta_vs_prior_avg,
    l.customer_prior_detractor_rate,
    l.customer_prior_avg_sentiment_score,
    l.seller_prior_orders_count,
    l.seller_prior_90d_orders_count,
    l.seller_prior_late_rate,
    l.seller_prior_avg_delay_days,
    l.seller_prior_detractor_rate,
    l.seller_prior_avg_sentiment_score,
    l.seller_prior_negative_nlp_rate,
    l.category_prior_orders_count,
    l.category_prior_late_rate,
    l.category_prior_detractor_rate,
    l.category_prior_avg_sentiment_score,
    l.is_churn_risk AS latest_observed_churn_risk
FROM latest_feature_row l
INNER JOIN customer_lifetime cl
    ON l.customer_unique_id = cl.customer_unique_id;

ALTER TABLE gold.mart_customer_serving ADD PRIMARY KEY (customer_unique_id);
CREATE INDEX idx_gold_serving_latest_order ON gold.mart_customer_serving (latest_order_id);

-- =============================================================================
-- 4. gold.kpi_monthly_health (Monthly KPIs for GET /analytics/kpis & Streamlit)
-- =============================================================================
CREATE TABLE gold.kpi_monthly_health AS
SELECT
    purchase_month,
    COUNT(*)::INTEGER                                                               AS total_orders,
    COUNT(DISTINCT customer_unique_id)::INTEGER                                     AS unique_customers,
    COALESCE(SUM(total_order_value), 0)::NUMERIC(14, 2)                             AS total_gmv,
    ROUND(AVG(total_order_value)::NUMERIC, 2)                                       AS avg_order_value,
    ROUND(AVG(total_freight_value)::NUMERIC, 2)                                     AS avg_freight_value,
    ROUND(AVG(freight_to_price_ratio)::NUMERIC, 4)                                  AS avg_freight_to_price_ratio,
    ROUND(AVG(CASE WHEN is_late_delivery IS TRUE THEN 1.0 ELSE 0.0 END)
          FILTER (WHERE is_late_delivery IS NOT NULL), 4)                           AS late_delivery_rate,
    ROUND(AVG(delivery_delay_days) FILTER (WHERE is_late_delivery IS TRUE), 2)      AS avg_delay_days_when_late,
    ROUND(AVG(CASE WHEN is_canceled_or_unavailable THEN 1.0 ELSE 0.0 END), 4)       AS cancellation_rate,
    ROUND(AVG(CASE WHEN is_detractor IS TRUE THEN 1.0 ELSE 0.0 END)
          FILTER (WHERE is_detractor IS NOT NULL), 4)                               AS detractor_rate,
    ROUND(AVG(is_churn_risk::NUMERIC) FILTER (WHERE is_churn_risk IS NOT NULL), 4)  AS churn_risk_rate,
    ROUND(AVG(review_score)::NUMERIC, 2)                                            AS avg_review_score
FROM gold.fact_orders_enriched
GROUP BY purchase_month
ORDER BY purchase_month;

ALTER TABLE gold.kpi_monthly_health ADD PRIMARY KEY (purchase_month);

-- =============================================================================
-- 5. gold.kpi_category_risk (Category-level Risk & Experience KPIs)
-- =============================================================================
CREATE TABLE gold.kpi_category_risk AS
SELECT
    primary_category_pt,
    primary_category_en,
    COUNT(*)::INTEGER                                                               AS total_orders,
    COALESCE(SUM(total_order_value), 0)::NUMERIC(14, 2)                             AS total_gmv,
    ROUND(AVG(total_order_value)::NUMERIC, 2)                                       AS avg_order_value,
    ROUND(AVG(freight_to_price_ratio)::NUMERIC, 4)                                  AS avg_freight_to_price_ratio,
    ROUND(AVG(CASE WHEN is_late_delivery IS TRUE THEN 1.0 ELSE 0.0 END)
          FILTER (WHERE is_late_delivery IS NOT NULL), 4)                           AS late_delivery_rate,
    ROUND(AVG(CASE WHEN is_detractor IS TRUE THEN 1.0 ELSE 0.0 END)
          FILTER (WHERE is_detractor IS NOT NULL), 4)                               AS detractor_rate,
    ROUND(AVG(is_churn_risk::NUMERIC) FILTER (WHERE is_churn_risk IS NOT NULL), 4)  AS churn_risk_rate,
    ROUND(AVG(review_score)::NUMERIC, 2)                                            AS avg_review_score
FROM gold.fact_orders_enriched
GROUP BY primary_category_pt, primary_category_en
ORDER BY total_orders DESC;

ALTER TABLE gold.kpi_category_risk ADD PRIMARY KEY (primary_category_pt);

-- =============================================================================
-- 6. gold.kpi_state_logistics (State-level Logistics & Retention KPIs)
-- =============================================================================
CREATE TABLE gold.kpi_state_logistics AS
SELECT
    customer_state,
    COUNT(*)::INTEGER                                                               AS total_orders,
    COALESCE(SUM(total_order_value), 0)::NUMERIC(14, 2)                             AS total_gmv,
    ROUND(AVG(distance_km)::NUMERIC, 2)                                             AS avg_distance_km,
    ROUND(AVG(actual_delivery_days)::NUMERIC, 2)                                    AS avg_actual_delivery_days,
    ROUND(AVG(estimated_delivery_days)::NUMERIC, 2)                                 AS avg_estimated_delivery_days,
    ROUND(AVG(total_freight_value)::NUMERIC, 2)                                     AS avg_freight_value,
    ROUND(AVG(CASE WHEN is_late_delivery IS TRUE THEN 1.0 ELSE 0.0 END)
          FILTER (WHERE is_late_delivery IS NOT NULL), 4)                           AS late_delivery_rate,
    ROUND(AVG(is_churn_risk::NUMERIC) FILTER (WHERE is_churn_risk IS NOT NULL), 4)  AS churn_risk_rate,
    ROUND(AVG(review_score)::NUMERIC, 2)                                            AS avg_review_score
FROM gold.fact_orders_enriched
GROUP BY customer_state
ORDER BY total_orders DESC;

ALTER TABLE gold.kpi_state_logistics ADD PRIMARY KEY (customer_state);
