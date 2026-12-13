"""PostgreSQL Gold + MongoDB NLP analytics and infrastructure health service."""

from __future__ import annotations

from datetime import date
from typing import Any

import psycopg
from pymongo import MongoClient
from qdrant_client import QdrantClient

from src.config.settings import Settings, get_settings


class AnalyticsService:
    """Serves aggregate KPIs, sample demo orders, and dependency health checks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def check_health(
        self,
        model_name: str,
        llm_provider: str,
        llm_model: str,
    ) -> dict[str, Any]:
        """Probe PostgreSQL, MongoDB, and Qdrant connectivity."""
        services: dict[str, str] = {}

        try:
            with psycopg.connect(self.settings.postgres_dsn, connect_timeout=3) as conn, conn.cursor() as cur:
                cur.execute("SELECT 1;")
                services["postgres"] = "up"
        except Exception as exc:  # noqa: BLE001
            services["postgres"] = f"down: {type(exc).__name__}"

        try:
            client: MongoClient[dict[str, Any]] = MongoClient(
                self.settings.mongo_uri, serverSelectionTimeoutMS=2500
            )
            client.admin.command("ping")
            client.close()
            services["mongodb"] = "up"
        except Exception as exc:  # noqa: BLE001
            services["mongodb"] = f"down: {type(exc).__name__}"

        try:
            q_client = QdrantClient(
                url=self.settings.qdrant_url,
                timeout=3,
                check_compatibility=False,
            )
            q_client.get_collections()
            services["qdrant"] = "up"
        except Exception as exc:  # noqa: BLE001
            services["qdrant"] = f"down: {type(exc).__name__}"

        all_up = all(v == "up" for v in services.values()) and model_name != "not_loaded"
        return {
            "status": "ok" if all_up else "degraded",
            "version": "1.0.0",
            "services": services,
            "ml_model": model_name,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
        }

    def get_kpis(
        self,
        state: str | None = None,
        category: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        """Compute aggregate marketplace, logistics, churn, and NLP KPIs."""
        conditions: list[str] = ["1 = 1"]
        params: list[Any] = []

        if state:
            conditions.append("customer_state = %s")
            params.append(state.strip().upper())
        if category:
            conditions.append("primary_category_pt = %s")
            params.append(category.strip().lower())
        if start_date:
            conditions.append("order_purchase_timestamp >= %s")
            params.append(start_date)
        if end_date:
            conditions.append("order_purchase_timestamp < (%s::DATE + INTERVAL '1 day')")
            params.append(end_date)

        where_clause = " AND ".join(conditions)

        with psycopg.connect(self.settings.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    COUNT(*)::INTEGER AS total_orders,
                    COUNT(DISTINCT customer_unique_id)::INTEGER AS unique_customers,
                    COALESCE(ROUND(SUM(total_order_value)::NUMERIC, 2), 0)::FLOAT AS total_gmv,
                    COALESCE(ROUND(AVG(total_order_value)::NUMERIC, 2), 0)::FLOAT AS avg_order_value,
                    COALESCE(ROUND(100.0 * AVG(CASE WHEN is_late_delivery THEN 1.0 ELSE 0.0 END)
                        FILTER (WHERE is_late_delivery IS NOT NULL), 2), 0)::FLOAT AS late_delivery_pct,
                    COALESCE(ROUND(100.0 * AVG(CASE WHEN is_canceled_or_unavailable THEN 1.0 ELSE 0.0 END), 2), 0)::FLOAT AS cancellation_pct,
                    COALESCE(ROUND(100.0 * AVG(CASE WHEN is_detractor THEN 1.0 ELSE 0.0 END)
                        FILTER (WHERE is_detractor IS NOT NULL), 2), 0)::FLOAT AS detractor_pct,
                    COALESCE(ROUND(100.0 * AVG(is_churn_risk::NUMERIC)
                        FILTER (WHERE is_churn_risk IS NOT NULL), 2), 0)::FLOAT AS churn_risk_pct,
                    COALESCE(ROUND(AVG(review_score)::NUMERIC, 2), 0)::FLOAT AS avg_review_score
                FROM gold.fact_orders_enriched
                WHERE {where_clause};
                """,
                params,
            )
            ov = cur.fetchone()
            overview = {
                "total_orders": ov[0],
                "unique_customers": ov[1],
                "total_gmv": ov[2],
                "avg_order_value": ov[3],
                "late_delivery_pct": ov[4],
                "cancellation_pct": ov[5],
                "detractor_pct": ov[6],
                "churn_risk_pct": ov[7],
                "avg_review_score": ov[8],
            }

            cur.execute(
                f"""
                SELECT
                    purchase_month::TEXT AS month,
                    COUNT(*)::INTEGER AS total_orders,
                    COALESCE(ROUND(SUM(total_order_value)::NUMERIC, 2), 0)::FLOAT AS total_gmv,
                    COALESCE(ROUND(100.0 * AVG(CASE WHEN is_late_delivery THEN 1.0 ELSE 0.0 END)
                        FILTER (WHERE is_late_delivery IS NOT NULL), 2), 0)::FLOAT AS late_delivery_pct,
                    COALESCE(ROUND(100.0 * AVG(is_churn_risk::NUMERIC)
                        FILTER (WHERE is_churn_risk IS NOT NULL), 2), 0)::FLOAT AS churn_risk_pct,
                    COALESCE(ROUND(AVG(review_score)::NUMERIC, 2), 0)::FLOAT AS avg_review_score
                FROM gold.fact_orders_enriched
                WHERE {where_clause}
                GROUP BY purchase_month
                HAVING COUNT(*) >= 10
                ORDER BY purchase_month;
                """,
                params,
            )
            monthly_series = [
                {
                    "month": r[0],
                    "total_orders": r[1],
                    "total_gmv": r[2],
                    "late_delivery_pct": r[3],
                    "churn_risk_pct": r[4],
                    "avg_review_score": r[5],
                }
                for r in cur.fetchall()
            ]

            cur.execute(
                f"""
                SELECT
                    primary_category_pt,
                    COUNT(*)::INTEGER AS total_orders,
                    COALESCE(ROUND(SUM(total_order_value)::NUMERIC, 2), 0)::FLOAT AS total_gmv,
                    COALESCE(ROUND(100.0 * AVG(CASE WHEN is_late_delivery THEN 1.0 ELSE 0.0 END)
                        FILTER (WHERE is_late_delivery IS NOT NULL), 2), 0)::FLOAT AS late_delivery_pct,
                    COALESCE(ROUND(100.0 * AVG(is_churn_risk::NUMERIC)
                        FILTER (WHERE is_churn_risk IS NOT NULL), 2), 0)::FLOAT AS churn_risk_pct,
                    COALESCE(ROUND(AVG(review_score)::NUMERIC, 2), 0)::FLOAT AS avg_review_score
                FROM gold.fact_orders_enriched
                WHERE {where_clause}
                  AND primary_category_pt <> 'unknown'
                GROUP BY primary_category_pt
                HAVING COUNT(*) >= 30
                ORDER BY churn_risk_pct DESC
                LIMIT 10;
                """,
                params,
            )
            top_risk_categories = [
                {
                    "category": r[0],
                    "total_orders": r[1],
                    "total_gmv": r[2],
                    "late_delivery_pct": r[3],
                    "churn_risk_pct": r[4],
                    "avg_review_score": r[5],
                }
                for r in cur.fetchall()
            ]

            cur.execute(
                f"""
                SELECT
                    customer_state,
                    COUNT(*)::INTEGER AS total_orders,
                    COALESCE(ROUND(AVG(distance_km)::NUMERIC, 1), 0)::FLOAT AS avg_distance_km,
                    COALESCE(ROUND(100.0 * AVG(CASE WHEN is_late_delivery THEN 1.0 ELSE 0.0 END)
                        FILTER (WHERE is_late_delivery IS NOT NULL), 2), 0)::FLOAT AS late_delivery_pct,
                    COALESCE(ROUND(100.0 * AVG(is_churn_risk::NUMERIC)
                        FILTER (WHERE is_churn_risk IS NOT NULL), 2), 0)::FLOAT AS churn_risk_pct,
                    COALESCE(ROUND(AVG(review_score)::NUMERIC, 2), 0)::FLOAT AS avg_review_score
                FROM gold.fact_orders_enriched
                WHERE {where_clause}
                GROUP BY customer_state
                HAVING COUNT(*) >= 20
                ORDER BY churn_risk_pct DESC
                LIMIT 10;
                """,
                params,
            )
            top_risk_states = [
                {
                    "state": r[0],
                    "total_orders": r[1],
                    "avg_distance_km": r[2],
                    "late_delivery_pct": r[3],
                    "churn_risk_pct": r[4],
                    "avg_review_score": r[5],
                }
                for r in cur.fetchall()
            ]

        sentiment_dist, complaint_dist = self._fetch_mongo_nlp_distributions(
            state=state, category=category
        )

        return {
            "filters": {
                "state": state.upper() if state else None,
                "category": category.lower() if category else None,
                "start_date": start_date.isoformat() if start_date else None,
                "end_date": end_date.isoformat() if end_date else None,
            },
            "overview": overview,
            "monthly_series": monthly_series,
            "top_risk_categories": top_risk_categories,
            "top_risk_states": top_risk_states,
            "nlp_sentiment_distribution": sentiment_dist,
            "nlp_complaint_distribution": complaint_dist,
        }

    def _fetch_mongo_nlp_distributions(
        self,
        state: str | None = None,
        category: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        match_filter: dict[str, Any] = {"nlp_processed": True}
        if state:
            match_filter["customer_state"] = state.strip().upper()
        if category:
            match_filter["primary_category_pt"] = category.strip().lower()

        try:
            client: MongoClient[dict[str, Any]] = MongoClient(
                self.settings.mongo_uri, serverSelectionTimeoutMS=2500
            )
            coll = client[self.settings.mongo_db]["order_reviews"]

            sent_rows = list(
                coll.aggregate(
                    [
                        {"$match": match_filter},
                        {"$group": {"_id": "$nlp_enrichment.sentiment_label", "count": {"$sum": 1}}},
                        {"$sort": {"count": -1}},
                    ]
                )
            )
            comp_rows = list(
                coll.aggregate(
                    [
                        {
                            "$match": {
                                **match_filter,
                                "nlp_enrichment.complaint_category": {"$ne": "positive_feedback"},
                            }
                        },
                        {"$group": {"_id": "$nlp_enrichment.complaint_category", "count": {"$sum": 1}}},
                        {"$sort": {"count": -1}},
                    ]
                )
            )
            client.close()
            return (
                [{"sentiment": r["_id"], "count": r["count"]} for r in sent_rows if r["_id"]],
                [{"complaint_category": r["_id"], "count": r["count"]} for r in comp_rows if r["_id"]],
            )
        except Exception:  # noqa: BLE001
            return [], []

    def get_sample_orders(self, limit: int = 12) -> list[dict[str, Any]]:
        """Return diverse real holdout orders (high-risk and healthy) for UI/Swagger demos."""
        half_high = max(1, limit // 2)
        half_low = max(1, limit - half_high)

        sql = """
        (
            SELECT
                f.order_id,
                f.customer_unique_id,
                f.customer_state,
                f.primary_category_pt,
                COALESCE(f.total_order_value, 0)::FLOAT AS total_order_value,
                f.delivery_delay_days::FLOAT AS delivery_delay_days,
                f.review_score,
                nlp.sentiment_label,
                nlp.complaint_category,
                f.is_churn_risk
            FROM gold.fact_orders_enriched f
            INNER JOIN gold.mart_churn_features m ON f.order_id = m.order_id
            INNER JOIN silver.order_nlp_signals nlp ON f.order_id = nlp.order_id
            WHERE m.dataset_split = 'test'
              AND f.is_churn_risk = 1
              AND nlp.sentiment_label = 'negative'
            ORDER BY f.total_order_value DESC
            LIMIT %s
        )
        UNION ALL
        (
            SELECT
                f.order_id,
                f.customer_unique_id,
                f.customer_state,
                f.primary_category_pt,
                COALESCE(f.total_order_value, 0)::FLOAT AS total_order_value,
                f.delivery_delay_days::FLOAT AS delivery_delay_days,
                f.review_score,
                nlp.sentiment_label,
                nlp.complaint_category,
                f.is_churn_risk
            FROM gold.fact_orders_enriched f
            INNER JOIN gold.mart_churn_features m ON f.order_id = m.order_id
            INNER JOIN silver.order_nlp_signals nlp ON f.order_id = nlp.order_id
            WHERE m.dataset_split = 'test'
              AND f.is_churn_risk = 0
              AND nlp.sentiment_label = 'positive'
            ORDER BY f.total_order_value DESC
            LIMIT %s
        );
        """
        with psycopg.connect(self.settings.postgres_dsn) as conn, conn.cursor() as cur:
            cur.execute(sql, (half_high, half_low))
            rows = cur.fetchall()
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, r, strict=True)) for r in rows]
