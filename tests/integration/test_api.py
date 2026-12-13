"""Integration contract tests for FastAPI endpoints using dependency overrides."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi.testclient import TestClient

from src.api.dependencies import get_analytics_service, get_copilot_service
from src.api.main import create_app
from src.rag.llm_factory import LLMSelection


@dataclass
class FakeCopilotService:
    _model_bundle: dict[str, Any]
    llm_selection: LLMSelection

    def predict_and_recommend(
        self,
        customer_unique_id: str | None = None,
        order_id: str | None = None,
        include_retention_plan: bool = True,
        top_k_shap: int = 5,
        top_k_docs: int = 4,
    ) -> dict[str, Any]:
        if order_id == "not_found_order":
            raise LookupError("Order not found")

        return {
            "customer_unique_id": customer_unique_id or "cust_001",
            "order_id": order_id or "order_001",
            "model_name": "XGBoost",
            "churn_probability": 0.87,
            "risk_tier": "high",
            "recommended_playbook": "RET-HIGH-15",
            "is_vip_or_repeat": False,
            "order_context": {
                "customer_state": "RJ",
                "primary_category_pt": "moveis_escritorio",
                "total_order_value": 249.90,
                "items_count": 2,
                "delivery_delay_days": 6.5,
                "lifetime_orders_count": 1,
            },
            "shap_top_factors": [
                {
                    "feature": "num__delivery_delay_days",
                    "business_label": "Atraso na entrega vs prazo estimado (dias)",
                    "feature_value": 6.5,
                    "shap_value": 1.21,
                    "direction": "increases_risk",
                }
            ][:top_k_shap],
            "latest_review_nlp": {
                "review_id": "rev_1",
                "order_id": order_id or "order_001",
                "review_score": 1,
                "full_text": "Produto muito atrasado",
                "has_text": True,
                "sentiment_label": "negative",
                "sentiment_score": 0.12,
                "complaint_category": "delivery_delay",
            },
            "retention_recommendation": (
                "Aplicar playbook RET-HIGH-15 [POL-RET-001] e reembolso de frete [MAN-LOG-002]."
                if include_retention_plan
                else None
            ),
            "cited_sources": (
                [
                    {
                        "doc_id": "POL-RET-001",
                        "title": "Política de Retenção",
                        "source_file": "01_politica_retencao_vouchers.md",
                        "doc_type": "policy",
                        "department": "customer_success",
                        "section": "Matriz de Elegibilidade",
                        "relevance_score": 0.89,
                        "excerpt": "Cupom de 15% de desconto (teto R$ 75,00).",
                    }
                ][:top_k_docs]
                if include_retention_plan
                else []
            ),
            "llm_provider": "gemini" if include_retention_plan else None,
            "llm_model": "gemini-3.5-flash-lite" if include_retention_plan else None,
            "latency_ms": 145.2,
        }

    def ask(
        self,
        question: str,
        complaint_filter: str | None = None,
        doc_type: str | None = None,
        top_k: int = 4,
        include_data_snapshot: bool = True,
    ) -> dict[str, Any]:
        return {
            "question": question,
            "answer": "Conforme [MAN-LOG-002], atrasos acima de +2 dias acionam reembolso de frete.",
            "llm_provider": "gemini",
            "llm_model": "gemini-3.5-flash-lite",
            "cited_sources": [
                {
                    "doc_id": "MAN-LOG-002",
                    "title": "Manual de Operações Logísticas",
                    "source_file": "02_manual_logistica_atrasos.md",
                    "doc_type": "manual",
                    "department": "logistics",
                    "section": "Gatilho Proativo",
                    "relevance_score": 0.91,
                    "excerpt": "Protocolo escalonado para atraso D+0 a D+2.",
                }
            ][:top_k],
            "related_data_snapshot": {"marketplace_overview": {"total_orders": 99441}}
            if include_data_snapshot
            else {},
            "latency_ms": 98.4,
        }


class FakeAnalyticsService:
    def check_health(self, model_name: str, llm_provider: str, llm_model: str) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "1.0.0",
            "services": {"postgres": "up", "mongodb": "up", "qdrant": "up"},
            "ml_model": model_name,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
        }

    def get_kpis(
        self,
        state: str | None = None,
        category: str | None = None,
        start_date: Any = None,
        end_date: Any = None,
    ) -> dict[str, Any]:
        return {
            "filters": {
                "state": state,
                "category": category,
                "start_date": str(start_date) if start_date else None,
                "end_date": str(end_date) if end_date else None,
            },
            "overview": {
                "total_orders": 99441,
                "unique_customers": 96096,
                "total_gmv": 15843553.24,
                "avg_order_value": 160.58,
                "late_delivery_pct": 8.11,
                "cancellation_pct": 1.24,
                "detractor_pct": 14.69,
                "churn_risk_pct": 14.95,
                "avg_review_score": 4.09,
            },
            "monthly_series": [{"month": "2018-06-01", "total_orders": 6167, "churn_risk_pct": 11.2}],
            "top_risk_categories": [{"category": "moveis_escritorio", "churn_risk_pct": 22.7}],
            "top_risk_states": [{"state": "RJ", "churn_risk_pct": 20.92}],
            "nlp_sentiment_distribution": [{"sentiment": "positive", "count": 26203}],
            "nlp_complaint_distribution": [{"complaint_category": "delivery_delay", "count": 6929}],
        }

    def get_sample_orders(self, limit: int = 12) -> list[dict[str, Any]]:
        return [
            {
                "order_id": "order_001",
                "customer_unique_id": "cust_001",
                "customer_state": "RJ",
                "primary_category_pt": "moveis_escritorio",
                "total_order_value": 249.90,
                "delivery_delay_days": 6.5,
                "review_score": 1,
                "sentiment_label": "negative",
                "complaint_category": "delivery_delay",
                "is_churn_risk": 1,
            }
        ][:limit]


def _build_test_client() -> TestClient:
    app = create_app(use_lifespan=False)
    fake_copilot = FakeCopilotService(
        _model_bundle={"model_name": "XGBoost"},
        llm_selection=LLMSelection(
            chat_model=None,
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            is_live_llm=False,
            reason="mock",
        ),
    )
    app.dependency_overrides[get_copilot_service] = lambda: fake_copilot
    app.dependency_overrides[get_analytics_service] = lambda: FakeAnalyticsService()
    return TestClient(app)


def test_health_endpoint() -> None:
    client = _build_test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["ml_model"] == "XGBoost"
    assert body["services"]["qdrant"] == "up"


def test_predict_endpoint_success_and_errors() -> None:
    client = _build_test_client()

    ok = client.post("/predict", json={"order_id": "order_001", "include_retention_plan": True})
    assert ok.status_code == 200
    data = ok.json()
    assert data["risk_tier"] == "high"
    assert data["recommended_playbook"] == "RET-HIGH-15"
    assert len(data["shap_top_factors"]) == 1
    assert "POL-RET-001" in data["retention_recommendation"]

    not_found = client.post("/predict", json={"order_id": "not_found_order"})
    assert not_found.status_code == 404

    invalid = client.post("/predict", json={})
    assert invalid.status_code == 422


def test_copilot_ask_endpoint() -> None:
    client = _build_test_client()

    resp = client.post(
        "/copilot/ask",
        json={"question": "Qual política aplicar para atraso acima de 2 dias?", "top_k": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "MAN-LOG-002" in body["answer"]
    assert len(body["cited_sources"]) == 1

    short = client.post("/copilot/ask", json={"question": "oi"})
    assert short.status_code == 422


def test_analytics_endpoints() -> None:
    client = _build_test_client()

    kpis = client.get("/analytics/kpis", params={"state": "RJ"})
    assert kpis.status_code == 200
    body = kpis.json()
    assert body["filters"]["state"] == "RJ"
    assert body["overview"]["total_orders"] == 99441

    samples = client.get("/analytics/sample-orders", params={"limit": 4})
    assert samples.status_code == 200
    assert len(samples.json()["samples"]) == 1
