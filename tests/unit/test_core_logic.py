"""Unit tests for schemas, ML preprocessing, SHAP labels, RAG chunking, and policy caps."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from src.api.schemas import CopilotAskRequest, PredictRequest
from src.config.settings import Settings
from src.ml.explainer import humanize_feature_name
from src.ml.train import prepare_features
from src.rag.copilot_chain import _classify_risk_tier, _determine_policy_playbook
from src.rag.ingest_docs import KNOWLEDGE_BASE_DIR, chunk_knowledge_base
from src.rag.llm_factory import build_chat_model
from src.rag.retriever import _lexical_overlap_score


def test_predict_request_requires_identifier() -> None:
    with pytest.raises(ValidationError):
        PredictRequest()

    req = PredictRequest(order_id="abc123")
    assert req.order_id == "abc123"
    assert req.include_retention_plan is True


def test_copilot_ask_request_validation() -> None:
    with pytest.raises(ValidationError):
        CopilotAskRequest(question="oi")

    req = CopilotAskRequest(question="Qual a política de atraso acima de 2 dias?")
    assert req.top_k == 4


def test_prepare_features_handles_pandas3_strings_and_empty_cols() -> None:
    df = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "customer_unique_id": ["c1", "c2", "c3"],
            "primary_seller_id": ["s1", "s2", "s3"],
            "order_purchase_timestamp": pd.to_datetime(["2018-01-01", "2018-05-10", "2018-07-01"]),
            "purchase_month": pd.to_datetime(["2018-01-01", "2018-05-01", "2018-07-01"]),
            "dataset_split": ["train", "val", "test"],
            "primary_category_en": ["audio", "audio", "audio"],
            "is_churn_risk": [1, 0, 1],
            "customer_state": pd.Series(["SP", "RJ", "SC"], dtype="string"),
            "is_same_state": pd.Series([True, False, None], dtype="object"),
            "is_late_delivery": pd.Series([True, False, True], dtype="object"),
            "delivery_delay_days": [5.0, -2.0, 10.0],
            "seller_prior_avg_sentiment_score": [None, None, None],
        }
    )

    work, feature_cols, num_cols, cat_cols = prepare_features(df, include_nlp=True)
    assert "customer_state" in cat_cols
    assert "delivery_delay_days" in num_cols
    assert "is_same_state" in num_cols
    assert "seller_prior_avg_sentiment_score" not in feature_cols
    assert work["is_same_state"].dtype == "float64"
    assert work["customer_state"].dtype == "object"


def test_humanize_feature_name() -> None:
    assert "Atraso na entrega" in humanize_feature_name("num__delivery_delay_days")
    assert humanize_feature_name("cat__customer_state_RJ") == "Estado do cliente: RJ"
    assert humanize_feature_name("cat__primary_category_pt_audio") == "Categoria do produto: audio"


@pytest.mark.parametrize(
    ("risk_tier", "order_val", "is_vip", "expected_code"),
    [
        ("low", 200.0, False, "RET-LOW-00"),
        ("medium", 100.0, False, "RET-MED-05"),
        ("medium", 220.0, False, "RET-MED-10"),
        ("high", 120.0, False, "RET-HIGH-10"),
        ("high", 250.0, False, "RET-HIGH-15"),
        ("high", 500.0, False, "RET-VIP-20"),
        ("high", 80.0, True, "RET-VIP-20"),
    ],
)
def test_policy_playbook_caps(
    risk_tier: str,
    order_val: float,
    is_vip: bool,
    expected_code: str,
) -> None:
    code, _ = _determine_policy_playbook(risk_tier, order_val, is_vip)
    assert code == expected_code


def test_classify_risk_tier() -> None:
    tiers = {"low_max": 0.35, "medium_max": 0.65}
    assert _classify_risk_tier(0.10, tiers) == "low"
    assert _classify_risk_tier(0.45, tiers) == "medium"
    assert _classify_risk_tier(0.85, tiers) == "high"


def test_knowledge_base_chunking_all_8_docs() -> None:
    chunks = chunk_knowledge_base(KNOWLEDGE_BASE_DIR)
    doc_ids = {c["payload"]["doc_id"] for c in chunks}
    assert len(doc_ids) == 8
    assert "POL-RET-001" in doc_ids
    assert "POL-VIP-008" in doc_ids
    assert all(isinstance(c["payload"]["applies_to_complaint"], list) for c in chunks)


def test_lexical_overlap_score() -> None:
    score_hit = _lexical_overlap_score(
        "prazo estorno boleto cartao",
        "Prazo de estorno no cartão de crédito e boleto em 3 dias úteis",
    )
    score_miss = _lexical_overlap_score(
        "prazo estorno boleto cartao",
        "Corredor logístico do Rio de Janeiro com atraso nos Correios",
    )
    assert score_hit > score_miss


def test_llm_factory_falls_back_cleanly_without_api_key() -> None:
    cfg = Settings(llm_provider="gemini", gemini_api_key="")
    selection = build_chat_model(cfg)
    assert selection.is_live_llm is False
    assert selection.provider == "grounded_fallback"
    assert selection.chat_model is None
