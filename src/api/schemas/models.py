"""Pydantic v2 request and response schemas for the FastAPI REST endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    services: dict[str, str]
    ml_model: str
    llm_provider: str
    llm_model: str


class PredictRequest(BaseModel):
    customer_unique_id: str | None = Field(
        default=None,
        description="Identificador único do cliente (customer_unique_id na Olist).",
        examples=["8e07cbdbbb24328ece74135e2a81405b"],
    )
    order_id: str | None = Field(
        default=None,
        description="Identificador específico do pedido (opcional; substitui a busca pelo último pedido do cliente).",
        examples=["6d0940a8f5fba47562bb14cd97dfd6da"],
    )
    include_retention_plan: bool = Field(
        default=True,
        description="Quando true, cruza risco + SHAP + último review com o RAG no Qdrant para gerar plano de retenção.",
    )
    top_k_shap: int = Field(default=5, ge=1, le=15)
    top_k_docs: int = Field(default=4, ge=1, le=8)

    @model_validator(mode="after")
    def validate_identifier_present(self) -> PredictRequest:
        if not (self.customer_unique_id and self.customer_unique_id.strip()) and not (
            self.order_id and self.order_id.strip()
        ):
            raise ValueError("Informe `customer_unique_id` ou `order_id`.")
        return self


class ShapFactorSchema(BaseModel):
    feature: str
    business_label: str
    feature_value: Any
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class ReviewNlpSchema(BaseModel):
    review_id: str | None = None
    order_id: str | None = None
    review_score: int | None = None
    full_text: str = ""
    has_text: bool = False
    sentiment_label: str | None = None
    sentiment_score: float | None = None
    complaint_category: str | None = None


class CitedSourceSchema(BaseModel):
    doc_id: str
    title: str
    source_file: str
    doc_type: str
    department: str
    section: str
    relevance_score: float
    excerpt: str


class OrderContextSchema(BaseModel):
    customer_state: str | None = None
    primary_category_pt: str | None = None
    total_order_value: float
    items_count: int
    delivery_delay_days: float | None = None
    lifetime_orders_count: int


class PredictResponse(BaseModel):
    customer_unique_id: str
    order_id: str
    model_name: str
    churn_probability: float = Field(ge=0.0, le=1.0)
    risk_tier: Literal["low", "medium", "high"]
    recommended_playbook: str
    is_vip_or_repeat: bool
    order_context: OrderContextSchema
    shap_top_factors: list[ShapFactorSchema]
    latest_review_nlp: ReviewNlpSchema | None = None
    retention_recommendation: str | None = None
    cited_sources: list[CitedSourceSchema] = Field(default_factory=list)
    llm_provider: str | None = None
    llm_model: str | None = None
    latency_ms: float


class CopilotAskRequest(BaseModel):
    question: str = Field(
        min_length=5,
        max_length=1000,
        description="Pergunta aberta do time de Produto, Logística ou CS.",
        examples=[
            "Quais os principais motivos de reclamação em entregas atrasadas e qual política de voucher aplicar?"
        ],
    )
    complaint_filter: str | None = Field(
        default=None,
        description="Filtro opcional de motivo NLP (ex.: delivery_delay, wrong_or_missing_item, product_quality, invoice_or_billing).",
    )
    doc_type: str | None = Field(
        default=None,
        description="Filtro opcional de tipo documental (policy, manual, playbook, faq, guide, strategy).",
    )
    top_k: int = Field(default=4, ge=1, le=8)
    include_data_snapshot: bool = Field(default=True)


class CopilotAskResponse(BaseModel):
    question: str
    answer: str
    llm_provider: str
    llm_model: str
    cited_sources: list[CitedSourceSchema]
    related_data_snapshot: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float


class AnalyticsKpisResponse(BaseModel):
    filters: dict[str, Any]
    overview: dict[str, Any]
    monthly_series: list[dict[str, Any]]
    top_risk_categories: list[dict[str, Any]]
    top_risk_states: list[dict[str, Any]]
    nlp_sentiment_distribution: list[dict[str, Any]]
    nlp_complaint_distribution: list[dict[str, Any]]


class SampleOrderItem(BaseModel):
    order_id: str
    customer_unique_id: str
    customer_state: str | None
    primary_category_pt: str | None
    total_order_value: float
    delivery_delay_days: float | None
    review_score: int | None
    sentiment_label: str | None
    complaint_category: str | None
    is_churn_risk: int


class SampleOrdersResponse(BaseModel):
    samples: list[SampleOrderItem]
