"""Healthcheck endpoint reporting infrastructure, ML model, and LLM provider status."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import get_analytics_service, get_copilot_service
from src.api.schemas import HealthResponse
from src.api.services.analytics_service import AnalyticsService
from src.rag.copilot_chain import ProductCopilotService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Verificar saúde dos serviços")
def health_check(
    copilot: Annotated[ProductCopilotService, Depends(get_copilot_service)],
    analytics: Annotated[AnalyticsService, Depends(get_analytics_service)],
) -> dict:
    model_name = "not_loaded"
    if copilot._model_bundle is not None:
        model_name = str(copilot._model_bundle.get("model_name", "loaded"))

    return analytics.check_health(
        model_name=model_name,
        llm_provider=copilot.llm_selection.provider,
        llm_model=copilot.llm_selection.model_name,
    )
