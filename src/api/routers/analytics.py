"""Analytics KPIs and sample demo orders endpoints backed by PostgreSQL Gold + MongoDB."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.dependencies import get_analytics_service
from src.api.schemas import AnalyticsKpisResponse, SampleOrdersResponse
from src.api.services.analytics_service import AnalyticsService

router = APIRouter(prefix="/analytics", tags=["Analytics & KPIs"])


@router.get(
    "/kpis",
    response_model=AnalyticsKpisResponse,
    summary="Consultar KPIs agregados de produto, logística, churn e sentimento NLP",
)
def get_kpis(
    analytics: Annotated[AnalyticsService, Depends(get_analytics_service)],
    state: Annotated[
        str | None,
        Query(min_length=2, max_length=2, description="UF do cliente (ex.: RJ, SP)"),
    ] = None,
    category: Annotated[
        str | None,
        Query(description="Categoria do produto em PT (ex.: moveis_escritorio)"),
    ] = None,
    start_date: Annotated[
        date | None,
        Query(description="Data inicial YYYY-MM-DD"),
    ] = None,
    end_date: Annotated[
        date | None,
        Query(description="Data final YYYY-MM-DD"),
    ] = None,
) -> dict:
    try:
        return analytics.get_kpis(
            state=state,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"PostgreSQL analytics query failed: {type(exc).__name__}: {exc}",
        ) from exc


@router.get(
    "/sample-orders",
    response_model=SampleOrdersResponse,
    summary="Listar pedidos reais de exemplo do holdout para testes e demonstração",
)
def get_sample_orders(
    analytics: Annotated[AnalyticsService, Depends(get_analytics_service)],
    limit: Annotated[int, Query(ge=2, le=40)] = 12,
) -> dict:
    try:
        return {"samples": analytics.get_sample_orders(limit=limit)}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"PostgreSQL sample orders query failed: {type(exc).__name__}: {exc}",
        ) from exc
