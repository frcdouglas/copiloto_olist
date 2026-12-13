"""Churn prediction, SHAP explainability, and RAG retention plan endpoint."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.dependencies import get_copilot_service
from src.api.schemas import PredictRequest, PredictResponse
from src.rag.copilot_chain import ProductCopilotService

router = APIRouter(tags=["Churn & Retention"])


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Prever risco de churn, fatores SHAP e plano de retenção (RAG)",
)
def predict_churn(
    payload: PredictRequest,
    copilot: Annotated[ProductCopilotService, Depends(get_copilot_service)],
) -> dict:
    try:
        return copilot.predict_and_recommend(
            customer_unique_id=payload.customer_unique_id,
            order_id=payload.order_id,
            include_retention_plan=payload.include_retention_plan,
            top_k_shap=payload.top_k_shap,
            top_k_docs=payload.top_k_docs,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
