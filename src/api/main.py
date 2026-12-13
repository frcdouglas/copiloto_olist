"""FastAPI application factory with lifespan resource preloading."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import analytics, copilot, health, predict
from src.api.services.analytics_service import AnalyticsService
from src.rag.copilot_chain import ProductCopilotService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize ML model, SHAP explainer, embeddings, and analytics service once on startup."""
    copilot_service = ProductCopilotService()
    try:
        copilot_service._ensure_model_loaded()
        logger.info("Loaded champion churn model and SHAP explainer into memory.")
    except FileNotFoundError as exc:
        logger.warning("Champion model not preloaded on startup: %s", exc)

    app.state.copilot_service = copilot_service
    app.state.analytics_service = AnalyticsService()
    yield


def create_app(use_lifespan: bool = True) -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="Copiloto de Inteligência de Produto e Retenção (Olist)",
        description=(
            "API REST que combina **PostgreSQL (Medallion Gold)**, **MongoDB (Reviews + NLP)**, "
            "**XGBoost + SHAP** e **LangChain + Qdrant (RAG)** para prever risco de churn/detração "
            "e prescrever ações concretas de produto e retenção."
        ),
        version="1.0.0",
        lifespan=lifespan if use_lifespan else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(copilot.router)
    app.include_router(analytics.router)
    return app


app = create_app()
