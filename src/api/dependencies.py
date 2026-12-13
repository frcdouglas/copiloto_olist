"""FastAPI dependency providers backed by application lifespan state."""

from __future__ import annotations

from fastapi import Request

from src.api.services.analytics_service import AnalyticsService
from src.rag.copilot_chain import ProductCopilotService


def get_copilot_service(request: Request) -> ProductCopilotService:
    """Return the preloaded ProductCopilotService from app state."""
    return request.app.state.copilot_service


def get_analytics_service(request: Request) -> AnalyticsService:
    """Return the AnalyticsService from app state."""
    return request.app.state.analytics_service
