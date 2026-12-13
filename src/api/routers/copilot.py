"""Product Intelligence RAG Q&A endpoint."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.dependencies import get_copilot_service
from src.api.schemas import CopilotAskRequest, CopilotAskResponse
from src.rag.copilot_chain import ProductCopilotService

router = APIRouter(prefix="/copilot", tags=["Product Copilot (RAG)"])


@router.post(
    "/ask",
    response_model=CopilotAskResponse,
    summary="Fazer pergunta aberta ao Copiloto de Produto e Retenção (RAG)",
)
def ask_copilot(
    payload: CopilotAskRequest,
    copilot: Annotated[ProductCopilotService, Depends(get_copilot_service)],
) -> dict:
    return copilot.ask(
        question=payload.question,
        complaint_filter=payload.complaint_filter,
        doc_type=payload.doc_type,
        top_k=payload.top_k,
        include_data_snapshot=payload.include_data_snapshot,
    )
