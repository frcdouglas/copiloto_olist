"""LangChain RAG Copilot integrating PostgreSQL, MongoDB, XGBoost+SHAP, and Qdrant.

Provides two core workflows:
1. `ask`: Open product & retention Q&A grounded in Qdrant policies + live KPIs.
2. `predict_and_recommend`: End-to-end churn prediction + SHAP top drivers +
   latest MongoDB review NLP + Qdrant retention playbook + audit logging.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import psycopg
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pymongo import DESCENDING, MongoClient

from src.config.settings import Settings, get_settings
from src.ml.explainer import ChurnShapExplainer
from src.rag.llm_factory import LLMSelection, build_chat_model
from src.rag.retriever import KnowledgeBaseRetriever, RetrievedChunk

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "churn_champion.joblib"

PRODUCT_QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Você é o Copiloto de Inteligência de Produto e Retenção do marketplace Olist.\n"
                "Regras estritas:\n"
                "1. Responda EXCLUSIVAMENTE com base no CONTEXTO DOCUMENTAL e no SNAPSHOT DE DADOS fornecidos.\n"
                "2. NUNCA invente percentuais de desconto, prazos ou políticas que não estejam no contexto.\n"
                "3. Sempre cite os códigos dos documentos usados (ex.: [POL-RET-001], [MAN-LOG-002]).\n"
                "4. Se a informação não constar na base, informe claramente o que está faltando.\n"
                "5. Seja objetivo, estruturado em tópicos práticos e responda em português (PT-BR)."
            ),
        ),
        (
            "human",
            (
                "PERGUNTA DO TIME:\n{question}\n\n"
                "SNAPSHOT DE DADOS REAIS (PostgreSQL + MongoDB):\n{data_snapshot}\n\n"
                "CONTEXTO DOCUMENTAL (Qdrant):\n{context}\n\n"
                "Responda de forma clara, acionável e citando as fontes:"
            ),
        ),
    ]
)

RETENTION_PLAN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Você é o Copiloto Especialista em Retenção do marketplace Olist.\n"
                "Sua missão é transformar diagnóstico preditivo (risco de churn + fatores SHAP + último review NLP)\n"
                "em um plano de ação imediato, concreto e 100% aderente às políticas internas fornecidas.\n"
                "Regras estritas:\n"
                "1. NUNCA conceda desconto ou prazo fora dos tetos das políticas no contexto.\n"
                "2. Estruture a resposta em: (a) Diagnóstico do Risco, (b) Ação Operacional Imediata,\n"
                "   (c) Benefício/Playbook Elegível (citando o código RET-* quando aplicável) e\n"
                "   (d) Sugestão de Mensagem Curta ao Cliente.\n"
                "3. Cite explicitamente os códigos dos documentos consultados (ex.: [POL-RET-001]).\n"
                "4. Responda em português (PT-BR)."
            ),
        ),
        (
            "human",
            (
                "PERFIL DO CLIENTE / PEDIDO:\n{customer_profile}\n\n"
                "PREDIÇÃO DE CHURN E PRINCIPAIS FATORES SHAP:\n{shap_summary}\n\n"
                "ÚLTIMO REVIEW E ANÁLISE NLP (MongoDB):\n{review_summary}\n\n"
                "POLÍTICAS E PLAYBOOKS RECUPERADOS (Qdrant):\n{context}\n\n"
                "Gere o plano personalizado de retenção:"
            ),
        ),
    ]
)


def _format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"--- Fonte {i}: [{c.doc_id}] {c.title} | Seção: {c.section} (score={c.score:.3f}) ---\n"
            f"{c.text}"
        )
    return "\n\n".join(blocks)


def _classify_risk_tier(prob: float, tiers: dict[str, float]) -> str:
    if prob >= tiers.get("medium_max", 0.65):
        return "high"
    if prob >= tiers.get("low_max", 0.35):
        return "medium"
    return "low"


def _determine_policy_playbook(
    risk_tier: str,
    order_value: float,
    is_vip_or_repeat: bool,
) -> tuple[str, str]:
    """Deterministic eligibility rule strictly mirroring POL-RET-001 and POL-VIP-008."""
    if risk_tier == "low":
        return ("RET-LOW-00", "Sem benefício financeiro; manter acompanhamento padrão de rastreio.")
    if risk_tier == "medium":
        if order_value > 150.0:
            return ("RET-MED-10", "Cupom de 10% de desconto (teto R$ 40,00, validade 30 dias).")
        return ("RET-MED-05", "Cupom de 5% de desconto (teto R$ 15,00) ou Frete Grátis na próxima compra.")
    # High risk
    if is_vip_or_repeat or order_value > 400.0:
        return (
            "RET-VIP-20",
            "Cupom de 20% de desconto (teto R$ 120,00) ou crédito imediato + fila expressa CS Sênior (SLA 2h).",
        )
    if order_value > 150.0:
        return (
            "RET-HIGH-15",
            "Cupom de 15% de desconto (teto R$ 75,00) + prioridade na fila de CS Nível 2 (SLA 4h).",
        )
    return (
        "RET-HIGH-10",
        "Cupom de 10% de desconto + Frete Grátis na próxima compra (teto combinado R$ 35,00).",
    )


class ProductCopilotService:
    """Unified service orchestrating ML/SHAP, PostgreSQL, MongoDB, Qdrant, and LangChain."""

    def __init__(
        self,
        settings: Settings | None = None,
        retriever: KnowledgeBaseRetriever | None = None,
        llm_selection: LLMSelection | None = None,
        model_path: Path = DEFAULT_MODEL_PATH,
        enable_audit_log: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or KnowledgeBaseRetriever(settings=self.settings)
        self.llm_selection = llm_selection or build_chat_model(self.settings)
        self.model_path = model_path
        self.enable_audit_log = enable_audit_log
        self._model_bundle: dict[str, Any] | None = None
        self._shap_explainer: ChurnShapExplainer | None = None

    def _ensure_model_loaded(self) -> tuple[dict[str, Any], ChurnShapExplainer]:
        if self._model_bundle is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained champion model not found at {self.model_path}. "
                    "Run `python -m src.ml.train` first."
                )
            self._model_bundle = joblib.load(self.model_path)
            self._shap_explainer = ChurnShapExplainer(self._model_bundle["pipeline"])
        assert self._shap_explainer is not None
        return self._model_bundle, self._shap_explainer

    def fetch_live_data_snapshot(self) -> dict[str, Any]:
        """Fetch concise aggregate KPIs from PostgreSQL Gold + MongoDB NLP for RAG context."""
        snapshot: dict[str, Any] = {}
        try:
            with psycopg.connect(self.settings.postgres_dsn) as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*)::INTEGER AS total_orders,
                        ROUND(100.0 * AVG(CASE WHEN is_late_delivery THEN 1.0 ELSE 0.0 END)
                              FILTER (WHERE is_late_delivery IS NOT NULL), 2)::FLOAT AS late_pct,
                        ROUND(100.0 * AVG(is_churn_risk::NUMERIC)
                              FILTER (WHERE is_churn_risk IS NOT NULL), 2)::FLOAT AS churn_risk_pct,
                        ROUND(AVG(review_score)::NUMERIC, 2)::FLOAT AS avg_review_score
                    FROM gold.fact_orders_enriched;
                    """
                )
                row = cur.fetchone()
                if row:
                    snapshot["marketplace_overview"] = {
                        "total_orders": row[0],
                        "late_delivery_pct": row[1],
                        "churn_risk_pct": row[2],
                        "avg_review_score": row[3],
                    }

                cur.execute(
                    """
                    SELECT primary_category_pt, total_orders, ROUND(churn_risk_rate * 100, 2)::FLOAT
                    FROM gold.kpi_category_risk
                    WHERE total_orders >= 300 AND primary_category_pt <> 'unknown'
                    ORDER BY churn_risk_rate DESC
                    LIMIT 5;
                    """
                )
                snapshot["top_risk_categories"] = [
                    {"category": r[0], "orders": r[1], "churn_risk_pct": r[2]}
                    for r in cur.fetchall()
                ]
        except Exception as exc:  # noqa: BLE001
            snapshot["postgres_warning"] = str(exc)

        try:
            client: MongoClient[dict[str, Any]] = MongoClient(
                self.settings.mongo_uri, serverSelectionTimeoutMS=2500
            )
            coll = client[self.settings.mongo_db]["order_reviews"]
            pipeline = [
                {"$match": {"nlp_processed": True, "nlp_enrichment.complaint_category": {"$ne": "positive_feedback"}}},
                {"$group": {"_id": "$nlp_enrichment.complaint_category", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}},
                {"$limit": 6},
            ]
            snapshot["top_nlp_complaints"] = [
                {"complaint_category": r["_id"], "count": r["count"]}
                for r in coll.aggregate(pipeline)
            ]
            client.close()
        except Exception as exc:  # noqa: BLE001
            snapshot["mongo_warning"] = str(exc)

        return snapshot

    def _log_interaction(self, record: dict[str, Any]) -> None:
        if not self.enable_audit_log:
            return
        try:
            client: MongoClient[dict[str, Any]] = MongoClient(
                self.settings.mongo_uri, serverSelectionTimeoutMS=2000
            )
            client[self.settings.mongo_db]["copilot_interactions"].insert_one(
                {**record, "created_at": datetime.now(UTC)}
            )
            client.close()
        except Exception as exc:  # noqa: BLE001
            # Audit logging must never break primary inference/RAG responses
            logger.debug("Skipped MongoDB copilot audit log: %s", exc)

    def _synthesize_qa_fallback(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        snapshot: dict[str, Any],
    ) -> str:
        lines = [
            f"**Resposta fundamentada na base interna** *(modo determinístico — configure `GEMINI_API_KEY` ou `GROQ_API_KEY` no `.env` para síntese generativa via {self.settings.llm_provider})*:",
            "",
            f"**Pergunta:** {question}",
            "",
            "**Diretrizes recuperadas da documentação corporativa:**",
        ]
        for c in chunks:
            excerpt = c.text.replace("\n", " ").strip()
            if len(excerpt) > 360:
                excerpt = excerpt[:357] + "..."
            lines.append(f"- **[{c.doc_id}] {c.title} ({c.section})**: {excerpt}")

        if snapshot.get("top_nlp_complaints"):
            top_c = ", ".join(
                f"`{item['complaint_category']}` ({item['count']:,})"
                for item in snapshot["top_nlp_complaints"][:4]
            )
            lines.extend(["", f"**Contexto real (MongoDB NLP):** principais reclamações — {top_c}."])

        return "\n".join(lines)

    def _synthesize_retention_fallback(
        self,
        profile: dict[str, Any],
        churn_prob: float,
        risk_tier: str,
        shap_factors: list[dict[str, Any]],
        latest_review: dict[str, Any] | None,
        chunks: list[RetrievedChunk],
    ) -> str:
        order_val = float(profile.get("total_order_value") or 0.0)
        is_vip = (
            int(profile.get("lifetime_orders_count") or 1) >= 2
            or float(profile.get("lifetime_total_spend") or order_val) >= 400.0
            or order_val >= 300.0
        )
        playbook_code, playbook_desc = _determine_policy_playbook(risk_tier, order_val, is_vip)

        top_risk_drivers = [
            f"{f['business_label']} (valor={f['feature_value']}, SHAP={f['shap_value']:+.3f})"
            for f in shap_factors
            if f["direction"] == "increases_risk"
        ][:3]
        drivers_text = "; ".join(top_risk_drivers) if top_risk_drivers else "fatores combinados do pedido"

        review_note = "Sem comentário textual recente registrado no MongoDB."
        if latest_review and latest_review.get("full_text"):
            review_note = (
                f"Sentimento `{latest_review.get('sentiment_label')}` | "
                f"Motivo `{latest_review.get('complaint_category')}` | "
                f"Relato: \"{str(latest_review.get('full_text'))[:180]}\""
            )

        doc_refs = ", ".join(sorted({f"[{c.doc_id}]" for c in chunks}))
        delay_days = profile.get("delivery_delay_days")
        extra_delay_action = ""
        if delay_days is not None and float(delay_days) > 2.0:
            extra_delay_action = (
                f"\n- **Contorno Logístico ([MAN-LOG-002]):** atraso de {float(delay_days):.1f} dias "
                "(acima do ponto crítico D+2) → acionar prioridade na transportadora e liberar reembolso "
                "integral do frete pago (teto R$ 60,00)."
            )

        lines = [
            f"### Plano de Retenção Recomendado *(modo grounded fallback — fontes: {doc_refs})*",
            f"- **Diagnóstico de Risco:** Probabilidade prevista de **{churn_prob * 100:.1f}%** (faixa **`{risk_tier}`**) impulsionada por: {drivers_text}.",
            f"- **Último Feedback (MongoDB NLP):** {review_note}",
            f"- **Playbook & Benefício Elegível ([POL-RET-001]{', [POL-VIP-008]' if is_vip else ''}):** **`{playbook_code}`** — {playbook_desc}{extra_delay_action}",
            "- **Políticas Aplicáveis Recuperadas (Qdrant):**",
        ]
        for c in chunks[:3]:
            snippet = c.text.replace("\n", " ").strip()[:220]
            lines.append(f"  - **[{c.doc_id}] {c.section}**: {snippet}...")

        return "\n".join(lines)

    def ask(
        self,
        question: str,
        complaint_filter: str | None = None,
        doc_type: str | None = None,
        top_k: int = 4,
        include_data_snapshot: bool = True,
    ) -> dict[str, Any]:
        """Answer an open product/retention question grounded in Qdrant + live DB metrics."""
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            complaint_category=complaint_filter,
            doc_type=doc_type,
        )
        snapshot = self.fetch_live_data_snapshot() if include_data_snapshot else {}
        context_text = _format_chunks_for_prompt(chunks)

        used_provider = self.llm_selection.provider
        used_model = self.llm_selection.model_name

        if self.llm_selection.is_live_llm and self.llm_selection.chat_model is not None:
            try:
                chain = PRODUCT_QA_PROMPT | self.llm_selection.chat_model | StrOutputParser()
                answer = chain.invoke(
                    {
                        "question": question,
                        "data_snapshot": str(snapshot),
                        "context": context_text,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                used_provider = "grounded_fallback"
                used_model = f"fallback_after_error({type(exc).__name__})"
                answer = self._synthesize_qa_fallback(question, chunks, snapshot)
        else:
            answer = self._synthesize_qa_fallback(question, chunks, snapshot)

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        result = {
            "question": question,
            "answer": answer,
            "llm_provider": used_provider,
            "llm_model": used_model,
            "cited_sources": [c.to_citation_dict() for c in chunks],
            "related_data_snapshot": snapshot,
            "latency_ms": latency_ms,
        }
        self._log_interaction(
            {
                "endpoint": "/copilot/ask",
                "question": question,
                "complaint_filter": complaint_filter,
                "llm_provider": used_provider,
                "cited_doc_ids": [c.doc_id for c in chunks],
                "latency_ms": latency_ms,
            }
        )
        return result

    def _fetch_serving_record(
        self,
        customer_unique_id: str | None = None,
        order_id: str | None = None,
    ) -> dict[str, Any] | None:
        if not customer_unique_id and not order_id:
            raise ValueError("Provide either customer_unique_id or order_id.")

        with psycopg.connect(self.settings.postgres_dsn) as conn, conn.cursor() as cur:
            if order_id:
                cur.execute(
                    """
                    SELECT
                        m.*,
                        s.lifetime_orders_count,
                        s.lifetime_total_spend,
                        s.lifetime_avg_review_score
                    FROM gold.mart_churn_features m
                    LEFT JOIN gold.mart_customer_serving s
                        ON m.customer_unique_id = s.customer_unique_id
                    WHERE m.order_id = %s
                    LIMIT 1;
                    """,
                    (order_id,),
                )
            else:
                cur.execute(
                    """
                    SELECT *, latest_order_id AS order_id
                    FROM gold.mart_customer_serving
                    WHERE customer_unique_id = %s
                    LIMIT 1;
                    """,
                    (customer_unique_id,),
                )
            row = cur.fetchone()
            if row is None:
                return None
            cols = [desc.name for desc in cur.description]
            return dict(zip(cols, row, strict=True))

    def _fetch_latest_review(
        self,
        customer_unique_id: str | None,
        order_id: str | None,
    ) -> dict[str, Any] | None:
        try:
            client: MongoClient[dict[str, Any]] = MongoClient(
                self.settings.mongo_uri, serverSelectionTimeoutMS=2500
            )
            coll = client[self.settings.mongo_db]["order_reviews"]
            doc = None
            if order_id:
                doc = coll.find_one(
                    {"order_id": order_id},
                    sort=[("review_creation_date", DESCENDING)],
                )
            if doc is None and customer_unique_id:
                doc = coll.find_one(
                    {"customer_unique_id": customer_unique_id},
                    sort=[("order_purchase_timestamp", DESCENDING)],
                )
            client.close()
            if not doc:
                return None
            enr = doc.get("nlp_enrichment") or {}
            return {
                "review_id": doc.get("review_id"),
                "order_id": doc.get("order_id"),
                "review_score": doc.get("review_score"),
                "full_text": doc.get("full_text") or "",
                "has_text": bool(doc.get("has_text")),
                "sentiment_label": enr.get("sentiment_label"),
                "sentiment_score": enr.get("sentiment_score"),
                "complaint_category": enr.get("complaint_category"),
            }
        except Exception:  # noqa: BLE001
            return None

    def _build_feature_row(
        self,
        record: dict[str, Any],
        bundle: dict[str, Any],
    ) -> pd.DataFrame:
        feature_cols: list[str] = bundle["feature_cols"]
        num_cols: set[str] = set(bundle["num_cols"])
        cat_cols: set[str] = set(bundle["cat_cols"])

        row_data: dict[str, Any] = {}
        for col in feature_cols:
            val = record.get(col)
            if col in num_cols:
                if isinstance(val, bool):
                    row_data[col] = 1.0 if val else 0.0
                elif val is None:
                    row_data[col] = float("nan")
                else:
                    row_data[col] = float(val)
            elif col in cat_cols:
                row_data[col] = "missing" if val is None else str(val)
            else:
                row_data[col] = val

        return pd.DataFrame([row_data], columns=feature_cols)

    def predict_and_recommend(
        self,
        customer_unique_id: str | None = None,
        order_id: str | None = None,
        include_retention_plan: bool = True,
        top_k_shap: int = 5,
        top_k_docs: int = 4,
    ) -> dict[str, Any]:
        """Run churn prediction + SHAP + MongoDB NLP lookup + Qdrant RAG retention plan."""
        t0 = time.perf_counter()
        bundle, explainer = self._ensure_model_loaded()

        record = self._fetch_serving_record(
            customer_unique_id=customer_unique_id,
            order_id=order_id,
        )
        if record is None:
            raise LookupError(
                f"No serving record found for customer_unique_id={customer_unique_id!r}, order_id={order_id!r}."
            )

        resolved_customer_id = str(record["customer_unique_id"])
        resolved_order_id = str(record.get("order_id") or record.get("latest_order_id"))

        row_df = self._build_feature_row(record, bundle)
        churn_prob = float(bundle["pipeline"].predict_proba(row_df)[0, 1])
        risk_tier = _classify_risk_tier(churn_prob, bundle.get("risk_tiers", {}))
        shap_factors = explainer.explain_row(row_df, top_k=top_k_shap)
        latest_review = self._fetch_latest_review(resolved_customer_id, resolved_order_id)

        order_val = float(record.get("total_order_value") or 0.0)
        lifetime_orders = int(record.get("lifetime_orders_count") or 1)
        lifetime_spend = float(record.get("lifetime_total_spend") or order_val)
        is_vip = lifetime_orders >= 2 or lifetime_spend >= 400.0 or order_val >= 300.0
        playbook_code, _ = _determine_policy_playbook(risk_tier, order_val, is_vip)

        retention_plan: str | None = None
        cited_sources: list[dict[str, Any]] = []
        used_provider = self.llm_selection.provider
        used_model = self.llm_selection.model_name

        if include_retention_plan:
            complaint_cat = (latest_review or {}).get("complaint_category")
            top_driver_labels = ", ".join(f["business_label"] for f in shap_factors[:3])
            rag_query = (
                f"Política de retenção cupom voucher faixa risco {risk_tier} "
                f"motivo {complaint_cat or 'atraso entrega'} "
                f"fatores {top_driver_labels} "
                f"{'cliente recorrente VIP alto ticket' if is_vip else ''} "
                f"categoria {record.get('primary_category_pt', '')} estado {record.get('customer_state', '')}"
            )
            chunks = self.retriever.retrieve(
                query=rag_query,
                top_k=top_k_docs,
                complaint_category=complaint_cat,
            )
            cited_sources = [c.to_citation_dict() for c in chunks]
            context_text = _format_chunks_for_prompt(chunks)

            profile_summary = (
                f"customer_unique_id={resolved_customer_id} | order_id={resolved_order_id} | "
                f"estado={record.get('customer_state')} | categoria={record.get('primary_category_pt')} | "
                f"valor_pedido=R$ {order_val:.2f} | itens={record.get('items_count')} | "
                f"atraso_dias={record.get('delivery_delay_days')} | "
                f"pedidos_historico={lifetime_orders} | gasto_total=R$ {lifetime_spend:.2f} | "
                f"elegivel_vip={is_vip} | playbook_referencia={playbook_code}"
            )
            shap_text = "\n".join(
                f"- {f['business_label']}: valor={f['feature_value']}, SHAP={f['shap_value']:+.4f} ({f['direction']})"
                for f in shap_factors
            )
            review_text = (
                f"nota={latest_review.get('review_score')} | sentimento={latest_review.get('sentiment_label')} "
                f"({latest_review.get('sentiment_score')}) | motivo={complaint_cat} | "
                f"texto=\"{latest_review.get('full_text')}\""
                if latest_review
                else "Sem review registrado no MongoDB."
            )

            if self.llm_selection.is_live_llm and self.llm_selection.chat_model is not None:
                try:
                    chain = (
                        RETENTION_PLAN_PROMPT
                        | self.llm_selection.chat_model
                        | StrOutputParser()
                    )
                    retention_plan = chain.invoke(
                        {
                            "customer_profile": profile_summary,
                            "shap_summary": shap_text,
                            "review_summary": review_text,
                            "context": context_text,
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    used_provider = "grounded_fallback"
                    used_model = f"fallback_after_error({type(exc).__name__})"
                    retention_plan = self._synthesize_retention_fallback(
                        record, churn_prob, risk_tier, shap_factors, latest_review, chunks
                    )
            else:
                retention_plan = self._synthesize_retention_fallback(
                    record, churn_prob, risk_tier, shap_factors, latest_review, chunks
                )

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        result = {
            "customer_unique_id": resolved_customer_id,
            "order_id": resolved_order_id,
            "model_name": bundle["model_name"],
            "churn_probability": round(churn_prob, 4),
            "risk_tier": risk_tier,
            "recommended_playbook": playbook_code,
            "is_vip_or_repeat": is_vip,
            "order_context": {
                "customer_state": record.get("customer_state"),
                "primary_category_pt": record.get("primary_category_pt"),
                "total_order_value": round(order_val, 2),
                "items_count": int(record.get("items_count") or 0),
                "delivery_delay_days": (
                    round(float(record["delivery_delay_days"]), 2)
                    if record.get("delivery_delay_days") is not None
                    else None
                ),
                "lifetime_orders_count": lifetime_orders,
            },
            "shap_top_factors": shap_factors,
            "latest_review_nlp": latest_review,
            "retention_recommendation": retention_plan,
            "cited_sources": cited_sources,
            "llm_provider": used_provider if include_retention_plan else None,
            "llm_model": used_model if include_retention_plan else None,
            "latency_ms": latency_ms,
        }

        self._log_interaction(
            {
                "endpoint": "/predict",
                "customer_unique_id": resolved_customer_id,
                "order_id": resolved_order_id,
                "churn_probability": round(churn_prob, 4),
                "risk_tier": risk_tier,
                "recommended_playbook": playbook_code,
                "complaint_category": (latest_review or {}).get("complaint_category"),
                "cited_doc_ids": [s["doc_id"] for s in cited_sources],
                "llm_provider": used_provider if include_retention_plan else None,
                "latency_ms": latency_ms,
            }
        )
        return result
