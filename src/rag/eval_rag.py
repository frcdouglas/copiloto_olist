"""Automated RAG evaluation (Golden Set Hit Rate@k + MRR) and E2E Copilot smoke test."""

from __future__ import annotations

import json
from dataclasses import dataclass

import psycopg

from src.config.settings import get_settings
from src.rag.copilot_chain import ProductCopilotService
from src.rag.retriever import KnowledgeBaseRetriever


@dataclass(frozen=True)
class GoldenQuery:
    question: str
    expected_doc_ids: tuple[str, ...]
    complaint_filter: str | None = None


GOLDEN_SET: tuple[GoldenQuery, ...] = (
    GoldenQuery(
        question="Qual o cupom máximo de desconto para cliente de alto risco com pedido acima de R$ 400?",
        expected_doc_ids=("POL-RET-001", "POL-VIP-008"),
    ),
    GoldenQuery(
        question="Qual o protocolo operacional quando um pedido atrasa entre 3 e 5 dias após o prazo estimado?",
        expected_doc_ids=("MAN-LOG-002",),
        complaint_filter="delivery_delay",
    ),
    GoldenQuery(
        question="Como lidar com entregas no Rio de Janeiro que têm alta taxa de atraso e restrição dos Correios?",
        expected_doc_ids=("MAN-LOG-002",),
    ),
    GoldenQuery(
        question="O cliente comprou 3 itens mas recebeu apenas 1 pacote. Qual o fluxo obrigatório antes de abrir extravio?",
        expected_doc_ids=("POL-TRK-003", "FAQ-SYS-005"),
        complaint_filter="wrong_or_missing_item",
    ),
    GoldenQuery(
        question="Quando aplicar política Keep-or-Discard sem exigir devolução física de item quebrado?",
        expected_doc_ids=("POL-TRK-003",),
        complaint_filter="damaged_or_defective",
    ),
    GoldenQuery(
        question="O que fazer se um cliente relatar que recebeu um produto falsificado ou pirata?",
        expected_doc_ids=("POL-TRK-003", "PBK-SEL-004"),
        complaint_filter="product_quality",
    ),
    GoldenQuery(
        question="Quando um seller deve sofrer bloqueio preventivo ou auditoria de catálogo por qualidade?",
        expected_doc_ids=("PBK-SEL-004",),
    ),
    GoldenQuery(
        question="Qual o contorno conhecido para o bug SYNC-NF-404 quando a nota fiscal não foi enviada ao cliente?",
        expected_doc_ids=("FAQ-SYS-005",),
        complaint_filter="invoice_or_billing",
    ),
    GoldenQuery(
        question="Qual o prazo de estorno no cartão de crédito e no boleto após cancelamento?",
        expected_doc_ids=("FAQ-SYS-005",),
    ),
    GoldenQuery(
        question="Qual o SLA de abordagem de CS para clientes classificados como alto risco e qual template usar?",
        expected_doc_ids=("GUI-COM-006",),
    ),
    GoldenQuery(
        question="Quais são as iniciativas P0 e P1 priorizadas pelo time de Produto com base na EDA e no NLP?",
        expected_doc_ids=("MAT-PRD-007",),
    ),
    GoldenQuery(
        question="Quais critérios definem um cliente VIP ou recorrente e qual o limite de reenvio antecipado Trust First?",
        expected_doc_ids=("POL-VIP-008",),
    ),
)


def evaluate_retrieval(top_k: int = 5) -> dict[str, float]:
    """Compute Hit Rate@1, Hit Rate@3, Hit Rate@5, and MRR against the 12-query golden set."""
    retriever = KnowledgeBaseRetriever()
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    reciprocal_ranks: list[float] = []

    print("=== RAG Retrieval Evaluation (Golden Set: 12 queries) ===")
    for idx, item in enumerate(GOLDEN_SET, start=1):
        chunks = retriever.retrieve(
            query=item.question,
            top_k=top_k,
            complaint_category=item.complaint_filter,
        )
        retrieved_ids = [c.doc_id for c in chunks]
        first_rank = next(
            (pos for pos, doc_id in enumerate(retrieved_ids, start=1) if doc_id in item.expected_doc_ids),
            None,
        )
        if first_rank == 1:
            hits_at_1 += 1
        if first_rank is not None and first_rank <= 3:
            hits_at_3 += 1
        if first_rank is not None and first_rank <= 5:
            hits_at_5 += 1
        rr = 1.0 / first_rank if first_rank is not None else 0.0
        reciprocal_ranks.append(rr)

        status = f"HIT@{first_rank}" if first_rank else "MISS"
        print(
            f"  [{idx:02d}] {status:<6} | expected={list(item.expected_doc_ids)} | "
            f"top3={retrieved_ids[:3]}"
        )

    n = len(GOLDEN_SET)
    metrics = {
        "queries": n,
        "hit_rate_at_1": round(hits_at_1 / n, 4),
        "hit_rate_at_3": round(hits_at_3 / n, 4),
        "hit_rate_at_5": round(hits_at_5 / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
    }
    print(f"\nSummary Metrics: {json.dumps(metrics)}")
    return metrics


def run_e2e_smoke_test() -> None:
    """Run full predict_and_recommend on a real high-risk late order with a MongoDB text review."""
    settings = get_settings()
    with psycopg.connect(settings.postgres_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT m.order_id, m.customer_unique_id
            FROM gold.mart_churn_features m
            INNER JOIN silver.order_nlp_signals nlp ON m.order_id = nlp.order_id
            WHERE m.dataset_split = 'test'
              AND m.is_churn_risk = 1
              AND m.delivery_delay_days > 5
              AND nlp.sentiment_label = 'negative'
            ORDER BY m.total_order_value DESC
            LIMIT 1;
            """
        )
        row = cur.fetchone()

    if not row:
        print("\n[Smoke Test] No matching test order found.")
        return

    sample_order_id, sample_customer_id = row
    service = ProductCopilotService()

    print(f"\n=== E2E Copilot Smoke Test (order_id={sample_order_id}) ===")
    pred = service.predict_and_recommend(order_id=sample_order_id, include_retention_plan=True)
    print(f"  Customer ID      : {sample_customer_id}")
    print(f"  Churn Probability: {pred['churn_probability'] * 100:.2f}% ({pred['risk_tier']})")
    print(f"  Playbook         : {pred['recommended_playbook']} (VIP={pred['is_vip_or_repeat']})")
    print(f"  Latency          : {pred['latency_ms']:.1f}ms (provider={pred['llm_provider']})")
    print("  Top SHAP Factors :")
    for f in pred["shap_top_factors"][:3]:
        print(f"    - {f['business_label']}: val={f['feature_value']} | SHAP={f['shap_value']:+.4f}")
    if pred["latest_review_nlp"]:
        rev = pred["latest_review_nlp"]
        print(
            f"  MongoDB Review   : score={rev['review_score']} | {rev['sentiment_label']} | "
            f"{rev['complaint_category']} | \"{rev['full_text'][:100]}\""
        )
    print("  Cited Policies   :", [s["doc_id"] for s in pred["cited_sources"]])
    print("\n--- Retention Plan Preview ---")
    print(pred["retention_recommendation"])


if __name__ == "__main__":
    evaluate_retrieval()
    run_e2e_smoke_test()
