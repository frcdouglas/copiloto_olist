"""Streamlit interactive demo consuming exclusively the FastAPI REST endpoints."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Copiloto de Produto e Retenção — Olist",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(ttl=60, show_spinner=False)
def api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(f"{API_BASE_URL}{path}", params=params)
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=90.0) as client:
        resp = client.post(f"{API_BASE_URL}{path}", json=payload)
        resp.raise_for_status()
        return resp.json()


def render_sidebar() -> tuple[str | None, str | None]:
    st.sidebar.title("🛡️ Copiloto Olist")
    st.sidebar.caption("ML (XGBoost + SHAP) • Deep Learning NLP • RAG (LangChain + Qdrant)")

    try:
        health = api_get("/health")
        status_ok = health.get("status") == "ok"
        if status_ok:
            st.sidebar.success("API Saudável")
        else:
            st.sidebar.warning("API Degradada")
        st.sidebar.markdown(
            f"- **Modelo ML:** `{health.get('ml_model')}`\n"
            f"- **LLM RAG:** `{health.get('llm_provider')}` (`{health.get('llm_model')}`)"
        )
        services = health.get("services", {})
        cols = st.sidebar.columns(3)
        service_labels = (("postgres", "PG"), ("mongodb", "MONGO"), ("qdrant", "QDRANT"))
        for col, (svc_key, svc_label) in zip(cols, service_labels, strict=True):
            is_up = services.get(svc_key) == "up"
            col.metric(svc_label, "UP" if is_up else "DOWN")
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Não foi possível conectar à API em `{API_BASE_URL}`.\n\nErro: {exc}")

    st.sidebar.divider()
    st.sidebar.subheader("Filtros do Painel Executivo")
    uf_options = [
        "Todos",
        "SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "ES", "GO",
        "PE", "CE", "PA", "MT", "MA", "MS", "PB", "PI", "RN", "AL", "SE",
    ]
    selected_uf = st.sidebar.selectbox("Estado (UF)", uf_options)
    category_input = st.sidebar.text_input(
        "Categoria PT (opcional)",
        placeholder="ex.: moveis_escritorio",
    ).strip()

    state_filter = None if selected_uf == "Todos" else selected_uf
    category_filter = category_input if category_input else None
    return state_filter, category_filter


def render_kpis_tab(state_filter: str | None, category_filter: str | None) -> None:
    st.header("📊 Painel Executivo de Produto, Logística e Sentimento")
    params: dict[str, Any] = {}
    if state_filter:
        params["state"] = state_filter
    if category_filter:
        params["category"] = category_filter

    try:
        data = api_get("/analytics/kpis", params=params)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Erro ao carregar KPIs da FastAPI: {exc}")
        return

    ov = data["overview"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Pedidos", f"{ov['total_orders']:,}".replace(",", "."))
    c2.metric("GMV Total", f"R$ {ov['total_gmv']:,.0f}".replace(",", "."))
    c3.metric("Taxa de Atraso", f"{ov['late_delivery_pct']:.2f}%")
    c4.metric("Risco Churn / Detração", f"{ov['churn_risk_pct']:.2f}%")
    c5.metric("Nota Média", f"{ov['avg_review_score']:.2f} / 5")

    monthly_df = pd.DataFrame(data["monthly_series"])
    if not monthly_df.empty:
        fig_m = go.Figure()
        fig_m.add_bar(
            x=monthly_df["month"],
            y=monthly_df["total_orders"],
            name="Volume de Pedidos",
            opacity=0.35,
            yaxis="y1",
        )
        fig_m.add_trace(
            go.Scatter(
                x=monthly_df["month"],
                y=monthly_df["churn_risk_pct"],
                name="Risco de Churn/Detração (%)",
                mode="lines+markers",
                line={"color": "#d62728", "width": 2.5},
                yaxis="y2",
            )
        )
        fig_m.add_trace(
            go.Scatter(
                x=monthly_df["month"],
                y=monthly_df["late_delivery_pct"],
                name="Taxa de Atraso (%)",
                mode="lines+markers",
                line={"color": "#ff7f0e", "dash": "dash", "width": 2},
                yaxis="y2",
            )
        )
        fig_m.update_layout(
            title="Evolução Mensal: Pedidos vs Atraso vs Risco de Churn/Detração",
            yaxis={"title": "Pedidos"},
            yaxis2={"title": "Taxa (%)", "overlaying": "y", "side": "right"},
            legend={"orientation": "h", "y": 1.12},
            height=400,
        )
        st.plotly_chart(fig_m, use_container_width=True)

    col_left, col_right = st.columns(2)
    cat_df = pd.DataFrame(data["top_risk_categories"])
    if not cat_df.empty:
        fig_cat = px.bar(
            cat_df.sort_values("churn_risk_pct"),
            x="churn_risk_pct",
            y="category",
            orientation="h",
            title="Top Categorias por Taxa de Risco (%)",
            labels={"churn_risk_pct": "Risco (%)", "category": "Categoria"},
            color="churn_risk_pct",
            color_continuous_scale="Reds",
        )
        fig_cat.update_layout(coloraxis_showscale=False, height=380)
        col_left.plotly_chart(fig_cat, use_container_width=True)

    comp_df = pd.DataFrame(data["nlp_complaint_distribution"])
    if not comp_df.empty:
        fig_comp = px.bar(
            comp_df.sort_values("count"),
            x="count",
            y="complaint_category",
            orientation="h",
            title="Distribuição de Reclamações Classificadas via Deep Learning NLP (MongoDB)",
            labels={"count": "Reviews", "complaint_category": "Motivo"},
            color="count",
            color_continuous_scale="Oranges",
        )
        fig_comp.update_layout(coloraxis_showscale=False, height=380)
        col_right.plotly_chart(fig_comp, use_container_width=True)

    col_s1, col_s2 = st.columns(2)
    state_df = pd.DataFrame(data["top_risk_states"])
    if not state_df.empty:
        col_s1.subheader("Top Estados (UF) por Risco")
        col_s1.dataframe(state_df, use_container_width=True, hide_index=True)

    sent_df = pd.DataFrame(data["nlp_sentiment_distribution"])
    if not sent_df.empty:
        fig_sent = px.pie(
            sent_df,
            names="sentiment",
            values="count",
            title="Sentimento dos Reviews em Português (DistilBERT)",
            color="sentiment",
            color_discrete_map={"positive": "#2ca02c", "neutral": "#7f7f7f", "negative": "#d62728"},
            hole=0.45,
        )
        fig_sent.update_layout(height=360)
        col_s2.plotly_chart(fig_sent, use_container_width=True)


def render_predict_tab() -> None:
    st.header("🎯 Diagnóstico de Churn, Explicabilidade SHAP e Plano de Retenção (RAG)")

    samples: list[dict[str, Any]] = []
    try:
        samples = api_get("/analytics/sample-orders", params={"limit": 12}).get("samples", [])
    except Exception:  # noqa: BLE001
        samples = []

    col_sel, col_man = st.columns([2, 1])
    selected_order_id = ""
    if samples:
        labels = [
            f"[{'ALTO RISCO' if s['is_churn_risk'] == 1 else 'SAUDÁVEL'}] "
            f"{s['order_id'][:12]}... | UF={s['customer_state']} | {s['primary_category_pt']} | "
            f"R$ {s['total_order_value']:.2f} | atraso={s['delivery_delay_days']}d | {s['complaint_category']}"
            for s in samples
        ]
        chosen_idx = col_sel.selectbox(
            "Escolha um pedido real do conjunto Holdout para demonstrar:",
            range(len(samples)),
            format_func=lambda i: labels[i],
        )
        selected_order_id = samples[chosen_idx]["order_id"]

    manual_id = col_man.text_input(
        "Ou informe order_id / customer_unique_id manual:",
        value="",
        placeholder="Cole um ID da Olist",
    ).strip()

    include_rag = st.checkbox("Gerar plano de retenção personalizado via RAG (Qdrant + LLM)", value=True)

    if st.button("Executar Diagnóstico & Plano de Retenção", type="primary"):
        payload: dict[str, Any] = {"include_retention_plan": include_rag, "top_k_shap": 6, "top_k_docs": 4}
        if manual_id:
            payload["order_id"] = manual_id
        else:
            payload["order_id"] = selected_order_id

        with st.spinner("Consultando PostgreSQL, XGBoost + SHAP, MongoDB NLP e Qdrant RAG..."):
            try:
                res = api_post("/predict", payload)
            except httpx.HTTPStatusError as exc:
                # If manual_id wasn't found as order_id, try automatically as customer_unique_id
                if manual_id and exc.response.status_code == 404:
                    try:
                        res = api_post(
                            "/predict",
                            {"customer_unique_id": manual_id, "include_retention_plan": include_rag},
                        )
                    except Exception as inner_exc:  # noqa: BLE001
                        st.error(f"Registro não encontrado: {inner_exc}")
                        return
                else:
                    st.error(f"Erro na API: {exc.response.text}")
                    return
            except Exception as exc:  # noqa: BLE001
                st.error(f"Falha ao chamar /predict: {exc}")
                return

        prob_pct = res["churn_probability"] * 100
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Probabilidade de Churn/Detração", f"{prob_pct:.1f}%")
        m2.metric("Faixa de Risco", res["risk_tier"].upper())
        m3.metric("Playbook Elegível", res["recommended_playbook"])
        m4.metric("VIP / Recorrente", "Sim" if res["is_vip_or_repeat"] else "Não")

        col_shap, col_rev = st.columns([3, 2])
        shap_df = pd.DataFrame(res["shap_top_factors"])
        if not shap_df.empty:
            shap_df = shap_df.sort_values("shap_value")
            fig_shap = px.bar(
                shap_df,
                x="shap_value",
                y="business_label",
                orientation="h",
                color="direction",
                color_discrete_map={"increases_risk": "#d62728", "decreases_risk": "#1f77b4"},
                title=f"Principais Fatores SHAP ({res['model_name']})",
                labels={"shap_value": "Impacto SHAP (log-odds)", "business_label": "Fator"},
                hover_data=["feature_value"],
            )
            fig_shap.update_layout(height=360, showlegend=False)
            col_shap.plotly_chart(fig_shap, use_container_width=True)

        ctx = res["order_context"]
        col_rev.subheader("Contexto do Pedido & Último Review (MongoDB)")
        col_rev.markdown(
            f"- **Pedido:** `{res['order_id']}`\n"
            f"- **Cliente:** `{res['customer_unique_id']}`\n"
            f"- **UF / Categoria:** `{ctx['customer_state']}` • `{ctx['primary_category_pt']}`\n"
            f"- **Valor / Itens:** R$ {ctx['total_order_value']:.2f} ({ctx['items_count']} item(ns))\n"
            f"- **Atraso vs Prazo:** `{ctx['delivery_delay_days']}` dias"
        )
        rev = res.get("latest_review_nlp")
        if rev:
            col_rev.info(
                f"**Nota:** {rev.get('review_score')}/5 | "
                f"**Sentimento NLP:** `{rev.get('sentiment_label')}` ({rev.get('sentiment_score')}) | "
                f"**Motivo:** `{rev.get('complaint_category')}`\n\n"
                f"\"{rev.get('full_text') or 'Sem comentário textual.'}\""
            )

        if res.get("retention_recommendation"):
            st.divider()
            st.subheader(
                f"🤖 Plano Personalizado de Retenção "
                f"({res.get('llm_provider')} / {res.get('llm_model')} • {res['latency_ms']:.0f}ms)"
            )
            st.markdown(res["retention_recommendation"])

            with st.expander("📚 Fontes Corporativas Recuperadas do Qdrant"):
                for src in res.get("cited_sources", []):
                    st.markdown(
                        f"**[{src['doc_id']}] {src['title']}** — *{src['section']}* "
                        f"(score `{src['relevance_score']:.3f}`)\n\n> {src['excerpt']}"
                    )


def render_copilot_tab() -> None:
    st.header("💬 Copiloto de Inteligência de Produto (Chat RAG)")
    st.caption(
        "Faça perguntas abertas cruzando a base documental corporativa (Qdrant) com os KPIs reais "
        "do PostgreSQL e os clusters de reclamação NLP do MongoDB."
    )

    presets = [
        "Quais os principais problemas relatados em entregas atrasadas e qual política de voucher devemos aplicar?",
        "Como o time de produto deve priorizar o problema de pedidos multi-item e entregas parciais?",
        "Quando um seller deve sofrer auditoria de qualidade ou bloqueio preventivo?",
        "Qual o contorno conhecido para reclamações de Nota Fiscal ausente (SYNC-NF-404)?",
    ]
    cols_p = st.columns(2)
    for i, preset in enumerate(presets):
        if cols_p[i % 2].button(preset, key=f"preset_{i}", use_container_width=True):
            st.session_state["pending_question"] = preset

    col_f1, col_f2 = st.columns([2, 1])
    complaint_filter = col_f1.selectbox(
        "Filtro opcional por categoria de reclamação NLP:",
        [
            "Todos",
            "delivery_delay",
            "wrong_or_missing_item",
            "damaged_or_defective",
            "product_quality",
            "invoice_or_billing",
            "freight_or_price",
            "seller_or_support",
        ],
    )
    top_k = col_f2.slider("Chunks recuperados (top_k)", min_value=2, max_value=8, value=4)

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Fontes citadas (Qdrant)"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"- **[{s['doc_id']}] {s['section']}** (score `{s['relevance_score']:.3f}`): {s['excerpt']}"
                        )

    user_prompt = st.chat_input("Pergunte ao Copiloto de Produto e Retenção...")
    question = st.session_state.pop("pending_question", None) or user_prompt

    if question:
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"), st.spinner("Consultando Qdrant, bancos e LLM..."):
            try:
                resp = api_post(
                    "/copilot/ask",
                    {
                        "question": question,
                        "complaint_filter": None if complaint_filter == "Todos" else complaint_filter,
                        "top_k": top_k,
                        "include_data_snapshot": True,
                    },
                )
                answer_md = (
                    f"{resp['answer']}\n\n"
                    f"<sub>Provedor: `{resp['llm_provider']}` (`{resp['llm_model']}`) • "
                    f"Latência: `{resp['latency_ms']:.0f} ms`</sub>"
                )
                st.markdown(answer_md, unsafe_allow_html=True)
                with st.expander("Fontes citadas (Qdrant)"):
                    for s in resp.get("cited_sources", []):
                        st.markdown(
                            f"- **[{s['doc_id']}] {s['section']}** (score `{s['relevance_score']:.3f}`): {s['excerpt']}"
                        )
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": answer_md,
                        "sources": resp.get("cited_sources", []),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erro ao consultar /copilot/ask: {exc}")


def main() -> None:
    state_filter, category_filter = render_sidebar()
    tab_kpis, tab_predict, tab_chat = st.tabs(
        ["📊 Painel Executivo (KPIs)", "🎯 Diagnóstico & Retenção (ML + SHAP + RAG)", "💬 Chat Copiloto (RAG)"]
    )
    with tab_kpis:
        render_kpis_tab(state_filter, category_filter)
    with tab_predict:
        render_predict_tab()
    with tab_chat:
        render_copilot_tab()


if __name__ == "__main__":
    main()
