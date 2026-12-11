"""SHAP TreeExplainer wrapper translating model attributions to business factors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUSINESS_FEATURE_LABELS: dict[str, str] = {
    "delivery_delay_days": "Atraso na entrega vs prazo estimado (dias)",
    "actual_delivery_days": "Tempo total de entrega (dias)",
    "estimated_delivery_days": "Prazo estimado de entrega (dias)",
    "carrier_handoff_days": "Tempo até postagem na transportadora (dias)",
    "approval_hours": "Tempo de aprovação do pagamento (horas)",
    "is_late_delivery": "Pedido entregue com atraso",
    "items_count": "Quantidade de itens no pedido",
    "distinct_sellers_count": "Quantidade de vendedores no pedido",
    "distinct_products_count": "Quantidade de produtos distintos",
    "total_items_price": "Valor total dos itens (R$)",
    "total_freight_value": "Valor total do frete (R$)",
    "total_order_value": "Valor total do pedido (R$)",
    "freight_to_price_ratio": "Proporção frete / preço do produto",
    "distance_km": "Distância cliente ↔ vendedor (km)",
    "is_same_state": "Compra dentro do mesmo estado (UF)",
    "avg_product_weight_g": "Peso médio do produto (g)",
    "avg_product_volume_cm3": "Volume médio do produto (cm³)",
    "avg_product_photos_qty": "Quantidade média de fotos do anúncio",
    "avg_product_description_length": "Tamanho da descrição do anúncio",
    "payment_methods_count": "Quantidade de meios de pagamento",
    "max_payment_installments": "Número máximo de parcelas",
    "total_payment_value": "Valor total pago (R$)",
    "purchase_day_of_week": "Dia da semana da compra",
    "purchase_hour": "Hora da compra",
    "customer_prior_orders_count": "Pedidos anteriores do cliente",
    "customer_days_since_last_order": "Recência desde último pedido (dias)",
    "customer_prior_total_spend": "Gasto histórico acumulado do cliente (R$)",
    "customer_prior_avg_spend": "Ticket médio histórico do cliente (R$)",
    "customer_prior_90d_spend": "Gasto do cliente nos últimos 90 dias (R$)",
    "customer_spend_delta_vs_prior_avg": "Variação de gasto vs média histórica (R$)",
    "customer_prior_detractor_rate": "Taxa histórica de detração do cliente",
    "customer_prior_avg_sentiment_score": "Sentimento médio histórico do cliente (NLP)",
    "seller_prior_orders_count": "Volume histórico de pedidos do vendedor",
    "seller_prior_90d_orders_count": "Volume do vendedor nos últimos 90 dias",
    "seller_prior_late_rate": "Taxa histórica de atraso do vendedor",
    "seller_prior_avg_delay_days": "Atraso médio histórico do vendedor (dias)",
    "seller_prior_detractor_rate": "Taxa histórica de detratores do vendedor",
    "seller_prior_avg_sentiment_score": "Sentimento médio histórico do vendedor (NLP)",
    "seller_prior_negative_nlp_rate": "Taxa histórica de reviews negativos do vendedor (NLP)",
    "category_prior_orders_count": "Volume histórico da categoria",
    "category_prior_late_rate": "Taxa histórica de atraso da categoria",
    "category_prior_detractor_rate": "Taxa histórica de detratores da categoria",
    "category_prior_avg_sentiment_score": "Sentimento médio histórico da categoria (NLP)",
}


def humanize_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names (num__/cat__) into PT-BR labels."""
    if raw_name.startswith("num__"):
        base = raw_name[5:]
        return BUSINESS_FEATURE_LABELS.get(base, base)
    if raw_name.startswith("cat__"):
        rest = raw_name[5:]
        prefixes = {
            "customer_state_": "Estado do cliente",
            "seller_state_": "Estado do vendedor",
            "primary_category_pt_": "Categoria do produto",
            "primary_payment_type_": "Meio de pagamento",
        }
        for prefix, label in prefixes.items():
            if rest.startswith(prefix):
                return f"{label}: {rest[len(prefix):]}"
        return rest
    return BUSINESS_FEATURE_LABELS.get(raw_name, raw_name)


class ChurnShapExplainer:
    """Computes local and global SHAP attributions for a fitted tree pipeline."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        self.feature_names = list(self.preprocessor.get_feature_names_out())
        self.explainer = shap.TreeExplainer(self.model)

    def _transform_dense(self, X: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor.transform(X)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        return np.asarray(transformed, dtype=np.float64)

    def _extract_positive_shap(self, shap_values: Any) -> np.ndarray:
        arr = np.asarray(shap_values)
        if isinstance(shap_values, list):
            arr = np.asarray(shap_values[-1])
        elif arr.ndim == 3:
            # Binary classification returning shape (n_samples, n_features, 2)
            arr = arr[:, :, 1]
        return arr

    def explain_row(self, row_df: pd.DataFrame, top_k: int = 5) -> list[dict[str, Any]]:
        """Return top-k SHAP risk drivers for a single-row DataFrame."""
        if len(row_df) != 1:
            raise ValueError(f"Expected single-row DataFrame, got {len(row_df)} rows.")

        X_dense = self._transform_dense(row_df)
        raw_shap = self.explainer.shap_values(X_dense)
        shap_row = self._extract_positive_shap(raw_shap)[0]

        ranked_idx = np.argsort(np.abs(shap_row))[::-1][:top_k]
        factors: list[dict[str, Any]] = []
        raw_row = row_df.iloc[0]

        for idx in ranked_idx:
            feat_name = self.feature_names[idx]
            shap_val = float(shap_row[idx])
            base_col = feat_name[5:] if feat_name.startswith(("num__", "cat__")) else feat_name

            raw_val: Any
            if base_col in raw_row.index:
                val = raw_row[base_col]
                raw_val = None if pd.isna(val) else (float(val) if isinstance(val, (np.floating, float)) else val)
            else:
                raw_val = round(float(X_dense[0, idx]), 4)

            factors.append(
                {
                    "feature": feat_name,
                    "business_label": humanize_feature_name(feat_name),
                    "feature_value": raw_val,
                    "shap_value": round(shap_val, 4),
                    "direction": "increases_risk" if shap_val >= 0 else "decreases_risk",
                }
            )
        return factors

    def save_global_summary_plot(
        self,
        X_sample: pd.DataFrame,
        output_path: Path,
        max_display: int = 15,
    ) -> list[dict[str, Any]]:
        """Generate and save a global SHAP beeswarm plot and return top mean |SHAP| features."""
        X_dense = self._transform_dense(X_sample)
        raw_shap = self.explainer.shap_values(X_dense)
        shap_matrix = self._extract_positive_shap(raw_shap)

        display_names = [humanize_feature_name(f) for f in self.feature_names]
        output_path.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(11, 6.5))
        shap.summary_plot(
            shap_matrix,
            features=X_dense,
            feature_names=display_names,
            max_display=max_display,
            show=False,
        )
        plt.title("Importância Global SHAP — Fatores de Risco de Churn / Detração (Olist)", fontsize=12)
        plt.tight_layout()
        plt.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close()

        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:max_display]
        return [
            {
                "feature": self.feature_names[i],
                "business_label": display_names[i],
                "mean_abs_shap": round(float(mean_abs[i]), 4),
            }
            for i in top_idx
        ]
