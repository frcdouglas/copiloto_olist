"""CPU-friendly complaint category classifier for Portuguese e-commerce reviews.

Uses dense multilingual embeddings (paraphrase-multilingual-MiniLM-L12-v2)
compared against rich Portuguese category prototypes, combined with light
domain-calibrated lexical boosts for unmistakable e-commerce failure modes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

COMPLAINT_PROTOTYPES: dict[str, list[str]] = {
    "delivery_delay": [
        "atraso na entrega, pedido não chegou no prazo estimado, ainda estou aguardando",
        "não recebi o produto, mercadoria não entregue, demora dos correios e transportadora",
        "prazo de entrega vencido, pedido extraviado ou parado no rastreamento há semanas",
    ],
    "wrong_or_missing_item": [
        "recebi produto errado, cor diferente, tamanho trocado ou modelo incorreto",
        "comprei dois itens e veio apenas um, faltou peça ou item na embalagem, entrega incompleta",
        "veio outro produto no lugar do que eu pedi, pedido incompleto sem todos os itens",
    ],
    "damaged_or_defective": [
        "produto chegou quebrado, amassado, danificado ou com embalagem violada",
        "produto veio com defeito de fabricação, não funciona, estragou no primeiro uso",
        "mercadoria avariada no transporte, peça quebrada, veio com problema técnico",
    ],
    "product_quality": [
        "produto de péssima qualidade, material frágil, acabamento ruim, não recomendo",
        "produto diferente da foto e da descrição anunciada, propaganda enganosa, tamanho menor",
        "não vale o preço, material muito inferior ao anunciado, decepcionado com a qualidade",
    ],
    "invoice_or_billing": [
        "não veio nota fiscal, preciso da nota fiscal do produto para garantia",
        "cobrança indevida no cartão, problema no pagamento, boleto ou estorno não realizado",
        "solicitei reembolso e devolução do dinheiro e ainda não estornaram o valor pago",
    ],
    "freight_or_price": [
        "frete muito caro, valor do frete mais caro que o próprio produto",
        "preço abusivo, paguei caro demais no frete e ainda demorou para entregar",
    ],
    "seller_or_support": [
        "péssimo atendimento da loja, vendedor não responde mensagens, suporte ineficiente",
        "pedido cancelado sem aviso pelo vendedor, falta de respeito e comunicação com o cliente",
    ],
}

# Light lexical signals grounded in Sprint 1 EDA detractor bigrams.
# Added gently (+0.12) on top of cosine similarity so semantics still dominate.
LEXICAL_BOOST_PATTERNS: dict[str, re.Pattern[str]] = {
    "delivery_delay": re.compile(
        r"\b(n[aã]o\s+receb|n[aã]o\s+cheg|n[aã]o\s+entreg|atras|aguardando|prazo\s+de\s+entrega|correios|extravio|rastre[ai]|ratrear)\w*",
        re.IGNORECASE,
    ),
    "wrong_or_missing_item": re.compile(
        r"\b(errad[oa]|trocad[oa]|faltou|faltando|incomplet[oa]|veio\s+s[oó]\s+um|comprei\s+\d+|cor\s+diferente)\w*",
        re.IGNORECASE,
    ),
    "damaged_or_defective": re.compile(
        r"\b(quebrad[oa]|amassad[oa]|avariad[oa]|danificad[oa]|defeit|n[aã]o\s+funciona|rachad[oa]|arranhad[oa])\w*",
        re.IGNORECASE,
    ),
    "product_quality": re.compile(
        r"\b(pirata|falsificad|falso|r[eé]plica|p[eé]ssima\s+qualidade|baixa\s+qualidade|gato\s+por\s+lebre|diferente\s+da\s+foto|propaganda\s+enganosa)\w*",
        re.IGNORECASE,
    ),
    "invoice_or_billing": re.compile(
        r"\b(nota\s+fiscal|nf-?e|estorno|reembolso|cobran[cç]a|fatura|boleto)\w*",
        re.IGNORECASE,
    ),
    "freight_or_price": re.compile(
        r"\b(frete\s+caro|valor\s+do\s+frete|frete\s+absurdo|frete\s+muito\s+caro)\w*",
        re.IGNORECASE,
    ),
    "seller_or_support": re.compile(
        r"\b(atendimento|vendedor\s+n[aã]o|suporte|cancelaram|cancelado\s+sem|sac|n[aã]o\s+responde)\w*",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class ComplaintPrediction:
    category: str
    confidence: float


class ComplaintClassifier:
    """Semantic prototype + domain-calibrated classifier for PT-BR review complaints."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        lexical_boost: float = 0.12,
    ) -> None:
        self.model_name = model_name
        self.lexical_boost = lexical_boost
        self.model = SentenceTransformer(model_name, device="cpu")
        self.categories = list(COMPLAINT_PROTOTYPES.keys())
        self._prototype_matrix = self._build_prototype_matrix()

    def _build_prototype_matrix(self) -> np.ndarray:
        """Compute L2-normalized centroid embedding for each complaint category."""
        centroids: list[np.ndarray] = []
        for cat in self.categories:
            embs = self.model.encode(
                COMPLAINT_PROTOTYPES[cat],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            centroid = np.mean(embs, axis=0)
            norm = np.linalg.norm(centroid)
            centroids.append(centroid / norm if norm > 0 else centroid)
        return np.vstack(centroids)

    def classify_batch(
        self,
        texts: list[str],
        sentiment_labels: list[str],
        review_scores: list[int | None],
        batch_size: int = 128,
    ) -> list[ComplaintPrediction]:
        """Classify a batch of reviews; clearly positive reviews map to positive_feedback."""
        if not texts:
            return []

        results: list[ComplaintPrediction | None] = [None] * len(texts)
        complaint_indices: list[int] = []
        complaint_texts: list[str] = []

        for idx, (txt, label, score) in enumerate(
            zip(texts, sentiment_labels, review_scores, strict=True)
        ):
            is_clearly_positive = label == "positive" and (score is None or score >= 4)
            if is_clearly_positive or not txt.strip():
                results[idx] = ComplaintPrediction(category="positive_feedback", confidence=1.0)
            else:
                complaint_indices.append(idx)
                complaint_texts.append(txt)

        if complaint_texts:
            embs = self.model.encode(
                complaint_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            sim_matrix = np.matmul(embs, self._prototype_matrix.T)

            for row_idx, (orig_idx, txt) in enumerate(
                zip(complaint_indices, complaint_texts, strict=True)
            ):
                scores = sim_matrix[row_idx].copy()
                for cat_idx, cat_name in enumerate(self.categories):
                    pattern = LEXICAL_BOOST_PATTERNS.get(cat_name)
                    if pattern and pattern.search(txt):
                        scores[cat_idx] += self.lexical_boost

                best_idx = int(np.argmax(scores))
                best_score = float(np.clip(scores[best_idx], 0.0, 1.0))
                results[orig_idx] = ComplaintPrediction(
                    category=self.categories[best_idx],
                    confidence=round(best_score, 4),
                )

        return [r for r in results if r is not None]
