"""CPU-optimized Transformer sentiment & complaint enrichment pipeline on MongoDB.

Processes unstructured Portuguese reviews in MongoDB (`order_reviews`) in
length-sorted batches with incremental checkpoints (`nlp_processed: true`),
allowing safe pause/resume on CPU-only hardware.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import UTC, datetime
from typing import Any

import torch
from pymongo import MongoClient, UpdateOne
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config.settings import get_settings
from src.nlp.complaint_classifier import ComplaintClassifier

LABEL_NORMALIZATION = {
    "positive": "positive",
    "pos": "positive",
    "label_2": "positive",
    "neutral": "neutral",
    "neu": "neutral",
    "label_1": "neutral",
    "negative": "negative",
    "neg": "negative",
    "label_0": "negative",
}


class SentimentAnalyzer:
    """Batched PyTorch/Hugging Face sentiment analyzer tuned for CPU throughput."""

    def __init__(self, model_name: str, max_length: int = 128) -> None:
        self.model_name = model_name
        self.max_length = max_length
        # Keep PyTorch CPU threads matched to physical cores without oversubscription
        cpu_count = os.cpu_count() or 4
        torch.set_num_threads(max(1, min(cpu_count, 8)))

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.id2label = self._resolve_labels()

    def _resolve_labels(self) -> dict[int, str]:
        raw = self.model.config.id2label
        resolved: dict[int, str] = {}
        for idx, name in raw.items():
            key = str(name).strip().lower()
            resolved[int(idx)] = LABEL_NORMALIZATION.get(key, key)
        return resolved

    def predict_batch(self, texts: list[str], batch_size: int = 64) -> list[dict[str, Any]]:
        """Run length-sorted batched inference on CPU and restore original order."""
        if not texts:
            return []

        indexed = sorted(enumerate(texts), key=lambda pair: len(pair[1]))
        outputs: list[dict[str, Any] | None] = [None] * len(texts)

        with torch.inference_mode():
            for start in range(0, len(indexed), batch_size):
                batch_pairs = indexed[start : start + batch_size]
                batch_texts = [t for _, t in batch_pairs]

                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

                for (orig_idx, _), prob_vec in zip(batch_pairs, probs, strict=True):
                    prob_map = {
                        self.id2label[i]: round(float(p), 4)
                        for i, p in enumerate(prob_vec)
                    }
                    label = max(prob_map, key=lambda k: prob_map[k])
                    # Continuous polarity score in [0.0, 1.0]: 0=negative, 0.5=neutral, 1=positive
                    pos_p = prob_map.get("positive", 0.0)
                    neu_p = prob_map.get("neutral", 0.0)
                    sentiment_score = round(float(pos_p + 0.5 * neu_p), 4)

                    outputs[orig_idx] = {
                        "sentiment_label": label,
                        "sentiment_score": sentiment_score,
                        "sentiment_probs": prob_map,
                    }

        return [o for o in outputs if o is not None]


def run_nlp_enrichment(
    limit: int | None = None,
    batch_size: int = 64,
    chunk_size: int = 512,
    reprocess: bool = False,
    sentiment_model: str | None = None,
    embedding_model: str | None = None,
) -> dict[str, Any]:
    """Enrich MongoDB order_reviews documents with sentiment and complaint categories."""
    settings = get_settings()
    sent_model_name = sentiment_model or settings.nlp_sentiment_model
    emb_model_name = embedding_model or settings.nlp_embedding_model

    client: MongoClient[dict[str, Any]] = MongoClient(
        settings.mongo_uri, serverSelectionTimeoutMS=5000
    )
    client.admin.command("ping")
    collection = client[settings.mongo_db]["order_reviews"]

    if reprocess:
        reset_res = collection.update_many(
            {"has_text": True},
            {"$set": {"nlp_processed": False}},
        )
        print(f"[NLP] Reset nlp_processed flag on {reset_res.modified_count:,} reviews.")

    query: dict[str, Any] = {"has_text": True, "nlp_processed": {"$ne": True}}

    pending_total = collection.count_documents(query)
    target_total = min(pending_total, limit) if limit is not None else pending_total
    print(
        f"[NLP] Pending text reviews: {pending_total:,} | Target this run: {target_total:,}"
    )
    if target_total == 0:
        print("[NLP] Nothing to process. Use --reprocess to recompute existing records.")
        client.close()
        return {"processed": 0, "elapsed_seconds": 0.0}

    print(f"[NLP] Loading sentiment model on CPU: {sent_model_name}")
    t_load = time.perf_counter()
    sentiment_analyzer = SentimentAnalyzer(sent_model_name)
    print(f"[NLP] Loading complaint classifier on CPU: {emb_model_name}")
    complaint_classifier = ComplaintClassifier(emb_model_name)
    print(f"[NLP] Models loaded in {time.perf_counter() - t_load:.2f}s")

    t_start = time.perf_counter()
    processed = 0
    label_counts: dict[str, int] = {"positive": 0, "neutral": 0, "negative": 0}
    category_counts: dict[str, int] = {}

    projection = {
        "_id": 1,
        "full_text": 1,
        "review_score": 1,
    }

    while processed < target_total:
        fetch_n = min(chunk_size, target_total - processed)
        # Re-querying pending docs keeps checkpoints rock-solid without cursor timeouts
        docs = list(collection.find(query, projection).limit(fetch_n))
        if not docs:
            break

        texts = [str(d.get("full_text", "")) for d in docs]
        scores = [d.get("review_score") for d in docs]

        sent_preds = sentiment_analyzer.predict_batch(texts, batch_size=batch_size)
        sent_labels = [p["sentiment_label"] for p in sent_preds]
        comp_preds = complaint_classifier.classify_batch(
            texts,
            sentiment_labels=sent_labels,
            review_scores=scores,
            batch_size=max(batch_size, 128),
        )

        now = datetime.now(UTC)
        bulk_ops: list[UpdateOne] = []
        for doc, s_pred, c_pred in zip(docs, sent_preds, comp_preds, strict=True):
            label = s_pred["sentiment_label"]
            label_counts[label] = label_counts.get(label, 0) + 1
            category_counts[c_pred.category] = category_counts.get(c_pred.category, 0) + 1

            enrichment = {
                "sentiment_label": label,
                "sentiment_score": s_pred["sentiment_score"],
                "sentiment_probs": s_pred["sentiment_probs"],
                "sentiment_model": sent_model_name,
                "complaint_category": c_pred.category,
                "complaint_confidence": c_pred.confidence,
                "complaint_model": emb_model_name,
                "processed_at": now,
            }
            bulk_ops.append(
                UpdateOne(
                    {"_id": doc["_id"]},
                    {"$set": {"nlp_processed": True, "nlp_enrichment": enrichment}},
                )
            )

        if bulk_ops:
            collection.bulk_write(bulk_ops, ordered=False)

        processed += len(docs)
        elapsed = time.perf_counter() - t_start
        rate = processed / max(elapsed, 0.001)
        remaining_s = (target_total - processed) / max(rate, 0.001)
        print(
            f"  [NLP] {processed:>6,}/{target_total:,} "
            f"({100.0 * processed / target_total:5.1f}%) | "
            f"{rate:5.1f} docs/s | ETA: {remaining_s / 60:.1f} min",
            flush=True,
        )

    total_elapsed = time.perf_counter() - t_start
    print("\n=== NLP Enrichment Summary ===")
    print(f"  Processed reviews : {processed:,} in {total_elapsed:.1f}s ({processed / max(total_elapsed, 0.1):.1f} docs/s)")
    print(f"  Sentiments        : {label_counts}")
    print(f"  Categories        : {dict(sorted(category_counts.items(), key=lambda kv: -kv[1]))}")

    client.close()
    return {
        "processed": processed,
        "elapsed_seconds": round(total_elapsed, 2),
        "sentiments": label_counts,
        "categories": category_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CPU-optimized Transformer sentiment & complaint classification on MongoDB."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of reviews to process (great for quick CPU benchmarks).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Inference batch size for PyTorch CPU forward pass.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="MongoDB checkpoint write chunk size.",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Reprocess already-enriched reviews (note: only use with full pass).",
    )
    parser.add_argument(
        "--sentiment-model",
        type=str,
        default=None,
        help="Override Hugging Face sentiment model ID.",
    )
    args = parser.parse_args()

    if args.reprocess and args.limit is not None:
        raise ValueError("Avoid combining --reprocess with --limit (would re-query same docs).")

    run_nlp_enrichment(
        limit=args.limit,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        reprocess=args.reprocess,
        sentiment_model=args.sentiment_model,
    )


if __name__ == "__main__":
    main()
