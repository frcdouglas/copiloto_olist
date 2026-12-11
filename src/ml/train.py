"""Official Sprint 2 training pipeline: Benchmark + MLflow Tracking + SHAP Export.

Loads anti-leakage features from PostgreSQL `gold.mart_churn_features`, trains
and compares LogisticRegression (baseline), XGBoost, and LightGBM across strict
out-of-time splits (`train`, `val`, `test`), tracks runs/plots in MLflow, and
persists the champion model artifact bundle for Sprint 3/4 serving.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine, text
from xgboost import XGBClassifier

from src.config.settings import get_settings
from src.ml.explainer import ChurnShapExplainer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "data" / "models"
PLOTS_DIR = PROJECT_ROOT / "docs" / "images"

TARGET_COL = "is_churn_risk"
DROP_COLS = [
    "order_id",
    "customer_unique_id",
    "primary_seller_id",
    "order_purchase_timestamp",
    "purchase_month",
    "dataset_split",
    "primary_category_en",
    TARGET_COL,
]
BOOL_COLS = ["is_same_state", "is_late_delivery"]


def load_feature_store() -> pd.DataFrame:
    """Load gold.mart_churn_features from PostgreSQL."""
    settings = get_settings()
    engine = create_engine(settings.postgres_sqlalchemy_url, pool_pre_ping=True)
    with engine.connect() as conn:
        return pd.read_sql_query(text("SELECT * FROM gold.mart_churn_features;"), conn)


def prepare_features(
    df: pd.DataFrame,
    include_nlp: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Normalize dtypes cleanly across pandas 2.x/3.x and partition num/cat features."""
    work = df.copy()
    for col in BOOL_COLS:
        if col in work.columns:
            work[col] = work[col].map({True: 1.0, False: 0.0}).astype("float64")

    nlp_cols = [c for c in work.columns if "sentiment" in c or "nlp" in c]
    drop_set = set(DROP_COLS)
    if not include_nlp:
        drop_set.update(nlp_cols)

    candidate_cols = [c for c in work.columns if c not in drop_set]
    train_mask = work["dataset_split"] == "train"
    empty_in_train = [c for c in candidate_cols if work.loc[train_mask, c].isna().all()]
    feature_cols = [c for c in candidate_cols if c not in empty_in_train]

    cat_cols = [
        c
        for c in feature_cols
        if pd.api.types.is_string_dtype(work[c])
        or pd.api.types.is_object_dtype(work[c])
        or isinstance(work[c].dtype, pd.CategoricalDtype)
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    for col in num_cols:
        work[col] = pd.to_numeric(work[col], errors="raise").astype("float64")
    for col in cat_cols:
        work[col] = work[col].astype("object").fillna("missing")

    return work, feature_cols, num_cols, cat_cols


def find_best_threshold(y_true: pd.Series, probs: np.ndarray) -> float:
    """Select probability threshold maximizing F1 on the validation split."""
    best_t = 0.50
    best_f1 = -1.0
    for t in np.linspace(0.20, 0.80, 61):
        score = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 3)


def evaluate_predictions(
    y_true: pd.Series,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute business and ML evaluation metrics."""
    preds = (probs >= threshold).astype(int)
    top20_cutoff = np.quantile(probs, 0.80)
    top10_cutoff = np.quantile(probs, 0.90)
    positives = max(int(y_true.sum()), 1)

    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "recall_top20": round(float(y_true[probs >= top20_cutoff].sum() / positives), 4),
        "recall_top10": round(float(y_true[probs >= top10_cutoff].sum() / positives), 4),
    }


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=20,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ],
        sparse_threshold=0.0,
    )


def configure_mlflow(experiment_name: str = "olist-churn-prediction") -> str:
    """Use local SQLite MLflow store so training always logs cleanly offline."""
    db_path = PROJECT_ROOT / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def train_and_evaluate(
    include_nlp: bool = True,
    run_tag: str = "with_nlp",
    export_champion: bool = True,
) -> dict[str, Any]:
    """Run full benchmark, track in MLflow, generate SHAP plot, and export champion."""
    tracking_uri = configure_mlflow()
    print(f"[ML] MLflow tracking URI: {tracking_uri}")

    raw_df = load_feature_store()
    df, feature_cols, num_cols, cat_cols = prepare_features(raw_df, include_nlp=include_nlp)
    active_nlp_cols = [c for c in feature_cols if "sentiment" in c or "nlp" in c]

    train_df = df[df["dataset_split"] == "train"]
    val_df = df[df["dataset_split"] == "val"]
    test_df = df[df["dataset_split"] == "test"]

    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL].astype(int)
    X_val, y_val = val_df[feature_cols], val_df[TARGET_COL].astype(int)
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL].astype(int)

    print(
        f"[ML] Dataset ({run_tag}): train={len(X_train):,}, val={len(X_val):,}, test={len(X_test):,} | "
        f"features={len(feature_cols)} (num={len(num_cols)}, cat={len(cat_cols)}, nlp={len(active_nlp_cols)})"
    )

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    base_preprocessor = build_preprocessor(num_cols, cat_cols)

    candidates: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=350,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=30,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
    }

    summary_rows: list[dict[str, Any]] = []
    fitted_pipes: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}

    for model_name, estimator in candidates.items():
        run_name = f"{model_name}_{run_tag}"
        with mlflow.start_run(run_name=run_name):
            pipe = Pipeline([("prep", clone(base_preprocessor)), ("model", estimator)])
            pipe.fit(X_train, y_train)

            val_probs = pipe.predict_proba(X_val)[:, 1]
            opt_threshold = find_best_threshold(y_val, val_probs)
            val_metrics = evaluate_predictions(y_val, val_probs, opt_threshold)

            test_probs = pipe.predict_proba(X_test)[:, 1]
            test_metrics = evaluate_predictions(y_test, test_probs, opt_threshold)

            mlflow.log_params(
                {
                    "model_name": model_name,
                    "run_tag": run_tag,
                    "include_nlp": include_nlp,
                    "n_features": len(feature_cols),
                    "n_nlp_features": len(active_nlp_cols),
                    "train_rows": len(X_train),
                    "val_rows": len(X_val),
                    "test_rows": len(X_test),
                    "optimal_threshold": opt_threshold,
                }
            )
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            mlflow.sklearn.log_model(
                pipe,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            fitted_pipes[model_name] = pipe
            thresholds[model_name] = opt_threshold
            summary_rows.append(
                {
                    "model": model_name,
                    "run_tag": run_tag,
                    "opt_threshold": opt_threshold,
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    **{f"test_{k}": v for k, v in test_metrics.items()},
                }
            )
            print(
                f"  - {model_name:<18} | val PR-AUC={val_metrics['pr_auc']:.4f} "
                f"ROC-AUC={val_metrics['roc_auc']:.4f} | "
                f"test PR-AUC={test_metrics['pr_auc']:.4f} "
                f"ROC-AUC={test_metrics['roc_auc']:.4f} "
                f"Recall@Top20%={test_metrics['recall_top20']*100:.2f}%"
            )

    # Select champion among tree models (supports fast TreeExplainer SHAP) by val PR-AUC
    tree_rows = [r for r in summary_rows if r["model"] in ("XGBoost", "LightGBM")]
    champion_row = max(tree_rows, key=lambda r: r["val_pr_auc"])
    champion_name = champion_row["model"]
    champion_pipe = fitted_pipes[champion_name]
    champion_threshold = thresholds[champion_name]

    shap_top_global: list[dict[str, Any]] = []
    if export_champion:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)

        print(f"\n[SHAP] Generating global beeswarm plot for champion ({champion_name})...")
        explainer = ChurnShapExplainer(champion_pipe)
        shap_sample = X_test.sample(n=min(2000, len(X_test)), random_state=42)
        shap_plot_path = PLOTS_DIR / "shap_global_summary.png"
        shap_top_global = explainer.save_global_summary_plot(shap_sample, shap_plot_path)

        with mlflow.start_run(run_name=f"champion_{champion_name}_{run_tag}_shap"):
            mlflow.log_artifact(str(shap_plot_path), artifact_path="shap")
            mlflow.log_params(
                {
                    "champion_model": champion_name,
                    "run_tag": run_tag,
                    "optimal_threshold": champion_threshold,
                }
            )
            mlflow.log_metrics(
                {
                    "val_pr_auc": champion_row["val_pr_auc"],
                    "val_roc_auc": champion_row["val_roc_auc"],
                    "test_pr_auc": champion_row["test_pr_auc"],
                    "test_roc_auc": champion_row["test_roc_auc"],
                    "test_recall_top20": champion_row["test_recall_top20"],
                }
            )

        bundle = {
            "model_name": champion_name,
            "run_tag": run_tag,
            "pipeline": champion_pipe,
            "feature_cols": feature_cols,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "active_nlp_cols": active_nlp_cols,
            "optimal_threshold": champion_threshold,
            "risk_tiers": {"low_max": 0.35, "medium_max": 0.65},
            "trained_at": datetime.now(UTC).isoformat(),
            "metrics": champion_row,
            "shap_top_global": shap_top_global,
        }
        model_path = MODELS_DIR / "churn_champion.joblib"
        joblib.dump(bundle, model_path)

        metrics_payload = {
            "champion_model": champion_name,
            "run_tag": run_tag,
            "trained_at": bundle["trained_at"],
            "active_nlp_cols": active_nlp_cols,
            "benchmark": summary_rows,
            "shap_top_global": shap_top_global,
        }
        metrics_path = MODELS_DIR / "champion_metrics.json"
        metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"[ML] Saved champion bundle  -> {model_path}")
        print(f"[ML] Saved metrics summary  -> {metrics_path}")
        print(f"[ML] Saved SHAP global plot -> {shap_plot_path}")

    return {
        "champion": champion_name,
        "summary": summary_rows,
        "shap_top_global": shap_top_global,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train churn models, log to MLflow, generate SHAP plots, and export champion."
    )
    parser.add_argument(
        "--compare-nlp",
        action="store_true",
        help="Run both without_nlp and with_nlp benchmarks back-to-back for ablation comparison.",
    )
    parser.add_argument(
        "--no-nlp",
        action="store_true",
        help="Exclude historical NLP features from training.",
    )
    args = parser.parse_args()

    if args.compare_nlp:
        print("=== Ablation Run 1/2: WITHOUT historical NLP features ===")
        train_and_evaluate(include_nlp=False, run_tag="without_nlp", export_champion=False)
        print("\n=== Ablation Run 2/2: WITH historical NLP features ===")
        train_and_evaluate(include_nlp=True, run_tag="with_nlp", export_champion=True)
    else:
        include_nlp = not args.no_nlp
        tag = "with_nlp" if include_nlp else "without_nlp"
        train_and_evaluate(include_nlp=include_nlp, run_tag=tag, export_champion=True)


if __name__ == "__main__":
    main()
