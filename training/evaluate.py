"""
Safetalk.ai — Unified Model Evaluation
=========================================
Consistent evaluation for all models: LR, LSTM, BERT.

Computes:
  - Accuracy, Precision, Recall, F1 (weighted + macro)
  - Per-class F1, Precision, Recall
  - Confusion matrix
  - Classification report

Saves results to /experiments/<model_name>_results.txt
"""

import os
import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict
from datetime import datetime

logger = logging.getLogger("safetalk.evaluate")


def evaluate_predictions(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         label_names: List[str],
                         model_name: str = "model") -> Dict:
    """
    Compute full evaluation metrics from true/predicted labels.

    Args:
        y_true: ground-truth label indices
        y_pred: predicted label indices
        label_names: list of label strings (in index order)
        model_name: name for logging

    Returns:
        Dict with all metrics.
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        classification_report, confusion_matrix,
    )

    accuracy = accuracy_score(y_true, y_pred)
    precision_w = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall_w = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_w = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    precision_m = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_m = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_m = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # Only include labels that actually appear in y_true or y_pred
    present_indices = sorted(set(np.unique(y_true)) | set(np.unique(y_pred)))
    present_names = [label_names[i] for i in present_indices if i < len(label_names)]

    report_dict = classification_report(
        y_true, y_pred, labels=present_indices,
        target_names=present_names,
        output_dict=True, zero_division=0,
    )
    report_str = classification_report(
        y_true, y_pred, labels=present_indices,
        target_names=present_names, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=present_indices)

    per_class = {}
    for cls in label_names:
        if cls in report_dict:
            per_class[cls] = {
                "precision": round(report_dict[cls]["precision"], 4),
                "recall": round(report_dict[cls]["recall"], 4),
                "f1": round(report_dict[cls]["f1-score"], 4),
                "support": int(report_dict[cls]["support"]),
            }

    metrics = {
        "model_name": model_name,
        "accuracy": round(accuracy, 4),
        "weighted_precision": round(precision_w, 4),
        "weighted_recall": round(recall_w, 4),
        "weighted_f1": round(f1_w, 4),
        "macro_precision": round(precision_m, 4),
        "macro_recall": round(recall_m, 4),
        "macro_f1": round(f1_m, 4),
        "per_class": per_class,
        "classification_report": report_str,
        "confusion_matrix": cm.tolist(),
        "timestamp": datetime.now().isoformat(),
    }

    logger.info(f"\n{'='*50}")
    logger.info(f"📊 {model_name.upper()} EVALUATION")
    logger.info(f"{'='*50}")
    logger.info(report_str)
    logger.info(f"  Accuracy:          {accuracy:.4f}")
    logger.info(f"  Weighted F1:       {f1_w:.4f}")
    logger.info(f"  Macro F1:          {f1_m:.4f}")
    logger.info(f"  Weighted Precision:{precision_w:.4f}")
    logger.info(f"  Weighted Recall:   {recall_w:.4f}")

    return metrics


def save_results(metrics: Dict, experiment_dir: Optional[Path] = None):
    """Save model evaluation results to /experiments/."""
    from training.config import EXPERIMENT_DIR
    exp_dir = experiment_dir or EXPERIMENT_DIR
    os.makedirs(exp_dir, exist_ok=True)

    model_name = metrics["model_name"]

    # ── Results text file ──────────────────────────────────────────────
    results_path = exp_dir / f"{model_name}_results.txt"
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(f"{model_name.upper()} — Experiment Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Timestamp: {metrics['timestamp']}\n\n")
        f.write("Metrics:\n")
        f.write(f"  Accuracy:            {metrics['accuracy']}\n")
        f.write(f"  Weighted F1:         {metrics['weighted_f1']}\n")
        f.write(f"  Macro F1:            {metrics['macro_f1']}\n")
        f.write(f"  Weighted Precision:  {metrics['weighted_precision']}\n")
        f.write(f"  Weighted Recall:     {metrics['weighted_recall']}\n")
        f.write(f"  Macro Precision:     {metrics['macro_precision']}\n")
        f.write(f"  Macro Recall:        {metrics['macro_recall']}\n")
        f.write(f"\nPer-Class Performance:\n")
        for cls, m in metrics.get("per_class", {}).items():
            f.write(f"  {cls:15s}  P={m['precision']:.4f}  R={m['recall']:.4f}  "
                    f"F1={m['f1']:.4f}  (n={m['support']})\n")
        f.write(f"\nClassification Report:\n{metrics['classification_report']}\n")

    logger.info(f"  💾 Results saved to {results_path}")

    # ── Confusion matrix file ──────────────────────────────────────────
    cm_path = exp_dir / f"{model_name}_confusion_matrix.txt"
    cm = metrics.get("confusion_matrix", [])
    with open(cm_path, "w", encoding="utf-8") as f:
        f.write(f"{model_name.upper()} — Confusion Matrix\n")
        f.write("=" * 50 + "\n\n")
        # Header
        labels = list(metrics.get("per_class", {}).keys())
        header = "Predicted→  " + "  ".join(f"{l[:8]:>8s}" for l in labels)
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for i, row in enumerate(cm):
            label = labels[i] if i < len(labels) else f"class_{i}"
            row_str = "  ".join(f"{v:>8d}" for v in row)
            f.write(f"{label[:10]:10s}  {row_str}\n")

    logger.info(f"  💾 Confusion matrix saved to {cm_path}")


def compare_models(all_metrics: List[Dict]) -> Dict:
    """
    Compare models and select the best based on Macro F1.

    Returns dict with best model info and comparison table.
    """
    if not all_metrics:
        return {"best_model": None, "comparison": []}

    comparison = []
    for m in all_metrics:
        comparison.append({
            "model": m["model_name"],
            "accuracy": m["accuracy"],
            "weighted_f1": m["weighted_f1"],
            "macro_f1": m["macro_f1"],
            "macro_recall": m["macro_recall"],
        })

    # Sort by macro_f1 descending, then macro_recall
    comparison.sort(key=lambda x: (x["macro_f1"], x["macro_recall"]), reverse=True)
    best = comparison[0]

    logger.info(f"\n{'='*50}")
    logger.info("🏆 MODEL COMPARISON")
    logger.info(f"{'='*50}")
    for c in comparison:
        marker = " ← BEST" if c["model"] == best["model"] else ""
        logger.info(f"  {c['model']:15s}  Macro F1={c['macro_f1']:.4f}  "
                     f"W-F1={c['weighted_f1']:.4f}  Acc={c['accuracy']:.4f}{marker}")

    return {
        "best_model": best["model"],
        "best_macro_f1": best["macro_f1"],
        "comparison": comparison,
    }
