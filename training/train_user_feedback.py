"""
Safetalk.ai — User Feedback Retraining Script
================================================
Retrains models using reviewed user feedback data.
Merges feedback with the full unified dataset to prevent
catastrophic forgetting.

Usage:
    python -m training.train_user_feedback
    python -m training.train_user_feedback --only lr
    python -m training.train_user_feedback --model-name lr
"""

import os
import sys
import json
import argparse
import logging
import pickle
from datetime import datetime

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from training.config import MODEL_DIR, ARTIFACTS, RANDOM_SEED
from preprocessing.preprocess import prepare_dataset
from training.evaluate import save_results

logger = logging.getLogger("safetalk.retrain")


def main():
    """Retrain model using reviewed user feedback."""
    parser = argparse.ArgumentParser(description="SafeTalk.ai Feedback Retraining")
    parser.add_argument("--only", choices=["lr", "lstm", "bert"],
                        default="lr", help="Which model to retrain (default: lr)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("=" * 50)
    print("  SAFETALK.AI — FEEDBACK RETRAINING")
    print("=" * 50)

    # Check for reviewed feedback
    try:
        from server.feedback_handler import FeedbackHandler
        fh = FeedbackHandler()
        stats = fh.get_feedback_stats()

        print(f"\n📋 Feedback Stats:")
        print(f"   Total entries:    {stats['total']}")
        print(f"   Reviewed:         {stats['reviewed']}")
        print(f"   Unreviewed:       {stats['unreviewed']}")

        if stats['reviewed'] == 0:
            print("\n⚠️  No reviewed feedback available for retraining.")
            print("   Use the feedback review system to mark entries as reviewed first.")
            return
    except Exception as e:
        print(f"⚠️  Could not check feedback: {e}")
        print("   Proceeding with full dataset retraining...")

    # Load previous metrics for comparison
    metrics_path = MODEL_DIR / ARTIFACTS["training_metrics"]
    prev_metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            prev_metrics = json.load(f)

    # Prepare dataset (includes feedback automatically)
    print("\n📥 Loading datasets (including feedback) ...")
    train_df, val_df, test_df = prepare_dataset(include_feedback=True)

    # Encode labels
    from sklearn.preprocessing import LabelEncoder
    from training.config import LABELS
    import numpy as np

    label_encoder = LabelEncoder()
    label_encoder.fit(LABELS)

    y_train = label_encoder.transform(train_df["intent"])
    y_val = label_encoder.transform(val_df["intent"])
    y_test = label_encoder.transform(test_df["intent"])

    X_train = train_df["text"].tolist()
    X_val = val_df["text"].tolist()
    X_test = test_df["text"].tolist()

    # Save shared label encoder
    with open(MODEL_DIR / ARTIFACTS["label_encoder"], "wb") as f:
        pickle.dump(label_encoder, f)

    # Retrain specified model
    model_name = args.only

    if model_name == "lr":
        from models.baseline_lr import BaselineLRModel
        model = BaselineLRModel()
        model.label_encoder = label_encoder
        model.train(X_train, y_train, X_val, y_val)
        test_metrics = model.evaluate(X_test, y_test)
        model.save()
        save_results(test_metrics)
        new_f1 = test_metrics.get("weighted_f1", 0)

    elif model_name == "lstm":
        from models.lstm_model import LSTMModel
        model = LSTMModel()
        model.label_encoder = label_encoder
        model.train(X_train, y_train, X_val, y_val)
        test_metrics = model.evaluate(X_test, y_test)
        model.save()
        save_results(test_metrics)
        new_f1 = test_metrics.get("weighted_f1", 0)

    elif model_name == "bert":
        from models.bert_model import BERTModel
        model = BERTModel()
        model.label_encoder = label_encoder
        model.train(X_train, y_train, X_val, y_val)
        test_metrics = model.evaluate(X_test, y_test)
        model.save()
        save_results(test_metrics)
        new_f1 = test_metrics.get("weighted_f1", 0)

    # Compare metrics
    prev_f1 = prev_metrics.get("models", {}).get(model_name, {}).get("weighted_f1", 0)
    if prev_f1:
        diff = new_f1 - prev_f1
        direction = "📈" if diff > 0 else "📉" if diff < 0 else "➡️"
        print(f"\n{direction} F1 Change: {prev_f1:.4f} → {new_f1:.4f} ({diff:+.4f})")
    else:
        print(f"\n📊 New F1 Score: {new_f1:.4f}")

    # Update training metrics
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            summary = json.load(f)
    else:
        summary = {}

    if "models" not in summary:
        summary["models"] = {}
    summary["models"][model_name] = {
        "weighted_f1": test_metrics.get("weighted_f1"),
        "macro_f1": test_metrics.get("macro_f1"),
        "accuracy": test_metrics.get("accuracy"),
        "retrained_at": datetime.now().isoformat(),
        "retrained_with_feedback": True,
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ Retraining complete!")


if __name__ == "__main__":
    main()
