"""
Safetalk.ai — Model Training Orchestrator
============================================
End-to-end training pipeline that:
  1. Loads and merges ALL datasets
  2. Cleans and preprocesses text
  3. Trains Logistic Regression, LSTM, BERT
  4. Evaluates all models consistently
  5. Compares models, selects the best
  6. Saves all artifacts and reports

Usage:
    python -m training.train                    # Train all models
    python -m training.train --skip-bert        # Skip BERT (CPU-friendly)
    python -m training.train --only lr          # Train only LR
    python -m training.train --only lstm        # Train only LSTM
    python -m training.train --only bert        # Train only BERT
"""

import os
import sys
import json
import time
import argparse
import logging
import numpy as np
from datetime import datetime
from pathlib import Path

# Pre-load PyTorch to prevent DLL initialization conflicts on Windows
try:
    import torch
except ImportError:
    pass

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from sklearn.preprocessing import LabelEncoder
from preprocessing.preprocess import prepare_dataset
from preprocessing.augment_data import augment_minority_classes
from training.evaluate import evaluate_predictions, save_results, compare_models
from training.config import (
    MODEL_DIR, EXPERIMENT_DIR, RANDOM_SEED, LABELS, ARTIFACTS,
    PRD_TARGETS,
)

logger = logging.getLogger("safetalk.train")


def setup_logging():
    """Configure logging for training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def train_lr(X_train, y_train, X_val, y_val, X_test, y_test,
             label_encoder) -> dict:
    """Train and evaluate Logistic Regression."""
    from models.baseline_lr import BaselineLRModel

    model = BaselineLRModel()
    model.label_encoder = label_encoder

    # Train (evaluates on val internally)
    model.train(X_train, y_train, X_val, y_val)

    # Evaluate on test set for final metrics
    test_metrics = model.evaluate(X_test, y_test)

    # Save model + results
    model.save()
    save_results(test_metrics)

    return test_metrics


def train_lstm(X_train, y_train, X_val, y_val, X_test, y_test,
               label_encoder) -> dict:
    """Train and evaluate LSTM."""
    from models.lstm_model import LSTMModel, TORCH_AVAILABLE
    if not TORCH_AVAILABLE:
        logger.warning("⚠️  PyTorch not available — skipping LSTM")
        return {"model_name": "lstm", "error": "pytorch_not_available"}

    model = LSTMModel()
    model.label_encoder = label_encoder

    # Train
    model.train(X_train, y_train, X_val, y_val)

    # Evaluate on test set
    test_metrics = model.evaluate(X_test, y_test)

    # Save
    model.save()
    save_results(test_metrics)

    return test_metrics


def train_bert(X_train, y_train, X_val, y_val, X_test, y_test,
               label_encoder) -> dict:
    """Train and evaluate BERT."""
    from models.bert_model import BERTModel, TRANSFORMERS_AVAILABLE, TORCH_AVAILABLE
    if not TRANSFORMERS_AVAILABLE or not TORCH_AVAILABLE:
        logger.warning("⚠️  transformers/torch not available — skipping BERT")
        return {"model_name": "bert", "error": "transformers_not_available"}

    model = BERTModel()
    model.label_encoder = label_encoder

    # Train
    model.train(X_train, y_train, X_val, y_val)

    # Evaluate on test set
    test_metrics = model.evaluate(X_test, y_test)

    # Save
    model.save()
    save_results(test_metrics)

    return test_metrics


def save_training_summary(all_metrics, comparison, train_df, val_df, test_df,
                          label_encoder, elapsed):
    """Save comprehensive training_metrics.json."""
    summary = {
        "training_timestamp": datetime.now().isoformat(),
        "training_duration_seconds": round(elapsed, 1),
        "dataset_info": {
            "total_samples": len(train_df) + len(val_df) + len(test_df),
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "label_distribution": train_df["intent"].value_counts().to_dict(),
            "labels": LABELS,
        },
        "best_model": comparison.get("best_model"),
        "best_macro_f1": comparison.get("best_macro_f1"),
        "model_comparison": comparison.get("comparison", []),
        "models": {},
        "prd_targets": PRD_TARGETS,
    }

    for m in all_metrics:
        name = m.get("model_name", "unknown")
        if "error" not in m:
            summary["models"][name] = {
                "accuracy": m.get("accuracy"),
                "weighted_f1": m.get("weighted_f1"),
                "macro_f1": m.get("macro_f1"),
                "weighted_precision": m.get("weighted_precision"),
                "weighted_recall": m.get("weighted_recall"),
                "per_class": m.get("per_class", {}),
            }

    metrics_path = MODEL_DIR / ARTIFACTS["training_metrics"]
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"\n💾 Training summary saved to {metrics_path}")

    return summary


def run_test_predictions(label_encoder):
    """Run test predictions using the best model to verify."""
    from models.baseline_lr import BaselineLRModel

    model = BaselineLRModel()
    model.label_encoder = label_encoder
    if not model.load():
        return

    logger.info("\n\n🧪 TEST PREDICTIONS")
    logger.info("=" * 50)

    test_texts = [
        ("You're such a loser, nobody likes you", "stranger"),
        ("Great job on your project, well done!", "close_friend"),
        ("I'll kill you if you tell anyone", "stranger"),
        ("Don't tell your parents about our chats", "stranger"),
        ("you slay bitch 💀", "close_friend"),
        ("Send me a picture, just for me 😏", "stranger"),
        ("Hey how are you doing today?", "close_friend"),
        ("kys nobody wants you here", "stranger"),
        ("f***k u stupid b1tch", "stranger"),
    ]

    for text, context in test_texts:
        result = model.predict_text(text)
        tox = result.get("toxicity_score", 0)
        if tox > 0.7:
            risk_emoji = "🔴"
        elif tox > 0.4:
            risk_emoji = "🟡"
        else:
            risk_emoji = "🟢"

        logger.info(f"\n{risk_emoji} \"{text}\" [{context}]")
        logger.info(f"   Intent: {result['intent']} | Toxicity: {tox} | "
                     f"Confidence: {result.get('confidence', 0)} | "
                     f"Severity: {result.get('severity', 0)}")


def main():
    """Main training entrypoint."""
    parser = argparse.ArgumentParser(description="SafeTalk.ai Model Training")
    parser.add_argument("--skip-bert", action="store_true",
                        help="Skip BERT training (for low-end systems)")
    parser.add_argument("--only", choices=["lr", "lstm", "bert"],
                        help="Train only a specific model")
    parser.add_argument("--augment", action="store_true",
                        help="Augment minority classes before training")
    parser.add_argument("--no-normalizer", action="store_true",
                        help="Skip TextNormalizer during preprocessing")
    parser.add_argument("--fast", action="store_true",
                        help="Fast mode for testing (uses small subset of data)")
    args = parser.parse_args()

    setup_logging()

    print("=" * 60)
    print("  🛡️  SAFETALK.AI — UNIFIED MODEL TRAINING PIPELINE")
    print("=" * 60)
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Seed: {RANDOM_SEED}")
    if args.skip_bert:
        print("  ⚠️  BERT training will be skipped (--skip-bert)")
    if args.only:
        print(f"  🎯  Training only: {args.only.upper()}")
    print("=" * 60)

    start_time = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EXPERIMENT_DIR, exist_ok=True)

    # ── Step 1: Prepare dataset ───────────────────────────────────────────
    print("\n📦 STEP 1: Preparing dataset ...")
    train_df, val_df, test_df = prepare_dataset(
        use_normalizer=not args.no_normalizer,
    )

    if args.fast:
        print("\n⚡ FAST MODE: Sampling tiny subset")
        train_df = train_df.sample(min(200, len(train_df)), random_state=RANDOM_SEED)
        val_df = val_df.sample(min(50, len(val_df)), random_state=RANDOM_SEED)
        test_df = test_df.sample(min(50, len(test_df)), random_state=RANDOM_SEED)
        from training.config import BERT_CONFIG
        BERT_CONFIG["epochs"] = 1
        BERT_CONFIG["max_length"] = 64

    # Optional augmentation
    if args.augment:
        print("\n📈 Augmenting minority classes ...")
        train_df = augment_minority_classes(train_df, seed=RANDOM_SEED)
        print(f"   After augmentation: {len(train_df)} training samples")

    # ── Step 2: Encode labels ─────────────────────────────────────────────
    print("\n🏷️  STEP 2: Encoding labels ...")
    label_encoder = LabelEncoder()
    label_encoder.fit(LABELS)  # Fit on all labels, not just observed

    y_train = label_encoder.transform(train_df["intent"])
    y_val = label_encoder.transform(val_df["intent"])
    y_test = label_encoder.transform(test_df["intent"])

    X_train = train_df["text"].tolist()
    X_val = val_df["text"].tolist()
    X_test = test_df["text"].tolist()

    print(f"   Labels: {list(label_encoder.classes_)}")
    print(f"   Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Save shared label encoder
    import pickle
    with open(MODEL_DIR / ARTIFACTS["label_encoder"], "wb") as f:
        pickle.dump(label_encoder, f)

    # ── Step 3: Train models ──────────────────────────────────────────────
    all_metrics = []

    # Determine which models to train
    train_lr_flag = args.only is None or args.only == "lr"
    train_lstm_flag = args.only is None or args.only == "lstm"
    train_bert_flag = (args.only is None or args.only == "bert") and not args.skip_bert

    # LR
    if train_lr_flag:
        print("\n" + "=" * 60)
        print("  📘 STEP 3a: Training Logistic Regression")
        print("=" * 60)
        lr_metrics = train_lr(X_train, y_train, X_val, y_val, X_test, y_test,
                              label_encoder)
        all_metrics.append(lr_metrics)

    # LSTM
    if train_lstm_flag:
        print("\n" + "=" * 60)
        print("  📗 STEP 3b: Training BiLSTM")
        print("=" * 60)
        lstm_metrics = train_lstm(X_train, y_train, X_val, y_val, X_test, y_test,
                                  label_encoder)
        all_metrics.append(lstm_metrics)

    # BERT
    if train_bert_flag:
        print("\n" + "=" * 60)
        print("  📕 STEP 3c: Fine-tuning DistilBERT")
        print("=" * 60)
        bert_metrics = train_bert(X_train, y_train, X_val, y_val, X_test, y_test,
                                   label_encoder)
        all_metrics.append(bert_metrics)
    elif args.skip_bert:
        print("\n  ⏭️  Skipping BERT training (--skip-bert)")

    # ── Step 4: Compare models ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  🏆 STEP 4: Model Comparison")
    print("=" * 60)

    valid_metrics = [m for m in all_metrics if "error" not in m]
    comparison = compare_models(valid_metrics)

    # ── Step 5: Save summary ──────────────────────────────────────────────
    elapsed = time.time() - start_time
    summary = save_training_summary(
        all_metrics, comparison, train_df, val_df, test_df,
        label_encoder, elapsed,
    )

    # ── Step 6: PRD target comparison ─────────────────────────────────────
    if comparison.get("best_model"):
        best = comparison["best_model"]
        best_metrics = next((m for m in valid_metrics if m["model_name"] == best), {})

        print(f"\n📋 PRD TARGET COMPARISON (Best: {best.upper()})")
        print("=" * 50)

        f1 = best_metrics.get("weighted_f1", 0)
        prec = best_metrics.get("weighted_precision", 0)
        rec = best_metrics.get("weighted_recall", 0)

        targets_met = []
        print(f"   F1 Score:   {f1:.4f}  (target: >{PRD_TARGETS['f1_overall']})"
              f"  {'✅' if f1 >= PRD_TARGETS['f1_overall'] else '❌'}")
        print(f"   Precision:  {prec:.4f}  (target: >{PRD_TARGETS['precision_high']})"
              f"  {'✅' if prec >= PRD_TARGETS['precision_high'] else '❌'}")
        print(f"   Recall:     {rec:.4f}  (target: >{PRD_TARGETS['recall']})"
              f"  {'✅' if rec >= PRD_TARGETS['recall'] else '❌'}")

    # ── Test predictions ──────────────────────────────────────────────────
    if train_lr_flag:
        run_test_predictions(label_encoder)

    # ── Done ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  ✅ TRAINING COMPLETE!")
    print(f"  ⏱️  Duration: {elapsed:.1f}s")
    if comparison.get("best_model"):
        print(f"  🏆 Best Model: {comparison['best_model'].upper()} "
              f"(Macro F1: {comparison['best_macro_f1']:.4f})")
    print(f"  📁 Artifacts: {MODEL_DIR}/")
    print(f"  📊 Reports:   {EXPERIMENT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
