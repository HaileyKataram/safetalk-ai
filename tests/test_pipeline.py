"""
Safetalk.ai — Pipeline Integration Tests
==========================================
Tests the end-to-end training pipeline:
  - Dataset loading
  - Preprocessing
  - LR training
  - Evaluation
  - Artifact saving

Usage:
    python -m pytest tests/test_pipeline.py -v
    python -m tests.test_pipeline
"""

import sys
import os

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def test_data_loader():
    """Test that all datasets can be loaded."""
    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("\n" + "=" * 60)
    print("🧪 DATA LOADER TEST")
    print("=" * 60)

    from preprocessing.data_loader import load_all_datasets

    df = load_all_datasets(include_feedback=False)

    tests_passed = 0
    total_tests = 5

    # Has required columns
    required = {"text", "intent", "toxicity_score", "source"}
    has_cols = required.issubset(set(df.columns))
    print(f"  {'✅' if has_cols else '❌'} Required columns present: {has_cols}")
    if has_cols: tests_passed += 1

    # Has sufficient samples
    enough = len(df) > 1000
    print(f"  {'✅' if enough else '❌'} Sufficient samples: {len(df)}")
    if enough: tests_passed += 1

    # Has multiple sources
    sources = df["source"].nunique()
    multi_source = sources >= 3
    print(f"  {'✅' if multi_source else '❌'} Multiple sources: {sources}")
    if multi_source: tests_passed += 1

    # Intents are valid
    from training.config import LABELS
    valid_intents = df["intent"].isin(LABELS).all()
    print(f"  {'✅' if valid_intents else '❌'} All intents valid: {valid_intents}")
    if valid_intents: tests_passed += 1

    # No empty texts
    no_empty = (df["text"].str.strip().str.len() > 2).all()
    print(f"  {'✅' if no_empty else '❌'} No empty texts: {no_empty}")
    if no_empty: tests_passed += 1

    print(f"\n  Result: {tests_passed}/{total_tests} passed")
    print(f"  📊 Total samples: {len(df)}")
    print(f"  📊 Sources: {df['source'].value_counts().to_dict()}")
    assert tests_passed == total_tests


def test_preprocessing():
    """Test full preprocessing pipeline."""
    print("\n" + "=" * 60)
    print("🧪 PREPROCESSING TEST")
    print("=" * 60)

    from preprocessing.preprocess import prepare_dataset

    train_df, val_df, test_df = prepare_dataset(use_normalizer=False)

    tests_passed = 0
    total_tests = 4

    # Train > val > test
    ok = len(train_df) > len(val_df) and len(train_df) > len(test_df)
    print(f"  {'✅' if ok else '❌'} Split sizes correct: train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    if ok: tests_passed += 1

    # Has engineered features
    features = {"text_length", "is_harmful", "severity_score", "profanity_count"}
    has_features = features.issubset(set(train_df.columns))
    print(f"  {'✅' if has_features else '❌'} Engineered features present: {has_features}")
    if has_features: tests_passed += 1

    # Class distribution maintained
    train_classes = set(train_df["intent"].unique())
    test_classes = set(test_df["intent"].unique())
    stratified = test_classes.issubset(train_classes)
    print(f"  {'✅' if stratified else '❌'} Stratified split maintained: {stratified}")
    if stratified: tests_passed += 1

    # Text is cleaned (lowercased)
    sample = train_df.iloc[0]["text"]
    is_lower = sample == sample.lower()
    print(f"  {'✅' if is_lower else '❌'} Text is lowercased: {is_lower}")
    if is_lower: tests_passed += 1

    print(f"\n  Result: {tests_passed}/{total_tests} passed")
    assert tests_passed == total_tests


def test_lr_training():
    """Test LR model training end-to-end (fast)."""
    print("\n" + "=" * 60)
    print("🧪 LR TRAINING TEST (quick)")
    print("=" * 60)

    import numpy as np
    from sklearn.preprocessing import LabelEncoder
    from models.baseline_lr import BaselineLRModel
    from training.config import LABELS

    # Create small synthetic dataset for fast testing
    np.random.seed(42)
    texts = [
        "you are a stupid loser", "hey how are you",
        "i'll kill you", "great job today",
        "send me pictures", "nice to meet you",
        "don't tell your parents", "thank you so much",
        "you're so ugly", "have a great day",
    ] * 20  # 200 samples

    labels_list = [
        "bullying", "benign", "coercion", "benign",
        "grooming", "benign", "grooming", "benign",
        "bullying", "benign",
    ] * 20

    le = LabelEncoder()
    le.fit(LABELS)
    y = le.transform(labels_list)

    model = BaselineLRModel()
    model.label_encoder = le

    # Train
    split_idx = int(len(texts) * 0.8)
    X_train, X_val = texts[:split_idx], texts[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    metrics = model.train(X_train, y_train, X_val, y_val)

    tests_passed = 0
    total_tests = 4

    # Model trained successfully
    ok = model.is_loaded
    print(f"  {'✅' if ok else '❌'} Model trained: {ok}")
    if ok: tests_passed += 1

    # Metrics returned
    ok = "weighted_f1" in metrics
    print(f"  {'✅' if ok else '❌'} Metrics returned: {'weighted_f1' in metrics}")
    if ok: tests_passed += 1

    # Prediction works
    pred = model.predict_text("you are ugly and stupid")
    ok = "intent" in pred and "confidence" in pred and "is_harmful" in pred
    print(f"  {'✅' if ok else '❌'} Prediction has required fields")
    if ok: tests_passed += 1

    # Prediction is reasonable
    ok = pred["intent"] in LABELS
    print(f"  {'✅' if ok else '❌'} Predicted intent is valid: {pred['intent']}")
    if ok: tests_passed += 1

    print(f"\n  Result: {tests_passed}/{total_tests} passed")
    assert tests_passed == total_tests


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = []
    results.append(("Data Loader", test_data_loader()))
    results.append(("Preprocessing", test_preprocessing()))
    results.append(("LR Training", test_lr_training()))

    print("\n" + "=" * 60)
    print("📊 OVERALL RESULTS")
    print("=" * 60)
    all_pass = True
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        if not passed:
            all_pass = False
        print(f"  {status}: {name}")

    sys.exit(0 if all_pass else 1)
