"""
Safetalk.ai — Baseline Logistic Regression Model
===================================================
TF-IDF + Logistic Regression classifier.

Provides:
  - train(texts, labels) → metrics dict
  - evaluate(texts, labels) → metrics dict
  - predict_text(text) → prediction dict
  - load() / save() for artifact persistence

Artifacts:
  - lr_model.pkl, tfidf_vectorizer.pkl, label_encoder.pkl
"""

import os
import re
import pickle
import logging
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Dict

logger = logging.getLogger("safetalk.lr")


class BaselineLRModel:
    """TF-IDF + Logistic Regression baseline model."""

    def __init__(self, model_dir: Optional[str] = None):
        from training.config import MODEL_DIR, LR_CONFIG, ARTIFACTS
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self.config = LR_CONFIG
        self.artifacts = ARTIFACTS
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.is_loaded = False
        self.metrics = {}

    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: Optional[List[str]] = None,
              y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train the TF-IDF + LR model.

        Args:
            X_train: list of training texts (already cleaned)
            y_train: encoded label indices
            X_val: validation texts (optional, for reporting)
            y_val: validation labels

        Returns:
            Metrics dict from evaluation on validation (or train) set.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        cfg = self.config
        logger.info("🧠 Training Logistic Regression ...")

        # TF-IDF
        logger.info("  📐 Building TF-IDF features ...")
        self.vectorizer = TfidfVectorizer(
            max_features=cfg["tfidf_max_features"],
            ngram_range=cfg["tfidf_ngram_range"],
            min_df=cfg["tfidf_min_df"],
            max_df=cfg["tfidf_max_df"],
            sublinear_tf=cfg["tfidf_sublinear_tf"],
            strip_accents="unicode",
        )
        X_train_tfidf = self.vectorizer.fit_transform(X_train)

        # Logistic Regression
        self.model = LogisticRegression(
            max_iter=cfg["lr_max_iter"],
            C=cfg["lr_C"],
            solver=cfg["lr_solver"],
            class_weight=cfg["lr_class_weight"],
            random_state=42,
        )
        self.model.fit(X_train_tfidf, y_train)
        self.is_loaded = True

        logger.info(f"  ✅ LR trained on {X_train_tfidf.shape[0]} samples, "
                     f"{X_train_tfidf.shape[1]} features")

        # Evaluate on val set if provided, else train set
        if X_val is not None and y_val is not None:
            return self.evaluate(X_val, y_val)
        return self.evaluate(X_train, y_train)

    def evaluate(self, X: List[str], y_true: np.ndarray) -> Dict:
        """Evaluate model on given data. Returns metrics dict."""
        from training.evaluate import evaluate_predictions

        if not self.is_loaded:
            raise RuntimeError("Model not trained/loaded")

        X_tfidf = self.vectorizer.transform(X)
        y_pred = self.model.predict(X_tfidf)
        label_names = list(self.label_encoder.classes_) if self.label_encoder else \
                      [str(i) for i in range(len(set(y_true)))]

        self.metrics = evaluate_predictions(y_true, y_pred, label_names, "lr")
        return self.metrics

    def predict_text(self, text: str) -> Dict:
        """
        Predict on a single raw text string.

        Returns:
            {intent, confidence, is_harmful, severity, probabilities}
        """
        if not self.is_loaded:
            return {"error": "Model not loaded"}

        from training.config import SEVERITY_BASE

        X = self.vectorizer.transform([text])
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        intent = self.label_encoder.inverse_transform([pred])[0]
        confidence = float(proba.max())

        # Model may have fewer classes than the label encoder if some
        # labels were absent during training. Map model classes → probas.
        model_classes = list(self.model.classes_)
        all_class_names = list(self.label_encoder.classes_)
        probabilities = {}
        for cls in all_class_names:
            cls_idx = self.label_encoder.transform([cls])[0]
            if cls_idx in model_classes:
                prob_idx = model_classes.index(cls_idx)
                probabilities[cls] = round(float(proba[prob_idx]), 4)
            else:
                probabilities[cls] = 0.0

        # Toxicity = sum of harmful-class probabilities
        harmful_classes = {"bullying", "grooming", "coercion", "sextortion"}
        toxicity = sum(probabilities.get(cls, 0) for cls in harmful_classes)

        is_harmful = intent != "benign"
        severity = min(100, int(SEVERITY_BASE.get(intent, 30) * (0.5 + toxicity)))

        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "toxicity_score": round(float(toxicity), 4),
            "is_harmful": is_harmful,
            "severity": severity,
            "probabilities": probabilities,
        }

    def save(self, model_dir: Optional[Path] = None):
        """Save model artifacts to disk."""
        save_dir = model_dir or self.model_dir
        os.makedirs(save_dir, exist_ok=True)

        with open(save_dir / self.artifacts["lr_model"], "wb") as f:
            pickle.dump(self.model, f)
        with open(save_dir / self.artifacts["tfidf_vectorizer"], "wb") as f:
            pickle.dump(self.vectorizer, f)
        if self.label_encoder is not None:
            with open(save_dir / self.artifacts["label_encoder"], "wb") as f:
                pickle.dump(self.label_encoder, f)

        logger.info(f"  💾 LR model saved to {save_dir}/")

    def load(self, model_dir: Optional[Path] = None) -> bool:
        """Load model artifacts from disk."""
        load_dir = model_dir or self.model_dir
        try:
            with open(load_dir / self.artifacts["lr_model"], "rb") as f:
                self.model = pickle.load(f)
            with open(load_dir / self.artifacts["tfidf_vectorizer"], "rb") as f:
                self.vectorizer = pickle.load(f)
            with open(load_dir / self.artifacts["label_encoder"], "rb") as f:
                self.label_encoder = pickle.load(f)
            self.is_loaded = True
            logger.info("  ✅ LR model loaded")
            return True
        except FileNotFoundError:
            self.is_loaded = False
            return False

    def get_info(self) -> dict:
        """Return model information."""
        return {
            "model_type": "TF-IDF + Logistic Regression",
            "is_loaded": self.is_loaded,
            "classes": list(self.label_encoder.classes_) if self.label_encoder else [],
            "metrics": self.metrics,
        }


if __name__ == "__main__":
    model = BaselineLRModel()
    loaded = model.load()
    print(f"Model loaded: {loaded}")
    if loaded:
        print(f"Model info: {model.get_info()}")
