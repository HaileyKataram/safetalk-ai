"""
Safetalk.ai — BERT / DistilBERT Classification Model
======================================================
Fine-tunes a pre-trained DistilBERT model for multi-class classification.

Uses HuggingFace Transformers library:
  - distilbert-base-uncased (default, lightweight)
  - Trainer API with early stopping
  - GPU auto-detection with CPU fallback

Artifacts:
  - bert_finetuned/: saved model directory (model + tokenizer + config)

Pre-trained model usage (offline):
  - Downloads once, caches locally
  - No API calls needed at inference time
"""

import os
import logging
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict

logger = logging.getLogger("safetalk.bert")

# ─── Check availability ───────────────────────────────────────────────────
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        TrainingArguments, Trainer, EarlyStoppingCallback,
    )
    from datasets import Dataset as HFDataset
    TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    TRANSFORMERS_AVAILABLE = False
    logger.warning(f"transformers/datasets not available — BERT model will not work: {e}")


class BERTModel:
    """DistilBERT fine-tuned text classifier."""

    def __init__(self, model_dir: Optional[str] = None):
        from training.config import MODEL_DIR, BERT_CONFIG, ARTIFACTS, NUM_LABELS
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self.config = BERT_CONFIG
        self.artifacts = ARTIFACTS
        self.num_labels = NUM_LABELS

        self.model = None
        self.tokenizer = None
        self.label_encoder = None
        self.device = None
        self.is_loaded = False
        self.metrics = {}

        if TORCH_AVAILABLE:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"  BERT device: {self.device}")

    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: Optional[List[str]] = None,
              y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Fine-tune DistilBERT on the training data.

        Returns metrics dict from evaluation.
        """
        if not TRANSFORMERS_AVAILABLE or not TORCH_AVAILABLE:
            logger.error("transformers/torch not available — cannot train BERT")
            return {"error": "transformers_not_available"}

        cfg = self.config
        logger.info("🧠 Fine-tuning DistilBERT ...")
        logger.info(f"  Model: {cfg['model_name']}")
        logger.info(f"  Device: {self.device}")

        # Load pre-trained tokenizer + model
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg["model_name"],
            num_labels=self.num_labels,
        )

        # Tokenize data
        logger.info("  📐 Tokenizing data ...")

        def tokenize_texts(texts, labels):
            encodings = self.tokenizer(
                texts, truncation=True, padding="max_length",
                max_length=cfg["max_length"], return_tensors="np",
            )
            dataset = HFDataset.from_dict({
                "input_ids": encodings["input_ids"],
                "attention_mask": encodings["attention_mask"],
                "labels": labels.tolist(),
            })
            dataset.set_format("torch")
            return dataset

        train_dataset = tokenize_texts(list(X_train), y_train)
        eval_dataset = None
        if X_val is not None and y_val is not None:
            eval_dataset = tokenize_texts(list(X_val), y_val)

        # Training arguments
        output_dir = self.model_dir / "bert_training_output"
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=cfg["epochs"],
            per_device_train_batch_size=cfg["batch_size"],
            per_device_eval_batch_size=cfg["batch_size"] * 2,
            learning_rate=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
            warmup_ratio=cfg["warmup_ratio"],
            eval_strategy="epoch" if eval_dataset else "no",
            save_strategy="epoch" if eval_dataset else "no",
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            logging_steps=50,
            fp16=cfg["fp16"] and torch.cuda.is_available(),
            report_to="none",
            disable_tqdm=True,
            seed=42,
            save_total_limit=1,
        )

        # Class weights for imbalanced data
        from sklearn.utils.class_weight import compute_class_weight
        unique_classes = np.unique(y_train)
        computed_w = compute_class_weight("balanced", classes=unique_classes, y=y_train)
        
        full_weights = np.ones(self.num_labels, dtype=np.float32)
        for cls_idx, w in zip(unique_classes, computed_w):
            if cls_idx < self.num_labels:
                full_weights[cls_idx] = w
                
        class_weights = torch.tensor(full_weights).to(self.device)

        # Custom Trainer with class weights
        class WeightedTrainer(Trainer):
            def compute_loss(inner_self, model, inputs, return_outputs=False, **kwargs):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                logits = outputs.logits
                loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(logits.device))
                loss = loss_fn(logits, labels)
                return (loss, outputs) if return_outputs else loss

        callbacks = []
        if eval_dataset:
            callbacks.append(EarlyStoppingCallback(early_stopping_patience=cfg["patience"]))

        trainer = WeightedTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            callbacks=callbacks,
        )

        logger.info(f"  🚀 Starting training ({cfg['epochs']} epochs) ...")
        trainer.train()

        self.is_loaded = True
        logger.info(f"  ✅ DistilBERT fine-tuned")

        # Clean up training checkpoints
        import shutil
        if output_dir.exists():
            shutil.rmtree(output_dir, ignore_errors=True)

        # Evaluate
        if X_val is not None and y_val is not None:
            return self.evaluate(X_val, y_val)
        return self.evaluate(list(X_train), y_train)

    def evaluate(self, X: List[str], y_true: np.ndarray) -> Dict:
        """Evaluate model. Returns metrics dict."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Model not trained/loaded")

        from training.evaluate import evaluate_predictions

        y_pred = self._predict_batch(X)
        label_names = list(self.label_encoder.classes_) if self.label_encoder else \
                      [str(i) for i in range(self.num_labels)]

        self.metrics = evaluate_predictions(y_true, y_pred, label_names, "bert")
        return self.metrics

    def _predict_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Predict on a batch of texts. Returns array of predicted indices."""
        self.model.eval()
        self.model.to(self.device)
        all_preds = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            encodings = self.tokenizer(
                batch_texts, truncation=True, padding="max_length",
                max_length=self.config["max_length"], return_tensors="pt",
            )
            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                all_preds.extend(preds)

        return np.array(all_preds)

    def predict_text(self, text: str) -> Dict:
        """Predict on a single text string."""
        if not self.is_loaded or self.model is None:
            return {"error": "BERT model not loaded"}

        from training.config import SEVERITY_BASE

        self.model.eval()
        self.model.to(self.device)

        encodings = self.tokenizer(
            text, truncation=True, padding="max_length",
            max_length=self.config["max_length"], return_tensors="pt",
        )
        input_ids = encodings["input_ids"].to(self.device)
        attention_mask = encodings["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            proba = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

        pred_idx = int(np.argmax(proba))
        intent = self.label_encoder.inverse_transform([pred_idx])[0] if self.label_encoder else str(pred_idx)
        confidence = float(proba[pred_idx])

        class_names = list(self.label_encoder.classes_) if self.label_encoder else \
                      [str(i) for i in range(len(proba))]
        probabilities = {cls: round(float(proba[i]), 4) for i, cls in enumerate(class_names)}

        harmful_classes = {"bullying", "grooming", "coercion", "sextortion"}
        toxicity = sum(proba[i] for i, cls in enumerate(class_names) if cls in harmful_classes)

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
        """Save fine-tuned model + tokenizer."""
        if not TRANSFORMERS_AVAILABLE or self.model is None:
            return
        save_dir = (model_dir or self.model_dir) / self.artifacts["bert_model_dir"]
        os.makedirs(save_dir, exist_ok=True)

        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        logger.info(f"  💾 BERT model saved to {save_dir}/")

    def load(self, model_dir: Optional[Path] = None) -> bool:
        """Load fine-tuned model + tokenizer."""
        if not TRANSFORMERS_AVAILABLE or not TORCH_AVAILABLE:
            logger.warning("transformers/torch not available")
            return False

        load_dir = (model_dir or self.model_dir) / self.artifacts["bert_model_dir"]
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(load_dir))
            self.model = AutoModelForSequenceClassification.from_pretrained(str(load_dir))
            self.model.to(self.device)
            self.model.eval()

            # Load shared label encoder
            import pickle
            le_path = (model_dir or self.model_dir) / self.artifacts["label_encoder"]
            if le_path.exists():
                with open(le_path, "rb") as f:
                    self.label_encoder = pickle.load(f)

            self.is_loaded = True
            logger.info("  ✅ BERT model loaded")
            return True
        except Exception as e:
            logger.warning(f"  Could not load BERT: {e}")
            self.is_loaded = False
            return False

    def get_info(self) -> dict:
        return {
            "model_type": f"DistilBERT ({self.config['model_name']})",
            "is_loaded": self.is_loaded,
            "transformers_available": TRANSFORMERS_AVAILABLE,
            "device": str(self.device) if self.device else "N/A",
            "classes": list(self.label_encoder.classes_) if self.label_encoder else [],
            "metrics": self.metrics,
        }


if __name__ == "__main__":
    model = BERTModel()
    print(f"BERT Model Info: {model.get_info()}")
