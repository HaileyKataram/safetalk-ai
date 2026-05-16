"""
Safetalk.ai — BiLSTM Classification Model (PyTorch)
=====================================================
Bidirectional LSTM for text classification.

Architecture:
  Embedding → BiLSTM (2 layers) → Dropout → Linear → Softmax

Features:
  - Custom tokenizer with vocabulary building
  - Padding / truncation to fixed max_seq_length
  - Early stopping on validation loss
  - GPU/CPU auto-detection
  - Save/load model + tokenizer

Artifacts:
  - lstm_model.pt: PyTorch model state dict
  - lstm_tokenizer.pkl: fitted tokenizer (word→index mapping)
"""

import os
import re
import pickle
import logging
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from collections import Counter

logger = logging.getLogger("safetalk.lstm")

# ─── Check PyTorch availability ───────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — LSTM model will not work")


# ─── Tokenizer ────────────────────────────────────────────────────────────

class SimpleTokenizer:
    """Word-level tokenizer with vocabulary cap and padding."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, vocab_size: int = 20000, max_length: int = 128):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2word = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self.is_fitted = False

    def fit(self, texts: List[str]):
        """Build vocabulary from texts."""
        counter = Counter()
        for text in texts:
            tokens = self._tokenize(text)
            counter.update(tokens)

        # Keep top vocab_size - 2 words (reserve PAD and UNK)
        most_common = counter.most_common(self.vocab_size - 2)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        self.is_fitted = True
        logger.info(f"  Tokenizer: vocabulary size = {len(self.word2idx)}")

    def encode(self, text: str) -> List[int]:
        """Encode text to padded/truncated index sequence."""
        tokens = self._tokenize(text)
        indices = [self.word2idx.get(t, 1) for t in tokens]  # 1 = UNK

        # Truncate
        if len(indices) > self.max_length:
            indices = indices[:self.max_length]
        # Pad
        while len(indices) < self.max_length:
            indices.append(0)  # 0 = PAD

        return indices

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """Encode a batch of texts."""
        return np.array([self.encode(t) for t in texts])

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace + punctuation tokenization."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", " ", text)
        return text.split()


# ─── PyTorch Dataset ──────────────────────────────────────────────────────

if TORCH_AVAILABLE:
    class TextDataset(Dataset):
        def __init__(self, encodings: np.ndarray, labels: np.ndarray):
            self.encodings = torch.tensor(encodings, dtype=torch.long)
            self.labels = torch.tensor(labels, dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return self.encodings[idx], self.labels[idx]


    # ─── BiLSTM Model ─────────────────────────────────────────────────────

    class BiLSTMClassifier(nn.Module):
        """Bidirectional LSTM text classifier."""

        def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                     num_classes: int, num_layers: int = 2, dropout: float = 0.3,
                     padding_idx: int = 0):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
            self.lstm = nn.LSTM(
                embedding_dim, hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0,
            )
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_dim * 2, num_classes)  # *2 for bidirectional

        def forward(self, x):
            embedded = self.embedding(x)                   # (B, seq, emb)
            lstm_out, (hidden, _) = self.lstm(embedded)    # hidden: (layers*2, B, hidden)

            # Concatenate last hidden states from both directions
            # hidden shape: (num_layers*2, batch, hidden_dim)
            fwd_hidden = hidden[-2]  # last layer forward
            bwd_hidden = hidden[-1]  # last layer backward
            combined = torch.cat([fwd_hidden, bwd_hidden], dim=1)  # (B, hidden*2)

            out = self.dropout(combined)
            out = self.fc(out)         # (B, num_classes)
            return out


# ─── LSTMModel wrapper ────────────────────────────────────────────────────

class LSTMModel:
    """High-level LSTM model with train/evaluate/predict interface."""

    def __init__(self, model_dir: Optional[str] = None):
        from training.config import MODEL_DIR, LSTM_CONFIG, ARTIFACTS, NUM_LABELS
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self.config = LSTM_CONFIG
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
            logger.info(f"  LSTM device: {self.device}")

    def train(self, X_train: List[str], y_train: np.ndarray,
              X_val: Optional[List[str]] = None,
              y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train the BiLSTM model.

        Returns metrics dict from best validation epoch.
        """
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available — cannot train LSTM")
            return {"error": "pytorch_not_available"}

        cfg = self.config
        logger.info("🧠 Training BiLSTM ...")

        # Build tokenizer
        self.tokenizer = SimpleTokenizer(
            vocab_size=cfg["vocab_size"],
            max_length=cfg["max_seq_length"],
        )
        self.tokenizer.fit(X_train)

        # Encode
        logger.info("  📐 Encoding sequences ...")
        X_train_enc = self.tokenizer.encode_batch(X_train)
        train_dataset = TextDataset(X_train_enc, y_train)
        train_loader = DataLoader(
            train_dataset, batch_size=cfg["batch_size"], shuffle=True
        )

        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_enc = self.tokenizer.encode_batch(X_val)
            val_dataset = TextDataset(X_val_enc, y_val)
            val_loader = DataLoader(
                val_dataset, batch_size=cfg["batch_size"], shuffle=False
            )

        # Build model
        actual_vocab = len(self.tokenizer.word2idx)
        self.model = BiLSTMClassifier(
            vocab_size=actual_vocab,
            embedding_dim=cfg["embedding_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_classes=self.num_labels,
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
        ).to(self.device)

        # Class weights
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_train)
        weights = compute_class_weight("balanced", classes=classes, y=y_train)
        class_weights = torch.tensor(weights, dtype=torch.float32).to(self.device)

        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["learning_rate"])

        # Training loop with early stopping
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(cfg["epochs"]):
            self.model.train()
            total_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            avg_train_loss = total_loss / len(train_loader)

            # Validation
            val_loss = 0
            if val_loader:
                self.model.eval()
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        batch_x = batch_x.to(self.device)
                        batch_y = batch_y.to(self.device)
                        outputs = self.model(batch_x)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                val_loss /= len(val_loader)

                logger.info(f"  Epoch {epoch+1}/{cfg['epochs']}  "
                            f"train_loss={avg_train_loss:.4f}  val_loss={val_loss:.4f}")

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= cfg["patience"]:
                        logger.info(f"  ⏹  Early stopping at epoch {epoch+1}")
                        break
            else:
                logger.info(f"  Epoch {epoch+1}/{cfg['epochs']}  train_loss={avg_train_loss:.4f}")

        # Restore best state
        if best_state:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        self.is_loaded = True
        logger.info(f"  ✅ BiLSTM trained ({sum(p.numel() for p in self.model.parameters())} params)")

        # Evaluate
        if X_val is not None and y_val is not None:
            return self.evaluate(X_val, y_val)
        return self.evaluate(X_train, y_train)

    def evaluate(self, X: List[str], y_true: np.ndarray) -> Dict:
        """Evaluate model. Returns metrics dict."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Model not trained/loaded")

        from training.evaluate import evaluate_predictions

        X_enc = self.tokenizer.encode_batch(X)
        dataset = TextDataset(X_enc, y_true)
        loader = DataLoader(dataset, batch_size=self.config["batch_size"], shuffle=False)

        all_preds = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, _ in loader:
                batch_x = batch_x.to(self.device)
                outputs = self.model(batch_x)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)

        y_pred = np.array(all_preds)
        label_names = list(self.label_encoder.classes_) if self.label_encoder else \
                      [str(i) for i in range(self.num_labels)]

        self.metrics = evaluate_predictions(y_true, y_pred, label_names, "lstm")
        return self.metrics

    def predict_text(self, text: str) -> Dict:
        """Predict on a single text string."""
        if not self.is_loaded or self.model is None:
            return {"error": "LSTM model not loaded"}

        from training.config import SEVERITY_BASE

        enc = self.tokenizer.encode(text)
        tensor = torch.tensor([enc], dtype=torch.long).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(tensor)
            proba = torch.softmax(outputs, dim=1).cpu().numpy()[0]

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

    def predict_sequence(self, messages: List[str]) -> Dict:
        """Predict on a sequence of messages (for escalation analysis)."""
        if not self.is_loaded:
            return {"error": "LSTM model not loaded"}
        results = [self.predict_text(m) for m in messages]
        scores = [r.get("toxicity_score", 0) for r in results]
        slope = (scores[-1] - scores[0]) / max(len(scores), 1) if len(scores) > 1 else 0
        return {
            "message_predictions": results,
            "avg_toxicity": round(float(np.mean(scores)), 4),
            "max_toxicity": round(float(max(scores)), 4),
            "escalation_slope": round(slope, 4),
            "trend": "escalating" if slope > 0.05 else "de-escalating" if slope < -0.05 else "stable",
        }

    def save(self, model_dir: Optional[Path] = None):
        """Save model + tokenizer to disk."""
        if not TORCH_AVAILABLE or self.model is None:
            return
        save_dir = model_dir or self.model_dir
        os.makedirs(save_dir, exist_ok=True)

        torch.save(self.model.state_dict(), save_dir / self.artifacts["lstm_model"])
        with open(save_dir / self.artifacts["lstm_tokenizer"], "wb") as f:
            pickle.dump({
                "tokenizer": self.tokenizer,
                "model_config": {
                    "vocab_size": len(self.tokenizer.word2idx),
                    "embedding_dim": self.config["embedding_dim"],
                    "hidden_dim": self.config["hidden_dim"],
                    "num_classes": self.num_labels,
                    "num_layers": self.config["num_layers"],
                    "dropout": self.config["dropout"],
                },
            }, f)
        logger.info(f"  💾 LSTM model saved to {save_dir}/")

    def load(self, model_dir: Optional[Path] = None) -> bool:
        """Load model + tokenizer from disk."""
        if not TORCH_AVAILABLE:
            return False
        load_dir = model_dir or self.model_dir
        try:
            # Load tokenizer + config
            with open(load_dir / self.artifacts["lstm_tokenizer"], "rb") as f:
                data = pickle.load(f)

            self.tokenizer = data["tokenizer"]
            mcfg = data["model_config"]

            self.model = BiLSTMClassifier(
                vocab_size=mcfg["vocab_size"],
                embedding_dim=mcfg["embedding_dim"],
                hidden_dim=mcfg["hidden_dim"],
                num_classes=mcfg["num_classes"],
                num_layers=mcfg["num_layers"],
                dropout=mcfg["dropout"],
            ).to(self.device)

            state = torch.load(load_dir / self.artifacts["lstm_model"],
                               map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval()

            # Load label encoder (shared)
            le_path = load_dir / self.artifacts["label_encoder"]
            if le_path.exists():
                with open(le_path, "rb") as f:
                    self.label_encoder = pickle.load(f)

            self.is_loaded = True
            logger.info("  ✅ LSTM model loaded")
            return True
        except FileNotFoundError:
            self.is_loaded = False
            return False

    def get_info(self) -> dict:
        return {
            "model_type": "Bidirectional LSTM (PyTorch)",
            "is_loaded": self.is_loaded,
            "torch_available": TORCH_AVAILABLE,
            "device": str(self.device) if self.device else "N/A",
            "classes": list(self.label_encoder.classes_) if self.label_encoder else [],
            "metrics": self.metrics,
        }


if __name__ == "__main__":
    model = LSTMModel()
    print(f"LSTM Model Info: {model.get_info()}")
