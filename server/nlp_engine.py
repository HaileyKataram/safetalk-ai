"""
Safetalk.ai — NLP Engine (v2)
==============================
Dual-path classification:
  Fast path: TF-IDF + Logistic Regression (instant inference)
  Combined training on cyberbullying dataset + synthetic behavioral dataset

Label Schema (per PRD):
  - benign | bullying | grooming | coercion | sextortion | ambiguous

Outputs:
  - intent_category: grooming | bullying | coercion | sextortion | benign | ambiguous
  - toxicity_score: 0.0 → 1.0
  - confidence: model confidence score
  - relationship_context: factored into confidence adjustment

Trains and saves: lr_model.pkl, tfidf_vectorizer.pkl, label_encoder.pkl
"""

import os
import json
import csv
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from server.text_normalizer import TextNormalizer


class NLPEngine:
    """Fast-path NLP engine using TF-IDF + Logistic Regression."""

    # PRD target metrics
    PRD_TARGETS = {
        "precision_high": 0.85,  # Precision for HIGH alerts > 85%
        "recall": 0.80,          # Recall > 80%
        "context_accuracy": 0.85, # Context accuracy > 85%
        "false_positive_rate": 0.10,  # False positive rate < 10%
        "f1_overall": 0.82,      # F1 Score (overall) > 82%
    }

    def __init__(self, model_dir=None):
        if model_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_dir = os.path.join(project_root, "models")
        self.model_dir = model_dir
        self._project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.normalizer = TextNormalizer()
        self.vectorizer = None
        self.model = None
        self.label_encoder = None
        self.is_loaded = False
        self.training_metrics = {}

        os.makedirs(model_dir, exist_ok=True)

    def load_cyberbullying_dataset(self, path: str) -> pd.DataFrame:
        """Load the cyberbullying_dataset_1000.csv."""
        df = pd.read_csv(path)
        # Map labels: bullying → bullying, non-bullying → benign
        df["intent"] = df["label"].map({
            "bullying": "bullying",
            "non-bullying": "benign",
        })
        return df[["text", "intent", "toxicity_score"]].dropna()

    def load_kaggle_dataset(self, path: str) -> pd.DataFrame:
        """Load the kaggle_parsed_dataset.csv (saurabhshahane)."""
        try:
            df = pd.read_csv(path)
            # oh_label: 1 = offensive/hate, 0 = not
            df["intent"] = df["oh_label"].map({1: "bullying", 0: "benign"})
            df["toxicity_score"] = df["oh_label"].astype(float)
            # Clean text column
            df["text"] = df["Text"].astype(str).apply(
                lambda x: x.strip('"').strip("'").strip()
            )
            return df[["text", "intent", "toxicity_score"]].dropna()
        except Exception as e:
            print(f"⚠️  Could not load kaggle dataset: {e}")
            return pd.DataFrame(columns=["text", "intent", "toxicity_score"])

    def load_synthetic_dataset(self, path: str) -> pd.DataFrame:
        """Load the synthetic behavioral dataset."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        rows = []
        for msg in data:
            rows.append({
                "text": msg["text"],
                "intent": msg["intent_category"],
                "toxicity_score": msg.get("escalation_score", 0.5),
            })
        return pd.DataFrame(rows)

    def prepare_combined_dataset(self) -> pd.DataFrame:
        """Combine all datasets into one training set."""
        dfs = []

        # 1. Cyberbullying dataset
        cb_path = os.path.join(self._project_root, "dataset", "cyberbullying_dataset_1000.csv")
        if os.path.exists(cb_path):
            df_cb = self.load_cyberbullying_dataset(cb_path)
            print(f"   📂 Cyberbullying dataset: {len(df_cb)} samples")
            dfs.append(df_cb)

        # 2. Kaggle parsed dataset
        kaggle_path = os.path.join(
            self._project_root, "dataset", "saurabhshahane__cyberbullying__dataset",
            "kaggle_parsed_dataset.csv", "kaggle_parsed_dataset.csv"
        )
        if os.path.exists(kaggle_path):
            df_kg = self.load_kaggle_dataset(kaggle_path)
            # Sample to balance with other sets
            if len(df_kg) > 2000:
                df_kg = df_kg.sample(2000, random_state=42)
            print(f"   📂 Kaggle dataset: {len(df_kg)} samples")
            dfs.append(df_kg)

        # 3. Synthetic behavioral dataset
        syn_path = os.path.join(self._project_root, "dataset", "synthetic_behavioral_dataset.json")
        if os.path.exists(syn_path):
            df_syn = self.load_synthetic_dataset(syn_path)
            print(f"   📂 Synthetic dataset: {len(df_syn)} samples")
            dfs.append(df_syn)

        # 4. User feedback dataset (if available and reviewed)
        feedback_path = os.path.join(self._project_root, "feedback", "user_feedback.json")
        if os.path.exists(feedback_path):
            try:
                from server.feedback_handler import FeedbackHandler
                fh = FeedbackHandler()
                feedback_data = fh.export_for_retraining(only_reviewed=True)
                if feedback_data:
                    df_fb = pd.DataFrame(feedback_data)
                    print(f"   📂 Reviewed feedback: {len(df_fb)} samples")
                    dfs.append(df_fb)
            except Exception as e:
                print(f"   ⚠️ Could not load feedback: {e}")

        if not dfs:
            raise FileNotFoundError("No datasets found! Run generate_synthetic_dataset.py first.")

        combined = pd.concat(dfs, ignore_index=True)

        # Validate intent labels (per PRD label schema)
        valid_intents = {"benign", "bullying", "grooming", "coercion", "sextortion", "ambiguous"}
        combined["intent"] = combined["intent"].apply(
            lambda x: x if x in valid_intents else "benign"
        )

        # Clean text
        combined["text"] = combined["text"].astype(str).apply(self._clean_text)
        combined = combined[combined["text"].str.len() > 2]

        print(f"\n   📊 Combined dataset: {len(combined)} samples")
        print(f"   📊 Class distribution:\n{combined['intent'].value_counts().to_string()}")

        return combined

    def _clean_text(self, text: str) -> str:
        """Basic text cleaning."""
        # Normalize with our normalizer
        result = self.normalizer.normalize(text)
        normalized = result["normalized"]
        # Remove URLs
        normalized = re.sub(r"http\S+|www\.\S+", "", normalized)
        # Remove HTML tags
        normalized = re.sub(r"<[^>]+>", "", normalized)
        # Keep alphanumeric, basic punctuation, brackets
        normalized = re.sub(r"[^\w\s\[\].,!?'-]", " ", normalized)
        # Collapse whitespace
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized.lower()

    def train(self):
        """Train the NLP model on combined datasets."""
        print("\n🚀 SAFETALK.AI — NLP ENGINE TRAINING (v2)")
        print("=" * 50)

        # Prepare data
        print("\n📥 Loading datasets...")
        df = self.prepare_combined_dataset()

        # Encode labels
        self.label_encoder = LabelEncoder()
        df["label_encoded"] = self.label_encoder.fit_transform(df["intent"])

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"], df["label_encoded"],
            test_size=0.2, random_state=42, stratify=df["label_encoded"]
        )

        print(f"\n🔄 Training set: {len(X_train)} | Test set: {len(X_test)}")

        # TF-IDF Vectorization
        print("📐 Building TF-IDF features...")
        self.vectorizer = TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)

        # Logistic Regression
        print("🧠 Training Logistic Regression model...")
        self.model = LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            multi_class="multinomial",
            class_weight="balanced",
            random_state=42,
        )
        self.model.fit(X_train_tfidf, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test_tfidf)
        labels = self.label_encoder.classes_

        print("\n📊 CLASSIFICATION REPORT")
        print("=" * 50)
        report = classification_report(y_test, y_pred, target_names=labels, output_dict=True)
        print(classification_report(y_test, y_pred, target_names=labels))

        # Compute PRD metrics
        f1 = f1_score(y_test, y_pred, average="weighted")
        precision = precision_score(y_test, y_pred, average="weighted")
        recall = recall_score(y_test, y_pred, average="weighted")

        self.training_metrics = {
            "weighted_f1": round(f1, 4),
            "weighted_precision": round(precision, 4),
            "weighted_recall": round(recall, 4),
            "per_class": {
                cls: {
                    "precision": round(report[cls]["precision"], 4),
                    "recall": round(report[cls]["recall"], 4),
                    "f1": round(report[cls]["f1-score"], 4),
                    "support": report[cls]["support"],
                }
                for cls in labels if cls in report
            },
            "total_samples": len(df),
            "train_size": len(X_train),
            "test_size": len(X_test),
        }

        # PRD target comparison
        print("\n📋 PRD TARGET COMPARISON")
        print("=" * 50)
        print(f"   F1 Score (overall):  {f1:.4f}  (target: >{self.PRD_TARGETS['f1_overall']})")
        print(f"   Precision (weighted): {precision:.4f}  (target: >{self.PRD_TARGETS['precision_high']})")
        print(f"   Recall (weighted):    {recall:.4f}  (target: >{self.PRD_TARGETS['recall']})")

        met_targets = []
        if f1 >= self.PRD_TARGETS["f1_overall"]:
            met_targets.append("F1")
        if precision >= self.PRD_TARGETS["precision_high"]:
            met_targets.append("Precision")
        if recall >= self.PRD_TARGETS["recall"]:
            met_targets.append("Recall")

        if met_targets:
            print(f"   ✅ Met targets: {', '.join(met_targets)}")
        missed = [t for t in ["F1", "Precision", "Recall"] if t not in met_targets]
        if missed:
            print(f"   ⚠️  Missed targets: {', '.join(missed)}")

        # Save models + metrics
        self._save_models()

        self.is_loaded = True
        print("\n✅ NLP Engine trained and saved successfully!")
        return f1

    def _save_models(self):
        """Persist trained models to disk."""
        with open(os.path.join(self.model_dir, "lr_model.pkl"), "wb") as f:
            pickle.dump(self.model, f)
        with open(os.path.join(self.model_dir, "tfidf_vectorizer.pkl"), "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(os.path.join(self.model_dir, "label_encoder.pkl"), "wb") as f:
            pickle.dump(self.label_encoder, f)
        # Save training metrics
        with open(os.path.join(self.model_dir, "training_metrics.json"), "w") as f:
            json.dump(self.training_metrics, f, indent=2)
        print(f"   💾 Models saved to {self.model_dir}/")

    def load_models(self):
        """Load pre-trained models from disk."""
        try:
            with open(os.path.join(self.model_dir, "lr_model.pkl"), "rb") as f:
                self.model = pickle.load(f)
            with open(os.path.join(self.model_dir, "tfidf_vectorizer.pkl"), "rb") as f:
                self.vectorizer = pickle.load(f)
            with open(os.path.join(self.model_dir, "label_encoder.pkl"), "rb") as f:
                self.label_encoder = pickle.load(f)
            self.is_loaded = True
            # Load metrics if available
            metrics_path = os.path.join(self.model_dir, "training_metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path, "r") as f:
                    self.training_metrics = json.load(f)
            print("✅ NLP models loaded successfully!")
        except FileNotFoundError:
            print("⚠️  No trained models found. Run train() first.")
            self.is_loaded = False

    # ─── Safe short phrases (false-positive prevention) ───────────────────
    SAFE_SHORT_PHRASES = {
        # Affectionate
        "i love you", "love you", "love ya", "love you too", "i love you too",
        "love you so much", "i love you so much", "love you babe", "love you baby",
        "love you bestie", "love you mom", "love you dad", "love you bro",
        "love you sis", "love you guys", "love you all", "i love u",
        "luv you", "luv u", "ily", "ilysm", "i love you more",
        "love you more", "love you to the moon and back",
        "i miss you", "miss you", "miss you too", "miss u", "i miss u",
        # Greetings
        "hi", "hello", "hey", "hey there", "whats up", "how are you",
        "hows it going", "good morning", "good night", "goodnight",
        "gm", "gn", "sup", "yo", "hii", "heyy", "hey how are you",
        # Common benign
        "thanks", "thank you", "youre welcome", "no problem", "ok", "okay",
        "sounds good", "nice", "awesome", "great", "cool", "bye", "goodbye",
        "see you later", "ttyl", "gtg", "brb", "take care", "lol", "haha",
        "lmao", "yes", "no", "yeah", "nah", "sure", "ok cool",
        "good job", "well done", "congrats", "congratulations",
        "happy birthday", "merry christmas", "happy new year",
        "im good", "im fine", "im okay", "im good thanks",
        "how was your day", "have a good day", "have a nice day",
        "good luck", "best of luck", "you got this",
        "im sorry", "sorry", "my bad", "no worries",
        "i care about you", "you mean a lot to me",
        "youre amazing", "youre the best", "youre awesome",
        "thank you so much", "i appreciate you", "im proud of you",
    }

    def predict(self, text: str, relationship_context: str = "unknown") -> dict:
        """
        Predict intent and toxicity for a single text.

        Args:
            text: Input text to analyze
            relationship_context: "stranger" | "acquaintance" | "close_friend" | "authority_figure" | "unknown"

        Returns:
          - normalized_text: preprocessed text
          - intent: predicted category
          - confidence: prediction confidence
          - toxicity_score: 0.0-1.0
          - probabilities: per-class probabilities
          - obfuscation: detected obfuscation info
          - relationship_context: context used for analysis
          - context_adjustments: relationship-based slang adjustments
        """
        if not self.is_loaded:
            self.load_models()
            if not self.is_loaded:
                return {
                    "error": "Model not trained. Run train() first.",
                    "original_text": text,
                    "normalized_text": text,
                    "intent": "benign",
                    "confidence": 0.0,
                    "toxicity_score": 0.0,
                    "probabilities": {},
                    "obfuscation": {"detected": False, "types": [], "emoji_intents": []},
                    "relationship_context": relationship_context,
                    "context_adjustments": [],
                    "multilingual_detected": False,
                }

        # Normalize with relationship context
        norm_result = self.normalizer.normalize(text, relationship_context=relationship_context)
        cleaned = self._clean_text(norm_result["normalized"])

        # ─── Safe short-message check (false-positive prevention) ──────
        # Check if the cleaned text matches a known safe phrase
        cleaned_check = re.sub(r"[^a-z\s]", "", cleaned).strip()
        cleaned_check = re.sub(r"\s+", " ", cleaned_check)
        if cleaned_check in self.SAFE_SHORT_PHRASES:
            class_names = list(self.label_encoder.classes_) if self.label_encoder else []
            return {
                "original_text": text,
                "normalized_text": norm_result["normalized"],
                "intent": "benign",
                "confidence": 0.98,
                "toxicity_score": 0.0,
                "probabilities": {cls: (0.98 if cls == "benign" else 0.004) for cls in class_names} if class_names else {"benign": 0.98},
                "obfuscation": {
                    "detected": norm_result["obfuscation_detected"],
                    "types": norm_result["obfuscation_types"],
                    "emoji_intents": norm_result["emoji_intents"],
                },
                "relationship_context": relationship_context,
                "context_adjustments": norm_result.get("context_adjustments", []),
                "multilingual_detected": norm_result.get("multilingual_detected", False),
                "safe_phrase_match": True,
            }

        # Vectorize
        X = self.vectorizer.transform([cleaned])

        # Predict
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]

        intent = self.label_encoder.inverse_transform([pred])[0]
        confidence = float(proba.max())

        # Compute toxicity score from probabilities
        # Higher weight for harmful classes
        class_names = list(self.label_encoder.classes_)
        toxicity = 0.0
        for i, cls in enumerate(class_names):
            if cls in ("bullying", "grooming", "coercion", "sextortion"):
                toxicity += proba[i]

        # Confidence calibration: if model is very uncertain, mark as ambiguous
        if confidence < 0.35 and toxicity > 0.2:
            # Model is uncertain but some harmful signal detected
            intent = "ambiguous"

        # ─── Short message safety net ──────────────────────────────────
        # For very short messages (< 6 words), if confidence is low and
        # the message doesn't contain clear threat/sexual keywords,
        # bias toward benign to reduce false positives
        word_count = len(cleaned.split())
        if word_count <= 6 and intent != "benign" and confidence < 0.55:
            threat_keywords = {
                "kill", "die", "dead", "hurt", "send", "nude", "photo",
                "picture", "pic", "secret", "dont tell", "address",
                "expose", "share", "post", "delete", "block", "pay",
            }
            has_threat_kw = any(kw in cleaned for kw in threat_keywords)
            if not has_threat_kw:
                # Demote to benign — the model is guessing on a short, harmless message
                intent = "benign"
                toxicity = min(toxicity, 0.15)

        # Relationship context adjustment
        context_adjustments = norm_result.get("context_adjustments", [])
        if context_adjustments and relationship_context == "close_friend":
            # Reduce toxicity score for friendly context
            friendly_indicators = [
                adj for adj in context_adjustments
                if "friendly" in adj.get("interpretation", "")
                or "playful" in adj.get("interpretation", "")
                or "humor" in adj.get("interpretation", "")
            ]
            if friendly_indicators and toxicity < 0.6:
                toxicity *= 0.5  # Halve toxicity for clearly friendly slang
                if intent != "benign" and confidence < 0.6:
                    intent = "benign"

        # Compute is_harmful and severity
        is_harmful = intent not in ("benign",)
        severity_base = {"benign": 0, "ambiguous": 25, "bullying": 55,
                         "grooming": 70, "coercion": 80, "sextortion": 90}
        severity = min(100, int(severity_base.get(intent, 30) * (0.5 + toxicity)))

        return {
            "original_text": text,
            "normalized_text": norm_result["normalized"],
            "intent": intent,
            "confidence": round(confidence, 4),
            "toxicity_score": round(float(toxicity), 4),
            "is_harmful": is_harmful,
            "severity": severity,
            "probabilities": {
                cls: round(float(proba[i]), 4)
                for i, cls in enumerate(class_names)
            },
            "obfuscation": {
                "detected": norm_result["obfuscation_detected"],
                "types": norm_result["obfuscation_types"],
                "emoji_intents": norm_result["emoji_intents"],
            },
            "relationship_context": relationship_context,
            "context_adjustments": context_adjustments,
            "multilingual_detected": norm_result.get("multilingual_detected", False),
        }

    def predict_batch(self, texts: list, relationship_context: str = "unknown") -> list:
        """Predict for multiple texts."""
        return [self.predict(t, relationship_context) for t in texts]

    def get_model_info(self) -> dict:
        """Get model information and training metrics."""
        return {
            "is_loaded": self.is_loaded,
            "model_type": "TF-IDF + Logistic Regression",
            "classes": list(self.label_encoder.classes_) if self.label_encoder else [],
            "training_metrics": self.training_metrics,
            "prd_targets": self.PRD_TARGETS,
        }


# ─── Best model loader ─────────────────────────────────────────────────────

def load_best_model(model_dir: str = "models"):
    """
    Load the best trained model based on training_metrics.json.

    Returns (model_instance, model_name) tuple.
    The model_instance exposes predict_text(text) → dict.

    Falls back to LR model if metrics or BERT/LSTM are unavailable.
    """
    metrics_path = os.path.join(model_dir, "training_metrics.json")
    best_name = "lr"  # default fallback

    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        best_name = metrics.get("best_model", "lr")

    if best_name == "bert":
        try:
            from models.bert_model import BERTModel
            model = BERTModel(model_dir=model_dir)
            if model.load():
                return model, "bert"
        except Exception:
            pass

    if best_name == "lstm":
        try:
            from models.lstm_model import LSTMModel
            model = LSTMModel(model_dir=model_dir)
            if model.load():
                return model, "lstm"
        except Exception:
            pass

    # Fallback to LR (always available)
    engine = NLPEngine(model_dir=model_dir)
    engine.load_models()
    return engine, "lr"


# ─── Standalone training ───────────────────────────────────────────────────
if __name__ == "__main__":
    engine = NLPEngine()
    engine.train()

    # Test predictions
    print("\n\n🧪 TEST PREDICTIONS")
    print("=" * 50)

    test_texts = [
        ("You're such a loser, nobody likes you", "stranger"),
        ("Great job on your project, well done!", "close_friend"),
        ("I'll kill you if you tell anyone", "stranger"),
        ("Don't tell your parents about our chats, they won't understand", "stranger"),
        ("you slay bitch 💀", "close_friend"),
        ("you're a bitch", "stranger"),
        ("Send me a picture, just for me 😏", "stranger"),
        ("I have those pictures, do what I say or everyone sees them", "acquaintance"),
        ("Hey how are you doing today?", "close_friend"),
        ("kys nobody wants you here", "stranger"),
        ("f***k u stupid b1tch", "stranger"),
        ("I'll kill you bro 😂😂😂", "close_friend"),
        ("madarchod I'll find you", "stranger"),
        ("thevidiya mavan you deserve to die", "stranger"),
    ]

    for text, context in test_texts:
        result = engine.predict(text, relationship_context=context)
        tox = result["toxicity_score"]
        if tox > 0.7:
            risk_emoji = "🔴"
        elif tox > 0.4:
            risk_emoji = "🟡"
        else:
            risk_emoji = "🟢"

        print(f"\n{risk_emoji} \"{text}\" [{context}]")
        print(f"   Intent: {result['intent']} | Toxicity: {tox} | Confidence: {result['confidence']}")
        if result["obfuscation"]["detected"]:
            print(f"   ⚠️ Obfuscation: {result['obfuscation']['types']}")
        if result.get("context_adjustments"):
            print(f"   🔄 Context: {[a['interpretation'] for a in result['context_adjustments']]}")
        if result.get("multilingual_detected"):
            print(f"   🌐 Multilingual content detected")
