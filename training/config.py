"""
Safetalk.ai — Training Pipeline Configuration
================================================
Central configuration for all training, preprocessing, and evaluation.
All paths, hyperparameters, label mappings, and feature flags live here.
"""

import os
from pathlib import Path

# ─── Paths ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_DIR = PROJECT_ROOT / "models"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
FEEDBACK_DIR = PROJECT_ROOT / "feedback"

# ─── Random seed (reproducibility) ────────────────────────────────────────
RANDOM_SEED = 42

# ─── Unified label schema (PRD) ───────────────────────────────────────────
LABELS = ["benign", "bullying", "grooming", "coercion", "sextortion", "ambiguous"]
NUM_LABELS = len(LABELS)

# ─── Label mapping from external datasets ──────────────────────────────────
# Maps source labels  →  unified SafeTalk labels
LABEL_MAP = {
    # cyberbullying_dataset_1000.csv
    "bullying": "bullying",
    "non-bullying": "benign",
    # cleaned_data.csv / cyberbullying_tweets.csv  (saurabhshahane 6-class)
    "not_cyberbullying": "benign",
    "religion": "bullying",
    "age": "bullying",
    "gender": "bullying",
    "ethnicity": "bullying",
    "other_cyberbullying": "bullying",
    # binary oh_label from parsed datasets
    "oh_1": "bullying",   # offensive/hateful
    "oh_0": "benign",     # not offensive
    # synthetic behavioral dataset
    "benign": "benign",
    "grooming": "grooming",
    "coercion": "coercion",
    "sextortion": "sextortion",
    "ambiguous": "ambiguous",
}

# ─── Dataset sampling limits ──────────────────────────────────────────────
# Cap samples per parsed dataset to maintain class balance
MAX_SAMPLES_PER_PARSED_DATASET = 2500
MAX_SAMPLES_CLEANED_DATA = 5000
MAX_SAMPLES_TWEETS = 5000

# ─── Train / Validation / Test split ──────────────────────────────────────
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# ─── TF-IDF + Logistic Regression ─────────────────────────────────────────
LR_CONFIG = {
    "tfidf_max_features": 15000,
    "tfidf_ngram_range": (1, 3),
    "tfidf_min_df": 2,
    "tfidf_max_df": 0.95,
    "tfidf_sublinear_tf": True,
    "lr_max_iter": 1000,
    "lr_C": 1.0,
    "lr_solver": "lbfgs",
    "lr_class_weight": "balanced",
}

# ─── LSTM (PyTorch BiLSTM) ─────────────────────────────────────────────────
LSTM_CONFIG = {
    "vocab_size": 20000,
    "embedding_dim": 128,
    "hidden_dim": 128,
    "num_layers": 2,
    "dropout": 0.3,
    "bidirectional": True,
    "max_seq_length": 128,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "epochs": 15,
    "patience": 3,       # early stopping patience
}

# ─── BERT / DistilBERT ────────────────────────────────────────────────────
BERT_CONFIG = {
    "model_name": "distilbert-base-uncased",
    "max_length": 128,
    "batch_size": 16,
    "learning_rate": 2e-5,
    "epochs": 3,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "patience": 2,
    "fp16": False,    # set True if GPU supports it
}

# ─── Severity mapping ─────────────────────────────────────────────────────
# Maps intent → base severity score (0-100) before confidence adjustment
SEVERITY_BASE = {
    "benign": 0,
    "ambiguous": 25,
    "bullying": 55,
    "grooming": 70,
    "coercion": 80,
    "sextortion": 90,
}

# ─── Tone mapping for AI Counsellor ───────────────────────────────────────
TONE_MAP = {
    "benign": "friendly_supportive",
    "ambiguous": "gentle_inquiry",
    "bullying": "empathetic_validating",
    "grooming": "calm_protective",
    "coercion": "urgent_empowering",
    "sextortion": "crisis_supportive",
}

ACTION_MAP = {
    "benign": "continue_monitoring",
    "ambiguous": "gentle_check_in",
    "bullying": "encourage_block_report",
    "grooming": "educate_boundaries",
    "coercion": "safety_plan_escalate",
    "sextortion": "immediate_safety_plan",
}

# ─── PRD target metrics ───────────────────────────────────────────────────
PRD_TARGETS = {
    "precision_high": 0.85,
    "recall": 0.80,
    "f1_overall": 0.82,
    "false_positive_rate": 0.10,
}

# ─── Model artifact filenames ──────────────────────────────────────────────
ARTIFACTS = {
    "lr_model": "lr_model.pkl",
    "tfidf_vectorizer": "tfidf_vectorizer.pkl",
    "label_encoder": "label_encoder.pkl",
    "lstm_model": "lstm_model.pt",
    "lstm_tokenizer": "lstm_tokenizer.pkl",
    "bert_model_dir": "bert_finetuned",
    "training_metrics": "training_metrics.json",
}
