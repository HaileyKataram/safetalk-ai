"""
Safetalk.ai — Data Preprocessing Pipeline
============================================
Loads all datasets via data_loader, cleans text, engineers features,
and splits into train/val/test sets ready for model training.

Features engineered:
  - text_length, uppercase_ratio, exclamation_count
  - is_harmful (binary), severity_score (0-100)
  - profanity_count
"""

import re
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional

logger = logging.getLogger("safetalk.preprocess")


# ─── Text cleaning ─────────────────────────────────────────────────────────

def clean_text(text: str, emoji_slang: Optional[dict] = None,
               normalizer=None) -> str:
    """
    Clean and normalize a single text string.

    Pipeline:
      1. Optional: run TextNormalizer (leet, profanity, emoji, slang)
      2. Lowercase
      3. Remove URLs
      4. Remove HTML tags
      5. Remove @mentions (keep the word after @)
      6. Remove hashtag symbol (keep word)
      7. Expand slang from emoji_slang_dictionary
      8. Normalize repeated characters (3+ → 2)
      9. Remove special characters (keep alphanumeric + basic punct)
      10. Collapse whitespace
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Optional deep normalization via TextNormalizer
    if normalizer:
        try:
            result = normalizer.normalize(text)
            text = result["normalized"]
        except Exception:
            pass

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove @mentions but keep the word  (@john → john)
    text = re.sub(r"@(\w+)", r"\1", text)

    # Remove # symbol but keep word  (#bullying → bullying)
    text = re.sub(r"#(\w+)", r"\1", text)

    # Expand slang from emoji_slang_dictionary
    if emoji_slang:
        slang_dict = emoji_slang.get("slang_dictionary", {})
        for slang, expansion in slang_dict.items():
            if isinstance(expansion, dict):
                expansion = expansion.get("meaning", str(expansion))
            pattern = r"\b" + re.escape(slang) + r"\b"
            text = re.sub(pattern, str(expansion), text, flags=re.IGNORECASE)

    # Normalize repeated characters (fuuuuck → fuuck)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # Keep alphanumeric, basic punctuation, brackets
    text = re.sub(r"[^\w\s\[\].,!?'\-]", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ─── Feature engineering ──────────────────────────────────────────────────

# Common profanity words for counting
_PROFANITY_SET = {
    "fuck", "shit", "bitch", "ass", "dick", "cunt", "pussy", "nigger",
    "whore", "slut", "bastard", "damn", "hell", "kill", "die", "rape",
    "nude", "sex", "porn", "kys", "stfu", "gtfo", "idiot", "stupid",
    "loser", "ugly", "fat", "retard", "dumb",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived feature columns to the DataFrame.

    New columns:
      - text_length: character count
      - word_count: word count
      - uppercase_ratio: fraction of uppercase chars in original text
      - exclamation_count: number of ! in text
      - profanity_count: count of profanity words
      - is_harmful: binary (1 if intent != benign)
      - severity_score: 0-100 based on intent + toxicity_score
    """
    from training.config import SEVERITY_BASE

    df = df.copy()

    df["text_length"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len().fillna(0).astype(int)

    # Uppercase ratio (computed on un-lowercased text if available, else on text)
    df["uppercase_ratio"] = df["text"].apply(
        lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1)
    )

    df["exclamation_count"] = df["text"].str.count("!")

    # Profanity count
    df["profanity_count"] = df["text"].apply(
        lambda t: sum(1 for w in t.lower().split() if w in _PROFANITY_SET)
    )

    # Binary harmful label
    df["is_harmful"] = (df["intent"] != "benign").astype(int)

    # Severity score (0-100)
    df["severity_score"] = df.apply(
        lambda row: min(100, int(
            SEVERITY_BASE.get(row["intent"], 30)
            * (0.5 + (row.get("toxicity_score", 0.5) if not pd.isna(row.get("toxicity_score")) else 0.5))
        )),
        axis=1,
    )

    return df


# ─── Split ─────────────────────────────────────────────────────────────────

def split_dataset(df: pd.DataFrame,
                  train_ratio: float = 0.80,
                  val_ratio: float = 0.10,
                  test_ratio: float = 0.10,
                  seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified split into train / val / test.

    Returns (train_df, val_df, test_df).
    """
    from sklearn.model_selection import train_test_split

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    # First split: train+val vs test
    train_val, test = train_test_split(
        df, test_size=test_ratio, random_state=seed,
        stratify=df["intent"],
    )

    # Second split: train vs val (adjust ratio relative to train_val)
    val_relative = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val, test_size=val_relative, random_state=seed,
        stratify=train_val["intent"],
    )

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ─── Full pipeline ────────────────────────────────────────────────────────

def prepare_dataset(dataset_dir: Optional[Path] = None,
                    use_normalizer: bool = False,
                    include_feedback: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    End-to-end: load → clean → engineer features → split.

    Returns (train_df, val_df, test_df) with columns:
        text, intent, toxicity_score, source,
        text_length, word_count, uppercase_ratio, exclamation_count,
        profanity_count, is_harmful, severity_score
    """
    from preprocessing.data_loader import load_all_datasets, load_emoji_slang_dict
    from training.config import TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED

    logger.info("📥 Loading all datasets ...")
    df = load_all_datasets(dataset_dir, include_feedback=include_feedback)

    # Load emoji slang dictionary
    emoji_slang = load_emoji_slang_dict(dataset_dir)

    # Optionally use TextNormalizer for deeper cleaning
    normalizer = None
    if use_normalizer:
        try:
            from server.text_normalizer import TextNormalizer
            normalizer = TextNormalizer()
            logger.info("  Using TextNormalizer for deep cleaning")
        except ImportError:
            logger.warning("  TextNormalizer not available, using basic cleaning")

    # Clean text
    logger.info("🧹 Cleaning text ...")
    df["text"] = df["text"].apply(lambda t: clean_text(t, emoji_slang, normalizer))
    df = df[df["text"].str.len() > 2]

    # Engineer features
    logger.info("🔧 Engineering features ...")
    df = engineer_features(df)

    # Remove any remaining nulls
    df = df.dropna(subset=["text", "intent"])

    # Split
    logger.info("✂️  Splitting dataset ...")
    train_df, val_df, test_df = split_dataset(
        df, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED
    )

    logger.info(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    logger.info(f"  Train distribution:\n{train_df['intent'].value_counts().to_string()}")

    return train_df, val_df, test_df


# ─── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    train_df, val_df, test_df = prepare_dataset()
    print(f"\n✅ Dataset prepared:")
    print(f"   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"\n   Columns: {list(train_df.columns)}")
    print(f"\n   Sample:\n{train_df.head(3)}")
