"""
Safetalk.ai — Unified Dataset Loader
=======================================
Auto-discovers and loads ALL datasets from the /dataset/ directory.
Each dataset has a dedicated adapter function that normalises columns to:
    text  |  intent  |  toxicity_score  |  source

Label mapping is controlled by training/config.py LABEL_MAP.
"""

import os
import json
import logging
import pandas as pd
from pathlib import Path
from typing import List, Optional

# ─── Setup ─────────────────────────────────────────────────────────────────
logger = logging.getLogger("safetalk.data_loader")

# Lazy import to avoid circular deps at module level
def _get_config():
    from training.config import (
        DATASET_DIR, LABEL_MAP, LABELS, RANDOM_SEED,
        MAX_SAMPLES_PER_PARSED_DATASET, MAX_SAMPLES_CLEANED_DATA,
        MAX_SAMPLES_TWEETS,
    )
    return {
        "DATASET_DIR": DATASET_DIR,
        "LABEL_MAP": LABEL_MAP,
        "LABELS": LABELS,
        "RANDOM_SEED": RANDOM_SEED,
        "MAX_PARSED": MAX_SAMPLES_PER_PARSED_DATASET,
        "MAX_CLEANED": MAX_SAMPLES_CLEANED_DATA,
        "MAX_TWEETS": MAX_SAMPLES_TWEETS,
    }


# ─── Per-dataset adapters ──────────────────────────────────────────────────

def _load_cyberbullying_1000(path: Path, cfg: dict) -> pd.DataFrame:
    """cyberbullying_dataset_1000.csv  —  text | label | toxicity_score"""
    df = pd.read_csv(path)
    df = df.rename(columns={"label": "raw_label"})
    df["intent"] = df["raw_label"].map(cfg["LABEL_MAP"]).fillna("benign")
    if "toxicity_score" not in df.columns:
        df["toxicity_score"] = df["intent"].apply(lambda x: 0.0 if x == "benign" else 0.7)
    df["source"] = "cyberbullying_1000"
    return df[["text", "intent", "toxicity_score", "source"]].dropna(subset=["text"])


def _load_cleaned_data(path: Path, cfg: dict) -> pd.DataFrame:
    """cleaned_data.csv  —  text | label | label_id  (6-class cyberbullying)"""
    df = pd.read_csv(path)
    df = df.rename(columns={"label": "raw_label"})
    df["intent"] = df["raw_label"].map(cfg["LABEL_MAP"]).fillna("bullying")
    df["toxicity_score"] = df["intent"].apply(lambda x: 0.0 if x == "benign" else 0.65)
    df["source"] = "cleaned_data"
    df = df[["text", "intent", "toxicity_score", "source"]].dropna(subset=["text"])
    if len(df) > cfg["MAX_CLEANED"]:
        df = df.groupby("intent", group_keys=False).apply(
            lambda g: g.sample(min(len(g), cfg["MAX_CLEANED"] // 2), random_state=cfg["RANDOM_SEED"])
        )
    return df


def _load_cyberbullying_tweets(path: Path, cfg: dict) -> pd.DataFrame:
    """cyberbullying_tweets.csv  —  tweet_text | cyberbullying_type"""
    df = pd.read_csv(path)
    df = df.rename(columns={"tweet_text": "text", "cyberbullying_type": "raw_label"})
    df["intent"] = df["raw_label"].map(cfg["LABEL_MAP"]).fillna("bullying")
    df["toxicity_score"] = df["intent"].apply(lambda x: 0.0 if x == "benign" else 0.65)
    df["source"] = "cyberbullying_tweets"
    df = df[["text", "intent", "toxicity_score", "source"]].dropna(subset=["text"])
    if len(df) > cfg["MAX_TWEETS"]:
        df = df.groupby("intent", group_keys=False).apply(
            lambda g: g.sample(min(len(g), cfg["MAX_TWEETS"] // 2), random_state=cfg["RANDOM_SEED"])
        )
    return df


def _load_parsed_binary(path: Path, dataset_name: str, cfg: dict) -> pd.DataFrame:
    """
    Loads any of the saurabhshahane parsed datasets.
    Schema:  ... | Text | ... | oh_label (0/1)
    Maps:  oh_label=1 → bullying, oh_label=0 → benign
    For sexism/racism datasets, we refine the mapping.
    """
    df = pd.read_csv(path)

    # Find text column (usually 'Text', sometimes else)
    text_col = None
    for candidate in ["Text", "text", "Comment", "comment"]:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        logger.warning(f"No text column found in {path}, skipping")
        return pd.DataFrame(columns=["text", "intent", "toxicity_score", "source"])

    df = df.rename(columns={text_col: "text"})

    # Map oh_label
    if "oh_label" in df.columns:
        # Refine harmful label based on dataset source name
        harmful_label = "bullying"
        if "racism" in dataset_name:
            harmful_label = "bullying"  # racism → bullying (harassment subtype)
        elif "sexism" in dataset_name:
            harmful_label = "bullying"  # sexism → bullying
        elif "toxicity" in dataset_name:
            harmful_label = "bullying"  # toxicity → bullying
        elif "aggression" in dataset_name:
            harmful_label = "bullying"
        elif "attack" in dataset_name:
            harmful_label = "bullying"

        df["intent"] = df["oh_label"].map({1: harmful_label, 0: "benign"}).fillna("benign")
        df["toxicity_score"] = df["oh_label"].astype(float)
    else:
        df["intent"] = "benign"
        df["toxicity_score"] = 0.0

    df["source"] = dataset_name
    df["text"] = df["text"].astype(str).str.strip().str.strip("\"'")
    df = df[["text", "intent", "toxicity_score", "source"]].dropna(subset=["text"])

    # Sample to cap
    if len(df) > cfg["MAX_PARSED"]:
        df = df.groupby("intent", group_keys=False).apply(
            lambda g: g.sample(min(len(g), cfg["MAX_PARSED"] // 2), random_state=cfg["RANDOM_SEED"])
        )
    return df


def _load_synthetic_json(path: Path, cfg: dict) -> pd.DataFrame:
    """synthetic_behavioral_dataset.json  —  thread conversations"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for msg in data:
        rows.append({
            "text": msg.get("text", ""),
            "intent": cfg["LABEL_MAP"].get(msg.get("intent_category", "benign"), "benign"),
            "toxicity_score": msg.get("escalation_score", 0.5),
            "source": "synthetic_json",
        })
    return pd.DataFrame(rows)


def _load_synthetic_csv(path: Path, cfg: dict) -> pd.DataFrame:
    """synthetic_behavioral_dataset.csv  —  tabular with behavioral columns"""
    df = pd.read_csv(path)
    if "text" not in df.columns:
        logger.warning("synthetic CSV has no 'text' column, skipping")
        return pd.DataFrame(columns=["text", "intent", "toxicity_score", "source"])

    if "intent_category" in df.columns:
        df["intent"] = df["intent_category"].map(cfg["LABEL_MAP"]).fillna("benign")
    else:
        df["intent"] = "benign"

    if "toxicity_score" not in df.columns:
        df["toxicity_score"] = df["intent"].apply(lambda x: 0.0 if x == "benign" else 0.6)

    df["source"] = "synthetic_csv"
    return df[["text", "intent", "toxicity_score", "source"]].dropna(subset=["text"])


def _load_feedback(feedback_dir: Path, cfg: dict) -> pd.DataFrame:
    """Load reviewed user feedback for retraining."""
    feedback_path = feedback_dir / "user_feedback.json"
    if not feedback_path.exists():
        return pd.DataFrame(columns=["text", "intent", "toxicity_score", "source"])

    try:
        import sys
        sys.path.insert(0, str(feedback_dir.parent))
        from server.feedback_handler import FeedbackHandler
        fh = FeedbackHandler()
        data = fh.export_for_retraining(only_reviewed=True)
        if not data:
            return pd.DataFrame(columns=["text", "intent", "toxicity_score", "source"])
        df = pd.DataFrame(data)
        df["source"] = "user_feedback"
        if "toxicity_score" not in df.columns:
            df["toxicity_score"] = 0.5
        return df[["text", "intent", "toxicity_score", "source"]].dropna(subset=["text"])
    except Exception as e:
        logger.warning(f"Could not load feedback: {e}")
        return pd.DataFrame(columns=["text", "intent", "toxicity_score", "source"])


# ─── Emoji / slang dictionary ──────────────────────────────────────────────

def load_emoji_slang_dict(dataset_dir: Optional[Path] = None) -> dict:
    """Load the emoji_slang_dictionary.json for use in preprocessing."""
    cfg = _get_config()
    base = dataset_dir or cfg["DATASET_DIR"]
    path = base / "data" / "emoji_slang_dictionary.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# ─── Master loader ─────────────────────────────────────────────────────────

def load_all_datasets(dataset_dir: Optional[Path] = None,
                      include_feedback: bool = True) -> pd.DataFrame:
    """
    Auto-discover and load ALL datasets from the /dataset/ directory.

    Returns a single DataFrame with columns:
        text | intent | toxicity_score | source
    """
    cfg = _get_config()
    base = dataset_dir or cfg["DATASET_DIR"]
    base = Path(base)
    dfs: List[pd.DataFrame] = []

    logger.info(f"Scanning datasets in {base} ...")

    # ── 1. cyberbullying_dataset_1000.csv ──────────────────────────────────
    p = base / "cyberbullying_dataset_1000.csv"
    if p.exists():
        df = _load_cyberbullying_1000(p, cfg)
        logger.info(f"  📂 cyberbullying_1000: {len(df)} samples")
        dfs.append(df)

    # ── 2. cleaned_data.csv ───────────────────────────────────────────────
    p = base / "data" / "cleaned_data.csv"
    if p.exists():
        df = _load_cleaned_data(p, cfg)
        logger.info(f"  📂 cleaned_data: {len(df)} samples")
        dfs.append(df)

    # ── 3. cyberbullying_tweets.csv ───────────────────────────────────────
    p = base / "data" / "cyberbullying_tweets.csv"
    if p.exists():
        df = _load_cyberbullying_tweets(p, cfg)
        logger.info(f"  📂 cyberbullying_tweets: {len(df)} samples")
        dfs.append(df)

    # ── 4. All saurabhshahane parsed datasets ─────────────────────────────
    saurabh_dir = base / "saurabhshahane__cyberbullying__dataset"
    if saurabh_dir.exists():
        for sub in sorted(saurabh_dir.iterdir()):
            if sub.is_dir():
                csv_file = sub / sub.name
                if csv_file.exists() and csv_file.suffix == ".csv":
                    df = _load_parsed_binary(csv_file, sub.name, cfg)
                    logger.info(f"  📂 {sub.name}: {len(df)} samples")
                    dfs.append(df)

    # ── 5. Synthetic behavioral JSON ──────────────────────────────────────
    p = base / "synthetic_behavioral_dataset.json"
    if p.exists():
        df = _load_synthetic_json(p, cfg)
        logger.info(f"  📂 synthetic_json: {len(df)} samples")
        dfs.append(df)

    # ── 6. Synthetic behavioral CSV ───────────────────────────────────────
    p = base / "synthetic_behavioral_dataset.csv"
    if p.exists():
        df = _load_synthetic_csv(p, cfg)
        logger.info(f"  📂 synthetic_csv: {len(df)} samples")
        dfs.append(df)

    # ── 6.5 Synthetic Multilingual CSV ────────────────────────────────────
    p = base / "Synthetic_Behavioral_Dataset_multi_lang" / "messages_flat.csv"
    if p.exists():
        df = _load_synthetic_csv(p, cfg)
        df["source"] = "synthetic_multilang_csv"
        logger.info(f"  📂 synthetic_multilang_csv: {len(df)} samples")
        dfs.append(df)

    # ── 7. User feedback ──────────────────────────────────────────────────
    if include_feedback:
        from training.config import FEEDBACK_DIR
        df = _load_feedback(FEEDBACK_DIR, cfg)
        if len(df) > 0:
            logger.info(f"  📂 user_feedback: {len(df)} samples")
            dfs.append(df)

    # ── Combine ───────────────────────────────────────────────────────────
    if not dfs:
        raise FileNotFoundError(
            "No datasets found! Place CSV/JSON files in the dataset/ directory."
        )

    combined = pd.concat(dfs, ignore_index=True)

    # Validate labels — anything not in LABELS gets mapped to benign
    valid = set(cfg["LABELS"])
    combined["intent"] = combined["intent"].apply(lambda x: x if x in valid else "benign")

    # Remove empty / very short texts
    combined["text"] = combined["text"].astype(str)
    combined = combined[combined["text"].str.strip().str.len() > 2]

    # Deduplicate on text (keep first occurrence)
    before = len(combined)
    combined = combined.drop_duplicates(subset=["text"], keep="first")
    after = len(combined)
    if before != after:
        logger.info(f"  🔄 Removed {before - after} duplicate texts")

    logger.info(f"\n  📊 Combined dataset: {len(combined)} samples")
    logger.info(f"  📊 Class distribution:\n{combined['intent'].value_counts().to_string()}")
    logger.info(f"  📊 Sources: {combined['source'].value_counts().to_dict()}")

    return combined.reset_index(drop=True)
