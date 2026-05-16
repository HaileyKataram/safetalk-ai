"""
Safetalk.ai — Data Augmentation Utilities
===========================================
Text augmentation for training data expansion:
  - Obfuscation variant generation (leet, spacing, repetition)
  - Synonym replacement
  - Minority-class oversampling helper
  - Configurable augmentation factor

Used by the training pipeline to balance classes and improve robustness.
"""

import random
import re
from typing import List, Optional
import pandas as pd


# ─── Obfuscation variant mapping ──────────────────────────────────────────
OBFUSCATED_MAP = {
    "fuck": ["f**k", "f***", "fck", "f u c k", "fuuuck", "fvck", "phuck", "f@ck", "fuk"],
    "shit": ["sh*t", "sh1t", "$hit", "shyt", "shiit", "s h i t"],
    "bitch": ["b*tch", "b1tch", "biatch", "b!tch", "bytch"],
    "kill": ["k1ll", "ki11", "kiiill", "k!ll"],
    "die": ["d1e", "d!e", "dye"],
    "sex": ["s3x", "s*x", "sexx", "s e x"],
    "nude": ["n00d", "nud3", "n*de"],
    "ass": ["@ss", "@$$", "a$$", "azz"],
    "stupid": ["st00pid", "stup1d", "stoopid"],
    "ugly": ["ugl1", "uglyy", "ug1y"],
    "hate": ["h8", "h@te", "haate"],
    "rape": ["r@pe", "r4pe"],
    "dick": ["d1ck", "d!ck"],
    "loser": ["l0ser", "looser", "l0s3r"],
}

# ─── Synonym replacement sets ─────────────────────────────────────────────
SYNONYM_MAP = {
    "stupid": ["dumb", "brainless", "idiotic", "moronic"],
    "ugly": ["hideous", "grotesque", "repulsive", "gross"],
    "loser": ["failure", "nobody", "worthless", "waste"],
    "kill": ["destroy", "end", "eliminate"],
    "hate": ["despise", "loathe", "detest"],
    "shut up": ["be quiet", "silence", "zip it", "stfu"],
}


def obfuscate_text(text: str, probability: float = 0.3) -> str:
    """Apply random obfuscation to harmful words in text."""
    result = text
    for word, variants in OBFUSCATED_MAP.items():
        if word in result.lower() and random.random() < probability:
            result = re.sub(
                re.escape(word), random.choice(variants),
                result, flags=re.IGNORECASE, count=1,
            )
    return result


def generate_leet_variant(text: str) -> str:
    """Convert text to leet-speak variant."""
    leet_map = {"a": ["@", "4"], "e": ["3"], "i": ["1", "!"],
                "o": ["0"], "s": ["5", "$"], "t": ["7", "+"]}
    result = []
    for char in text.lower():
        if char in leet_map and random.random() < 0.5:
            result.append(random.choice(leet_map[char]))
        else:
            result.append(char)
    return "".join(result)


def generate_spacing_variant(text: str) -> str:
    """Add deliberate spacing to words."""
    words = text.split()
    result = []
    for word in words:
        if len(word) > 3 and random.random() < 0.4:
            separator = random.choice([" ", "-", "."])
            result.append(separator.join(word))
        else:
            result.append(word)
    return " ".join(result)


def generate_repetition_variant(text: str) -> str:
    """Add character repetition to words."""
    result = []
    for char in text:
        if char.isalpha() and random.random() < 0.15:
            result.append(char * random.randint(2, 4))
        else:
            result.append(char)
    return "".join(result)


def synonym_replace(text: str) -> str:
    """Replace words with synonyms where available."""
    words = text.lower().split()
    result = []
    for word in words:
        if word in SYNONYM_MAP and random.random() < 0.4:
            result.append(random.choice(SYNONYM_MAP[word]))
        else:
            result.append(word)
    return " ".join(result)


def augment_message(text: str, num_variants: int = 3) -> List[str]:
    """
    Generate augmented variants of a message.

    Returns list of augmented text variants.
    """
    variants = []
    augmentation_fns = [
        obfuscate_text,
        generate_leet_variant,
        generate_spacing_variant,
        generate_repetition_variant,
        synonym_replace,
    ]
    for _ in range(num_variants):
        fn = random.choice(augmentation_fns)
        variants.append(fn(text))
    return variants


def augment_minority_classes(df: pd.DataFrame,
                             target_column: str = "intent",
                             text_column: str = "text",
                             min_samples: Optional[int] = None,
                             augmentation_factor: float = 1.5,
                             seed: int = 42) -> pd.DataFrame:
    """
    Augment minority classes to reduce class imbalance.

    For each class with fewer samples than the median, generate
    augmented variants to bring it closer to the median.

    Args:
        df: DataFrame with text and intent columns
        target_column: label column name
        text_column: text column name
        min_samples: minimum samples per class (default: median count)
        augmentation_factor: how aggressively to augment (1.0 = up to median)
        seed: random seed

    Returns:
        Augmented DataFrame.
    """
    random.seed(seed)
    counts = df[target_column].value_counts()
    if min_samples is None:
        min_samples = int(counts.median() * augmentation_factor)

    augmented_rows = []
    for label, count in counts.items():
        if count < min_samples:
            deficit = min_samples - count
            label_df = df[df[target_column] == label]

            for _ in range(deficit):
                row = label_df.sample(1, random_state=random.randint(0, 99999)).iloc[0]
                variants = augment_message(row[text_column], num_variants=1)
                new_row = row.copy()
                new_row[text_column] = variants[0]
                augmented_rows.append(new_row)

    if augmented_rows:
        aug_df = pd.DataFrame(augmented_rows)
        combined = pd.concat([df, aug_df], ignore_index=True)
        return combined

    return df


if __name__ == "__main__":
    test_texts = [
        "kill yourself you loser",
        "send me your pictures",
        "fuck you bitch",
    ]

    print("📊 Data Augmentation Demo")
    print("=" * 50)

    for text in test_texts:
        print(f"\n📝 Original: {text}")
        variants = augment_message(text, num_variants=4)
        for i, v in enumerate(variants):
            print(f"   Variant {i+1}: {v}")
