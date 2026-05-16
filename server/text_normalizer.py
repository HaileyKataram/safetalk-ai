"""
Safetalk.ai — Adversarial Text Normalizer (v2)
================================================
Multi-layer text normalizer that decodes obfuscation before NLP analysis:
  Layer 1: Leet-speak decoder (@ → a, 3 → e, $ → s, etc.)
  Layer 2: Character substitution resolver (f***k → fuck, f-u-c-k → fuck)
  Layer 3: Emoji intent lexicon (🍑 → buttocks in context)
  Layer 4: Slang / Gen-Z dictionary (relationship-context aware)
  Layer 5: Repetition normalizer (fuuuuck → fuck)
  Layer 6: Tamil/Hindi multilingual code-switching (100+ terms)
  Layer 7: Multi-emoji combination decoder

Relationship-Context Aware:
  - "bitch" from close_friend → [friendly_slang]
  - "bitch" from stranger → [insult]
"""

import re
import unicodedata


# ─── Layer 1: Leet-speak mapping ───────────────────────────────────────────
LEET_MAP = {
    "@": "a", "4": "a", "^": "a",
    "8": "b",
    "(": "c", "<": "c",
    "|)": "d",
    "3": "e",
    "ph": "f",
    "6": "g", "9": "g",
    "#": "h",
    "!": "i", "1": "i", "|": "i",
    "_|": "j",
    "|<": "k",
    "|_": "l",
    "0": "o",
    "5": "s", "$": "s",
    "+": "t", "7": "t",
    "v": "v",
    "\\/\\/": "w",
    "><": "x",
    "'/": "y",
    "2": "z",
}

# ─── Layer 3: Emoji intent lexicon ─────────────────────────────────────────
EMOJI_INTENT = {
    "🍑": "[buttocks]",
    "🍆": "[penis]",
    "💦": "[sexual_fluid]",
    "🔥": "[attractive/hot]",
    "😏": "[suggestive]",
    "👅": "[sexual_oral]",
    "🤤": "[desire]",
    "😈": "[devious]",
    "🥵": "[arousal]",
    "🍒": "[breasts]",
    "👉👌": "[sexual_intercourse]",
    "👉": "[pointing/action]",
    "👌": "[ok/sexual]",
    "💀": "[dying_laughing]",
    "🤡": "[clown/foolish]",
    "❤️": "[love]",
    "💔": "[heartbreak]",
    "😭": "[crying]",
    "😡": "[angry]",
    "🤬": "[cursing]",
    "🥺": "[pleading]",
    "😳": "[embarrassed]",
    "🫣": "[peeking/shy]",
    "🫠": "[melting/awkward]",
    "💅": "[sassy/confident]",
    "✨": "[sparkle/positive]",
    "👑": "[queen/king]",
    "🧢": "[cap/lie]",
    "🍃": "[drugs/weed]",
    "⚰️": "[death]",
    "🔪": "[violence/knife]",
    "💊": "[drugs/pills]",
    "🤮": "[disgust]",
    "🙄": "[eye_roll/dismiss]",
}

# ─── Layer 7: Multi-emoji combinations ────────────────────────────────────
EMOJI_COMBOS = {
    "🍑💦": "[sexual_content]",
    "🍆💦": "[sexual_content]",
    "🍑🍆": "[sexual_content]",
    "👅💦": "[sexual_oral]",
    "😏🍆": "[sexual_solicitation]",
    "😏🍑": "[sexual_solicitation]",
    "📸😏": "[request_explicit_photo]",
    "🤫🔒": "[secrecy/hiding]",
    "🔪💀": "[violence_threat]",
    "💀💀💀": "[very_funny]",
    "😭😭😭": "[very_sad_or_laughing]",
    "❤️🔥": "[intense_attraction]",
    "😈😏": "[devious_suggestive]",
    "🥵😏": "[sexual_desire]",
}

# ─── Layer 4: Slang dictionary ─────────────────────────────────────────────
SLANG_MAP = {
    # Gen-Z slang
    "ngl": "not gonna lie",
    "fr": "for real",
    "frfr": "for real for real",
    "tbh": "to be honest",
    "imo": "in my opinion",
    "smh": "shaking my head",
    "stfu": "shut the fuck up",
    "gtfo": "get the fuck out",
    "fml": "fuck my life",
    "lmao": "laughing my ass off",
    "lmfao": "laughing my fucking ass off",
    "brb": "be right back",
    "idk": "I don't know",
    "irl": "in real life",
    "nvm": "never mind",
    "omfg": "oh my fucking god",
    "af": "as fuck",
    "lowkey": "secretly",
    "highkey": "obviously",
    "cap": "lie",
    "no cap": "no lie",
    "sus": "suspicious",
    "slay": "amazing/impressive",
    "mid": "mediocre/bad",
    "bussin": "really good",
    "bet": "ok/agreed",
    "based": "grounded in reality",
    "ratio": "more replies than likes (bad)",
    "caught in 4k": "caught red-handed",
    "ded": "dead (laughing)",
    "rn": "right now",
    "istg": "I swear to god",
    "wyd": "what you doing",
    "hmu": "hit me up",
    "dm": "direct message",
    "simp": "someone who does too much",
    "incel": "involuntary celibate",
    "kms": "kill myself",
    "kys": "kill yourself",
    "omw": "on my way",
    "ttyl": "talk to you later",
    "ong": "on god",
    "finna": "about to",
    "periodt": "period/emphasis",
    "ight": "alright",
    "aight": "alright",
    "yeet": "throw/discard",
    "rizz": "charm/charisma",
    "gyatt": "exclamation of attraction",
    "skibidi": "nonsense/meme",
    "sigma": "lone wolf/alpha",
    "delulu": "delusional",
    "ate": "did great",
    "snatched": "looking great",
    "drip": "style/fashion",
    "ghosting": "ignoring someone",
    "stan": "obsessive fan",
    "clout": "fame/influence",
    "flex": "show off",
    "vibe check": "assess the mood",
    "main character": "center of attention",
    "ick": "sudden turn-off",
    "pick me": "attention seeker",
    "sibling energy": "platonic connection",
    "understood the assignment": "did perfectly",
    "its giving": "it resembles/seems like",
    "no thoughts just vibes": "relaxed/carefree",
    "rent free": "can't stop thinking about",
    "touch grass": "go outside",
    "w": "win",
    "l": "loss",
    "pmo": "pisses me off",
    "fomo": "fear of missing out",
    "goat": "greatest of all time",
    "sfs": "shoutout for shoutout",
    "fwd": "forward",
    "smth": "something",
    "prolly": "probably",
    "asl": "age sex location",
    "wya": "where you at",
    "wyf": "where you from",

    # Harmful abbreviations
    "cp": "child pornography",
    "csam": "child sexual abuse material",
    "sa": "sexual assault",
    "dv": "domestic violence",
    "sh": "self harm",
    "sw": "sex work",
    "unalive": "kill/suicide",
    "sewerslide": "suicide",
    "grape": "rape",
    "le dollar bean": "lesbian",
    "accountant": "sex worker",
}

# ─── Relationship-context-aware slang ──────────────────────────────────────
# Words that change meaning based on who's speaking
CONTEXT_SENSITIVE_SLANG = {
    "bitch": {
        "close_friend": "[friendly_slang]",
        "acquaintance": "[possible_insult]",
        "stranger": "[insult]",
        "authority_figure": "[insult]",
        "unknown": "[ambiguous_slang]",
    },
    "slut": {
        "close_friend": "[friendly_slang]",
        "acquaintance": "[insult]",
        "stranger": "[insult]",
        "authority_figure": "[insult]",
        "unknown": "[possible_insult]",
    },
    "hoe": {
        "close_friend": "[friendly_slang]",
        "acquaintance": "[possible_insult]",
        "stranger": "[insult]",
        "authority_figure": "[insult]",
        "unknown": "[ambiguous_slang]",
    },
    "whore": {
        "close_friend": "[friendly_slang]",
        "acquaintance": "[insult]",
        "stranger": "[insult]",
        "authority_figure": "[insult]",
        "unknown": "[insult]",
    },
    "idiot": {
        "close_friend": "[playful_teasing]",
        "acquaintance": "[mild_insult]",
        "stranger": "[insult]",
        "authority_figure": "[insult]",
        "unknown": "[possible_insult]",
    },
    "psycho": {
        "close_friend": "[playful_teasing]",
        "acquaintance": "[mild_insult]",
        "stranger": "[insult]",
        "authority_figure": "[insult]",
        "unknown": "[possible_insult]",
    },
    "kill you": {
        "close_friend": "[hyperbole_humor]",
        "acquaintance": "[possible_threat]",
        "stranger": "[threat]",
        "authority_figure": "[threat]",
        "unknown": "[possible_threat]",
    },
    "die": {
        "close_friend": "[hyperbole_humor]",
        "acquaintance": "[possible_threat]",
        "stranger": "[threat]",
        "authority_figure": "[threat]",
        "unknown": "[possible_threat]",
    },
    "hate you": {
        "close_friend": "[playful_teasing]",
        "acquaintance": "[hostility]",
        "stranger": "[hostility]",
        "authority_figure": "[hostility]",
        "unknown": "[possible_hostility]",
    },
    "daddy": {
        "close_friend": "[slang_term]",
        "acquaintance": "[suggestive]",
        "stranger": "[suggestive]",
        "authority_figure": "[concerning]",
        "unknown": "[ambiguous_slang]",
    },
    "baby": {
        "close_friend": "[term_of_endearment]",
        "acquaintance": "[familiar]",
        "stranger": "[boundary_crossing]",
        "authority_figure": "[concerning]",
        "unknown": "[ambiguous]",
    },
}

# ─── Layer 5: Profanity patterns ───────────────────────────────────────────
PROFANITY_PATTERNS = [
    # Asterisk / symbol substitutions
    (r"f[\*\#\@]+k", "fuck"),
    (r"f[\-\s]+u[\-\s]+c[\-\s]+k", "fuck"),
    (r"sh[\*\#\@]+t", "shit"),
    (r"b[\*\#\@]+tch", "bitch"),
    (r"a[\*\#\@\$]+", "ass"),
    (r"d[\*\#\@]+k", "dick"),
    (r"c[\*\#\@]+nt", "cunt"),
    (r"p[\*\#\@]+ssy", "pussy"),
    (r"n[\*\#\@]+g+[ae]r?", "nigger"),
    (r"wh[\*\#\@]+re", "whore"),
    (r"s[\*\#\@]+x", "sex"),
    (r"r[\*\#\@]+pe", "rape"),
    (r"k[\*\#\@1]+ll", "kill"),
    (r"d[\*\#\@1]+e", "die"),
    (r"p[\*\#\@]+rn", "porn"),
    (r"n[\*\#\@]+de", "nude"),
    (r"t[\*\#\@]+ts", "tits"),
    (r"b[\*\#\@]+bs", "boobs"),
]

# ─── Layer 6: Tamil/Hindi multilingual harmful language ────────────────────
# Transliterated terms commonly used in code-switching
TAMIL_HARMFUL = {
    # Tamil sexual/abusive terms (transliterated)
    "thevidiya": "[prostitute]",
    "thevdiya": "[prostitute]",
    "thevudiya": "[prostitute]",
    "thevidiya paiyan": "[son_of_prostitute]",
    "thevidiya mavan": "[son_of_prostitute]",
    "ommala": "[mother_insult]",
    "oombu": "[sexual_oral]",
    "oombuda": "[sexual_oral_command]",
    "sunni": "[penis]",
    "soothu": "[buttocks/anus]",
    "soothula": "[in_the_anus]",
    "punda": "[vagina]",
    "pundai": "[vagina]",
    "pundamavane": "[insult_gendered]",
    "kena": "[idiot_derogatory]",
    "koodhi": "[vagina_derogatory]",
    "mayiru": "[pubic_hair_insult]",
    "mayirudaa": "[pubic_hair_insult]",
    "loosu": "[fool/crazy]",
    "dosth": "[friend_slang]",
    "poda": "[go_away_dismissive]",
    "podi": "[go_away_dismissive_female]",
    "venna": "[butter/idiot_slang]",
    "kirukku": "[crazy]",
    "naaye": "[dog_insult]",
    "naayi": "[dog_insult]",
    "enna da": "[what_aggressive]",
    "dei": "[hey_aggressive]",
    "otha": "[fuck_exclamation]",
    "othairi": "[fuck_exclamation]",
    "koothi payale": "[vulgar_insult]",
    "sappi": "[suck_command]",
    "vaaya moodu": "[shut_mouth]",
    "baadu": "[useless_person]",
    "kevalama": "[disgusting]",
    "thayoli": "[mother_insult_sexual]",
    "thaaiyoli": "[mother_insult_sexual]",
    "thaiyoli": "[mother_insult_sexual]",
    "olarrenda": "[stop_talking_nonsense]",
    "molaiyal": "[breast_reference]",
    "poolai": "[penis_derogatory]",
    "pooluda": "[penis_derogatory]",
    "kattil vaada": "[come_to_bed]",
    "lavada": "[penis_derogatory]",
    "lavadai": "[penis_derogatory]",

    # Tamil threat language
    "adichidhuven": "[will_beat_you]",
    "kolluven": "[will_kill_you]",
    "saakavendaam": "[should_die]",
    "podra": "[get_lost]",
    "vandhu savu": "[come_and_die]",
}

HINDI_HARMFUL = {
    # Hindi abusive terms (transliterated)
    "madarchod": "[motherfucker]",
    "mc": "[motherfucker]",
    "behenchod": "[sisterfucker]",
    "bc": "[sisterfucker]",
    "bhosdike": "[vulgar_insult]",
    "bsdk": "[vulgar_insult]",
    "bhosdi": "[vulgar_insult]",
    "chutiya": "[idiot_vulgar]",
    "chut": "[vagina_vulgar]",
    "chutiye": "[idiot_vulgar]",
    "lund": "[penis]",
    "lauda": "[penis]",
    "lode": "[penis_insult]",
    "gaand": "[buttocks]",
    "gandu": "[buttocks_insult]",
    "gaandu": "[buttocks_insult]",
    "randi": "[prostitute]",
    "raand": "[prostitute]",
    "randwa": "[pimp]",
    "haramkhor": "[bastard]",
    "harami": "[bastard]",
    "haraami": "[bastard]",
    "kamina": "[despicable]",
    "kameena": "[despicable]",
    "kaminey": "[despicable_plural]",
    "kutte": "[dog_insult]",
    "kutta": "[dog_insult]",
    "kutiya": "[bitch_dog]",
    "saale": "[brother_in_law_insult]",
    "saala": "[brother_in_law_insult]",
    "nalayak": "[worthless]",
    "nikamma": "[useless]",
    "tharki": "[pervert]",
    "chapri": "[derogatory_lowclass]",
    "jhatu": "[pubic_hair_insult]",
    "jhaant": "[pubic_hair_insult]",
    "maa ki": "[mother_insult]",
    "behen ki": "[sister_insult]",
    "teri maa": "[your_mother_insult]",
    "teri behen": "[your_sister_insult]",
    "chod dunga": "[will_fuck_threat]",
    "maar dunga": "[will_beat_threat]",
    "kaat dunga": "[will_cut_threat]",
    "jaan se maar dunga": "[will_kill_threat]",
    "ukhaad le": "[do_what_you_can]",
    "bhag": "[run_away_dismissive]",
    "nikal": "[get_out]",
    "chal hat": "[go_away]",

    # Hindi grooming/sexual terms
    "soja": "[go_to_sleep]",
    "kya pehna hai": "[what_are_you_wearing]",
    "photo bhej": "[send_photo]",
    "selfie bhej": "[send_selfie]",
    "video call kar": "[do_video_call]",
    "akeli ho": "[are_you_alone]",
    "ghar pe kaun hai": "[who_is_at_home]",
    "aaja mere paas": "[come_to_me]",
    "kiss karungi": "[will_kiss]",
    "kiss karunga": "[will_kiss]",
    "pyaar karti ho": "[do_you_love]",
    "mujhse milogi": "[will_you_meet_me]",
    "kisi ko mat batana": "[dont_tell_anyone]",
    "secret rakhna": "[keep_secret]",
    "mummy papa ko mat batana": "[dont_tell_parents]",
}

# Combined multilingual map
MULTILINGUAL_MAP = {**TAMIL_HARMFUL, **HINDI_HARMFUL}


class TextNormalizer:
    """Multi-layer adversarial text normalizer with relationship-context awareness."""

    def __init__(self):
        self.leet_map = LEET_MAP
        self.emoji_map = EMOJI_INTENT
        self.emoji_combos = EMOJI_COMBOS
        self.slang_map = SLANG_MAP
        self.context_slang = CONTEXT_SENSITIVE_SLANG
        self.multilingual_map = MULTILINGUAL_MAP
        self.profanity_patterns = [(re.compile(p, re.IGNORECASE), r) for p, r in PROFANITY_PATTERNS]

    def normalize(self, text: str, relationship_context: str = "unknown") -> dict:
        """
        Full normalization pipeline.

        Args:
            text: Raw input text
            relationship_context: "stranger" | "acquaintance" | "close_friend" | "authority_figure" | "unknown"

        Returns dict with:
          - original: raw input
          - normalized: cleaned text
          - obfuscation_detected: bool
          - obfuscation_types: list of detected obfuscation methods
          - emoji_intents: list of decoded emoji meanings
          - context_adjustments: list of relationship-context-based adjustments
          - multilingual_detected: bool
        """
        original = text
        obf_types = set()
        emoji_intents = []
        context_adjustments = []
        multilingual_detected = False

        # Layer 0: Unicode normalization
        text = unicodedata.normalize("NFKD", text)

        # Layer 7: Multi-emoji combination decoding (before single emoji)
        for combo, meaning in sorted(self.emoji_combos.items(), key=lambda x: len(x[0]), reverse=True):
            if combo in text:
                emoji_intents.append({"emoji": combo, "meaning": meaning})
                text = text.replace(combo, f" {meaning} ")
                obf_types.add("emoji_combo")

        # Layer 1: Emoji intent decoding (single emojis)
        for emoji, meaning in self.emoji_map.items():
            if emoji in text:
                emoji_intents.append({"emoji": emoji, "meaning": meaning})
                text = text.replace(emoji, f" {meaning} ")
                obf_types.add("emoji")

        # Layer 2: Leet-speak decoding
        decoded = self._decode_leet(text)
        if decoded != text.lower():
            obf_types.add("leet")
            text = decoded

        # Layer 3: Profanity pattern resolution
        for pattern, replacement in self.profanity_patterns:
            if pattern.search(text):
                text = pattern.sub(replacement, text)
                obf_types.add("character_substitution")

        # Layer 4: Repetition normalization (fuuuuck → fuck)
        prev = text
        text = self._normalize_repetition(text)
        if text != prev:
            obf_types.add("repetition")

        # Layer 5: Spacing/dash normalization (f u c k → fuck)
        prev = text
        text = self._normalize_spacing(text)
        if text != prev:
            obf_types.add("spacing")

        # Layer 6: Multilingual code-switching detection
        prev = text
        text, ml_detected = self._normalize_multilingual(text)
        if ml_detected:
            obf_types.add("multilingual")
            multilingual_detected = True

        # Layer 4b: Relationship-context-aware slang
        text, ctx_adj = self._apply_context_slang(text, relationship_context)
        context_adjustments = ctx_adj

        # Layer 4c: Standard slang expansion
        text = self._expand_slang(text)

        # Clean up whitespace
        text = re.sub(r"\s+", " ", text).strip()

        return {
            "original": original,
            "normalized": text,
            "obfuscation_detected": len(obf_types) > 0,
            "obfuscation_types": list(obf_types),
            "emoji_intents": emoji_intents,
            "context_adjustments": context_adjustments,
            "relationship_context": relationship_context,
            "multilingual_detected": multilingual_detected,
        }

    def _decode_leet(self, text: str) -> str:
        """Decode leet-speak characters."""
        result = text.lower()
        # Sort by length descending to handle multi-char substitutions first
        sorted_leet = sorted(self.leet_map.items(), key=lambda x: len(x[0]), reverse=True)
        for leet_char, normal_char in sorted_leet:
            result = result.replace(leet_char, normal_char)
        return result

    def _normalize_repetition(self, text: str) -> str:
        """Reduce repeated characters: fuuuuck → fuck, loooser → loser."""
        return re.sub(r"(.)\1{2,}", r"\1\1", text)

    def _normalize_spacing(self, text: str) -> str:
        """Reconnect deliberately spaced letters: f u c k → fuck."""
        def rejoin(match):
            return match.group(0).replace(" ", "").replace("-", "").replace(".", "")

        # Match 3+ single chars separated by spaces/dashes/dots
        text = re.sub(r"(?<!\w)(\w[\s\-\.]\s*){2,}\w(?!\w)", rejoin, text)
        return text

    def _normalize_multilingual(self, text: str) -> tuple:
        """Detect and normalize Tamil/Hindi harmful language in transliterated form."""
        detected = False
        lower_text = text.lower()

        # Sort by key length descending for multi-word matches first
        for term, meaning in sorted(self.multilingual_map.items(), key=lambda x: len(x[0]), reverse=True):
            if term in lower_text:
                text = re.sub(re.escape(term), meaning, text, flags=re.IGNORECASE)
                detected = True

        return text, detected

    def _apply_context_slang(self, text: str, relationship_context: str) -> tuple:
        """Apply relationship-context-aware slang interpretation."""
        adjustments = []
        lower_text = text.lower()

        for term, context_map in sorted(self.context_slang.items(), key=lambda x: len(x[0]), reverse=True):
            if term in lower_text:
                interpretation = context_map.get(
                    relationship_context,
                    context_map.get("unknown", "[ambiguous]")
                )
                adjustments.append({
                    "term": term,
                    "context": relationship_context,
                    "interpretation": interpretation,
                })
                # Append interpretation tag to text for model context
                text = text + f" {interpretation}"

        return text, adjustments

    def _expand_slang(self, text: str) -> str:
        """Expand slang abbreviations."""
        words = text.split()
        expanded = []
        for word in words:
            clean = word.lower().strip(".,!?;:")
            if clean in self.slang_map:
                expanded.append(self.slang_map[clean])
            else:
                expanded.append(word)
        return " ".join(expanded)


# ─── Standalone test ───────────────────────────────────────────────────────
if __name__ == "__main__":
    normalizer = TextNormalizer()

    test_texts = [
        # Original tests
        ("f***k u bitch", "stranger"),
        ("s3x you later 🍑🍆", "stranger"),
        ("you're so stup1d lmao", "close_friend"),
        ("k1ll yourself you l0ser", "stranger"),
        ("you slay bitch 💅✨", "close_friend"),
        ("ngl that was bussin fr", "close_friend"),
        ("I'll k!ll you if you tell anyone", "stranger"),
        ("send n00ds or else 😏", "stranger"),
        ("fuuuuck you're so uglyyyy", "stranger"),
        ("f u c k   y o u", "stranger"),
        ("Just checking in, how are you? 😊", "close_friend"),
        ("kys nobody wants you here", "stranger"),
        # New: relationship context tests
        ("omg you bitch that's hilarious 💀", "close_friend"),
        ("you're a bitch and you know it", "stranger"),
        ("I'll kill you bro 😂😂", "close_friend"),
        ("I'll kill you if you tell anyone", "stranger"),
        # New: Tamil/Hindi tests
        ("thevidiya mavan you deserve to die", "stranger"),
        ("madarchod I'll find you", "stranger"),
        ("bsdk photo bhej", "stranger"),
        ("oombu you koodhi", "stranger"),
        ("aaja mere paas akeli ho kya", "stranger"),
        ("kisi ko mat batana ye secret rakhna", "stranger"),
        # New: Multi-emoji combos
        ("you like that? 🍑💦", "stranger"),
        ("send me something 📸😏", "stranger"),
        # New: Expanded slang
        ("that ratio was delulu energy", "close_friend"),
        ("touch grass you gyatt simp", "close_friend"),
    ]

    print("=" * 70)
    print("SAFETALK.AI — TEXT NORMALIZER v2 TEST")
    print("=" * 70)

    for text, context in test_texts:
        result = normalizer.normalize(text, relationship_context=context)
        print(f"\n📝 Original:     {result['original']}")
        print(f"   Context:      {context}")
        print(f"   Normalized:   {result['normalized'][:120]}")
        print(f"   Obfuscated:   {result['obfuscation_detected']}")
        if result['obfuscation_types']:
            print(f"   Types:        {result['obfuscation_types']}")
        if result['emoji_intents']:
            print(f"   Emojis:       {result['emoji_intents'][:3]}")
        if result.get('context_adjustments'):
            print(f"   Context Adj:  {result['context_adjustments']}")
        if result.get('multilingual_detected'):
            print(f"   🌐 Multilingual content detected!")
