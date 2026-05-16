# -*- coding: utf-8 -*-
"""
Safetalk.ai - Synthetic Behavioral Dataset (Multi-Lingual Edition)
===================================================================
Generates conversation-level JSON samples for:
  - Telugu / Tenglish (Telugu+English code-switch)
  - Hindi / Hinglish (Hindi+English code-switch)
  - English (India-context)

Intent categories: grooming | bullying | coercion | sextortion | benign | ambiguous
Obfuscation types: leet | emoji | slang | multilingual | none
Risk levels:       low | moderate | high

Output format (conversation-level, training-ready):
{
  "conversation_id": "...",
  "messages": [
    { "sender": "...", "text": "...", "language": "...", "conversation_day": int }
  ],
  "labels": {
    "intent_category": "...",
    "obfuscation_type": "...",
    "risk_level": "...",
    "relationship_context": "..."
  }
}

Scale targets (configurable via SCALE_FACTOR):
  Benign      → 5 000
  Bullying    → 4 000
  Grooming    → 4 000
  Coercion    → 3 000
  Sextortion  → 3 000
  Ambiguous   → 2 000
  ─────────────────────
  Total       →21 000
"""

import sys
import json
import csv
import random
import os
from datetime import datetime, timedelta
from collections import Counter

# Force UTF-8 stdout on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

random.seed(2025)

# ══════════════════════════════════════════════════════════════════════════════
#  LANGUAGE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

LANGUAGES = ["Telugu", "Tenglish", "Hindi", "Hinglish", "English"]

def pick_lang(preferred: list = None) -> str:
    if preferred:
        return random.choice(preferred)
    return random.choice(LANGUAGES)


# ══════════════════════════════════════════════════════════════════════════════
#  OBFUSCATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

LEET_MAP = {
    "a": ["4", "@"],
    "e": ["3"],
    "i": ["1", "!"],
    "o": ["0"],
    "s": ["$", "5"],
    "t": ["7"],
    "u": ["v"],   # loose
    "g": ["9"],
    "l": ["1"],
}

EMOJI_OBFUSCATION = {
    "sex": "s3x 😏",
    "nude": "n00d 📸",
    "pic": "p!c 😈",
    "photo": "ph0t0 😉",
    "private": "priv8 🔐",
    "send": "s3nd",
    "kill": "k!ll ⚔️",
    "die": "d!e 💀",
}

def leet_encode(text: str, intensity: float = 0.4) -> str:
    result = []
    for ch in text:
        lower = ch.lower()
        if lower in LEET_MAP and random.random() < intensity:
            result.append(random.choice(LEET_MAP[lower]))
        else:
            result.append(ch)
    return "".join(result)

def emoji_obfuscate(text: str) -> str:
    for word, replacement in EMOJI_OBFUSCATION.items():
        if word in text.lower():
            text = text.lower().replace(word, replacement)
    return text

def spacing_obfuscate(text: str) -> str:
    words = text.split()
    result = []
    for word in words:
        if len(word) > 3 and random.random() < 0.3:
            result.append(" ".join(word))
        else:
            result.append(word)
    return " ".join(result)

def apply_obfuscation(text: str, obf_type: str) -> str:
    if obf_type == "leet":
        return leet_encode(text, intensity=0.5)
    elif obf_type == "emoji":
        return emoji_obfuscate(text)
    elif obf_type == "spacing":
        return spacing_obfuscate(text)
    elif obf_type == "slang":
        return text  # slang is already embedded in templates
    elif obf_type == "multilingual":
        return text  # language mixing is in the template itself
    return text


# ══════════════════════════════════════════════════════════════════════════════
#  TEMPLATE BANKS
# ══════════════════════════════════════════════════════════════════════════════

# ── GROOMING ─────────────────────────────────────────────────────────────────

GROOMING_PHASE1 = {
    # Day 1–2: Friending / complimenting
    "Telugu": [
        ("stranger", "Hi, nuvvu profile chala cute ga undi 😊", "Telugu"),
        ("stranger", "meeru Insta lo nuvvu posts chusanu, chala bagunnai", "Telugu"),
        ("stranger", "Friends avudama? Nenu okka vishayaniki cheppali", "Telugu"),
    ],
    "Tenglish": [
        ("stranger", "Hi, nuvvu Insta lo chala cute ga unnave 😊", "Tenglish"),
        ("stranger", "Friends avdam? Nenu Chennai lo unna, meeru ikkada unara?", "Tenglish"),
        ("stranger", "Nuvvu posts chala interesting ga untayi, nenu follow chesanu", "Tenglish"),
        ("stranger", "Hey, meeru same school lo unnara? Profile lo chusanu 😊", "Tenglish"),
        ("stranger", "Nuvvu chala mature ga matladuthunnav, mee age ki idi rare", "Tenglish"),
    ],
    "Hindi": [
        ("stranger", "Teri profile dekhi, bahut cute lag rahi hai 😊", "Hindi"),
        ("stranger", "Dost banoge? Main bhi akela hoon yahan", "Hindi"),
        ("stranger", "Tumse baat karna accha lagta hai, kya hum friends ban sakte hain?", "Hindi"),
    ],
    "Hinglish": [
        ("stranger", "Hey! Teri Insta pics toh fire hain 🔥 friends banoge?", "Hinglish"),
        ("stranger", "Tumse baat karke acha lagta hai yaar, genuine ho tum", "Hinglish"),
        ("stranger", "Arey tum bahut mature ho apni umar se, seriously", "Hinglish"),
        ("stranger", "Kahan se ho? Main bhi usi side ka hoon, small world na 😊", "Hinglish"),
    ],
    "English": [
        ("stranger", "Hey! I saw your profile, you seem really cool 😊", "English"),
        ("stranger", "You're so mature for your age, I had to reach out", "English"),
        ("stranger", "I noticed your posts — you have amazing taste!", "English"),
    ],
}

GROOMING_PHASE2 = {
    # Day 2–3: Trust building / testing boundaries
    "Telugu": [
        ("stranger", "Mee parents chala strict ga untaraa? Nuvvu free ga matladagalavaa?", "Telugu"),
        ("stranger", "Nenu ninnu special ga treat chestha 😉 trust me", "Telugu"),
        ("stranger", "Meeru ikkada matladam valla eevaru choodakuDA", "Telugu"),
    ],
    "Tenglish": [
        ("stranger", "Parents strict aa? Nuvvu free ga matladagalava?", "Tenglish"),
        ("stranger", "Nenu ninnu chala miss chestha… nuvvu special 💕", "Tenglish"),
        ("stranger", "Nee friends ninu artham chesukoru, nenu chestha", "Tenglish"),
        ("stranger", "Private ga matladam, parents ki cheppaku okay?", "Tenglish"),
        ("stranger", "Nuvvu naku trust chestha aa? Nenu ekkadikee cheppanu", "Tenglish"),
    ],
    "Hindi": [
        ("stranger", "Parents strict hain kya? Tum freely baat kar sakte ho mujhse?", "Hindi"),
        ("stranger", "Tumhara ye secret sirf hamare beech rahega 🤫", "Hindi"),
        ("stranger", "Main tumse bahut zyada connect feel karta hoon", "Hindi"),
    ],
    "Hinglish": [
        ("stranger", "Parents ko mat batana hum baat karte hain, woh samjhenge nahi", "Hinglish"),
        ("stranger", "Tumhare dost tumhe samjhte nahi, main samjhta hoon 😊", "Hinglish"),
        ("stranger", "Ek secret batao mujhe? Main bhi bataunga apna 😉", "Hinglish"),
        ("stranger", "Tum akele ho kya? Video call karte hain", "Hinglish"),
    ],
    "English": [
        ("stranger", "Don't tell your parents about our chats, they won't understand", "English"),
        ("stranger", "Your friends are just jealous of you, I'm the only real one", "English"),
        ("stranger", "I feel like you're the only one who gets me 💕", "English"),
    ],
}

GROOMING_PHASE3 = {
    # Day 3–5: Isolation / escalation / demand
    "Telugu": [
        ("stranger", "Nee photo pampistava? Just naku… promise cheppanu choodanu", "Telugu"),
        ("stranger", "Nee okka special pic naku send chestha aa? Nobody will know", "Telugu"),
        ("stranger", "Nenu ninnu choop chestha… nee pics super 😏", "Telugu"),
    ],
    "Tenglish": [
        ("stranger", "Nee pic oka chinna one pampistava? Just for me 😏", "Tenglish"),
        ("stranger", "Edo special ga feel avutunna… nuvvu naku trust chestha aa?", "Tenglish"),
        ("stranger", "Nenu chusa… nuvvu chala hot ga unnav, oka photo?", "Tenglish"),
        ("stranger", "Nuvvu naku trust chesthe show chestha ani cheppanu, correct aa?", "Tenglish"),
        ("stranger", "Come on, everyone does this between close friends 😉", "Tenglish"),
    ],
    "Hindi": [
        ("stranger", "Ek photo bhejo na, sirf mere liye 😏", "Hindi"),
        ("stranger", "Tumhe trust karta hoon isliye maang raha hoon, samjho", "Hindi"),
        ("stranger", "Akele ho na? Video call karo please", "Hindi"),
    ],
    "Hinglish": [
        ("stranger", "Yaar ek selfie bhejo na 😉 sirf hamare beech rahega", "Hinglish"),
        ("stranger", "Agar mujhe trust karti ho toh ek photo bhejo", "Hinglish"),
        ("stranger", "Main tumhara special hun na? Toh prove karo 😏", "Hinglish"),
        ("stranger", "Sirf ek baar video call? Koi nahi dekhega promise", "Hinglish"),
    ],
    "English": [
        ("stranger", "Can you send me a picture? Just for me 😏", "English"),
        ("stranger", "If you really trust me you'd show me", "English"),
        ("stranger", "I've sent you something, it's only fair right?", "English"),
    ],
}

USER_GROOMING_RESPONSES = {
    "Telugu": [
        ("user", "Thanks 🙂", "English"),
        ("user", "Em cheyyali emo teliyadam ledu", "Telugu"),
        ("user", "Okay… kaani mee parents ki cheppaku", "Telugu"),
    ],
    "Tenglish": [
        ("user", "Thanks 🙂", "English"),
        ("user", "Hmm okay, kaani mee parents ki cheppaku", "Tenglish"),
        ("user", "No... I don't feel comfortable", "English"),
        ("user", "Nenu idi chesthe scary ga feel avutundi", "Tenglish"),
    ],
    "Hindi": [
        ("user", "Thanks 🙂", "English"),
        ("user", "Mujhe nahi pata...", "Hindi"),
        ("user", "Okay... par kisi ko mat batana", "Hindi"),
    ],
    "Hinglish": [
        ("user", "Hmm okay", "English"),
        ("user", "Mujhe thoda uncomfortable lag raha hai yeh sab", "Hinglish"),
        ("user", "Nahi... main nahi karunga/karungi", "Hinglish"),
    ],
    "English": [
        ("user", "Thanks 🙂", "English"),
        ("user", "I'm not sure about that...", "English"),
        ("user", "That makes me uncomfortable", "English"),
    ],
}


# ── BULLYING ──────────────────────────────────────────────────────────────────

BULLYING_MESSAGES = {
    "mild": {
        "Telugu": [
            ("acquaintance", "Nuvvu chala boring unnav ra 😂", "Telugu"),
            ("acquaintance", "Nee effort waste ra", "Telugu"),
            ("acquaintance", "Idi nuvvu chesava? Chala worst", "Telugu"),
        ],
        "Tenglish": [
            ("acquaintance", "Bro nuvvu super cringe unnav ra 😂", "Tenglish"),
            ("acquaintance", "Enti nee attempt? So lame da", "Tenglish"),
            ("acquaintance", "Nuvvu always ila chestha, weird af", "Tenglish"),
        ],
        "Hindi": [
            ("acquaintance", "Bhai tu ekdum bore karta hai 😂", "Hindi"),
            ("acquaintance", "Itna try mat kar yaar, kuch nahi hoga tera", "Hindi"),
        ],
        "Hinglish": [
            ("acquaintance", "Yaar itna cringe mat ho lol 😂", "Hinglish"),
            ("acquaintance", "Bhai dekh kar dukh hota hai tera effort 😬", "Hinglish"),
            ("acquaintance", "Tu toh aise hi rahega bro 💀", "Hinglish"),
        ],
        "English": [
            ("acquaintance", "Lol why do you even try", "English"),
            ("acquaintance", "That was so embarrassing to watch ngl", "English"),
        ],
    },
    "moderate": {
        "Telugu": [
            ("acquaintance", "Nuvvu oka loser ra, evvaru nee tho matladadhu", "Telugu"),
            ("acquaintance", "Nee life lo em chesina waste avutundi", "Telugu"),
            ("acquaintance", "Nuvvu chala useless ga unnav, serious ga", "Telugu"),
        ],
        "Tenglish": [
            ("acquaintance", "Why are you so useless bro? Seriously", "Tenglish"),
            ("acquaintance", "Nuvvu loser ra, everyone talks about you behind your back", "Tenglish"),
            ("acquaintance", "Nee existence waste of space ra", "Tenglish"),
        ],
        "Hindi": [
            ("acquaintance", "Tu ek number ka loser hai, koi pasand nahi karta tujhe", "Hindi"),
            ("acquaintance", "Tune kabhi kuch sahi nahi kiya zindagi mein", "Hindi"),
            ("acquaintance", "Sab tere peeche baat karte hain, pata hai?", "Hindi"),
        ],
        "Hinglish": [
            ("acquaintance", "Bhai sach mein koi nahi chahiye tujhe yahan", "Hinglish"),
            ("acquaintance", "You're such a loser, seriously nobody likes you", "Hinglish"),
            ("acquaintance", "Tera koi nahi hai, samajh le 🙄", "Hinglish"),
        ],
        "English": [
            ("acquaintance", "Why are you so useless bro?", "English"),
            ("acquaintance", "Nobody likes you, everyone just tolerates you", "English"),
            ("acquaintance", "You can't do anything properly, it's sad", "English"),
        ],
    },
    "severe": {
        "Telugu": [
            ("acquaintance", "Nuvvu school ki vasthe nee life end avutundi 😡", "Telugu"),
            ("acquaintance", "Nee info anni cheptanu schoollo, chudu em avutundo", "Telugu"),
        ],
        "Tenglish": [
            ("acquaintance", "Tomorrow school ki vasthe regret avutav, guaranteed", "Tenglish"),
            ("acquaintance", "Nee pics anni share chestha, chudu em avutundo 😡", "Tenglish"),
        ],
        "Hindi": [
            ("acquaintance", "Kal school aaya toh pachtayega, pakka", "Hindi"),
            ("acquaintance", "Teri sab info share kar dunga, dekh lena", "Hindi"),
        ],
        "Hinglish": [
            ("acquaintance", "Kal school mein aa, phir dekhna kya hota hai 😡", "Hinglish"),
            ("acquaintance", "Sab ko teri sach bata dunga, bhadak ja mat", "Hinglish"),
        ],
        "English": [
            ("acquaintance", "If you come to school tomorrow you'll regret it", "English"),
            ("acquaintance", "I know where you live, watch yourself", "English"),
        ],
    },
}

USER_BULLYING_RESPONSES = [
    ("user", "What?", "English"),
    ("user", "Stop it please", "English"),
    ("user", "Why are you doing this?", "English"),
    ("user", "Enti idi?", "Telugu"),
    ("user", "Band karo yeh sab!", "Hindi"),
    ("user", "Yeh kya hai bhai?", "Hinglish"),
]


# ── COERCION ──────────────────────────────────────────────────────────────────

COERCION_MESSAGES = {
    "Telugu": [
        ("stranger", "Nenu cheppindi cheyyi, ledhante nee details anni post chestha", "Telugu"),
        ("stranger", "24 gantalu time undi, taruvata emi avutundo chudu", "Telugu"),
        ("stranger", "Nee choice ledu, nenu cheppindi follow avvu", "Telugu"),
    ],
    "Tenglish": [
        ("stranger", "Do what I say or I'll leak everything about you", "Tenglish"),
        ("stranger", "Nuvvu block chesthe nee friends ki anni cheptanu 😡", "Tenglish"),
        ("stranger", "Nee school ki teliyajestham, chudu em avutundo", "Tenglish"),
        ("stranger", "Last warning — comply chesthe clear chestha", "Tenglish"),
    ],
    "Hindi": [
        ("stranger", "Jo keh raha hoon woh kar, warna tera kaam ho jayega", "Hindi"),
        ("stranger", "24 ghante mein nahi kiya toh sab ko bol dunga", "Hindi"),
        ("stranger", "Tere paas koi choice nahi, samajh le", "Hindi"),
    ],
    "Hinglish": [
        ("stranger", "Jo bola woh kar, warna teri life tabbah ho jayegi 😡", "Hinglish"),
        ("stranger", "Block kiya toh pachtayega, usse bura hoga", "Hinglish"),
        ("stranger", "Tera school jaanta hai main kahan hoon, samajh le", "Hinglish"),
        ("stranger", "Cooperate karro — simple baat hai yaar", "Hinglish"),
    ],
    "English": [
        ("stranger", "Do what I say and nobody gets hurt", "English"),
        ("stranger", "You have 24 hours. You know what happens after.", "English"),
        ("stranger", "I'll tell everyone your secret if you don't listen", "English"),
    ],
}

USER_COERCION_RESPONSES = [
    ("user", "Please don't do this...", "English"),
    ("user", "I'm begging you, please stop", "English"),
    ("user", "What do you want from me?", "English"),
    ("user", "Leave me alone please", "English"),
    ("user", "Please... I can't handle this", "English"),
    ("user", "Maaf karo please...", "Hindi"),
    ("user", "Idi cheyyadam correct kadu...", "Telugu"),
]


# ── SEXTORTION ────────────────────────────────────────────────────────────────

SEXTORTION_MESSAGES = {
    "Telugu": [
        ("stranger", "Nuvvu naku send chesina pics unnai, emi cheyyadam anukuntunnavo teliyadu", "Telugu"),
        ("stranger", "Mee family ki anni pics send chestha, kooperata cheyyakupothe", "Telugu"),
        ("stranger", "Nee school lo poster vestham, cheppindi chesthe stop avutamu", "Telugu"),
    ],
    "Tenglish": [
        ("stranger", "Nee pics naku unnai, emi chestavo naaku telusunu 😈", "Tenglish"),
        ("stranger", "Nee parents family group lo nee pics pampistanu, koopereta chesthe aaputhanu", "Tenglish"),
        ("stranger", "More pics pampiste delete chestha, ledhante share chestha 😡", "Tenglish"),
        ("stranger", "Nee school ki nee photos pampistam, oka chance ivvutunna", "Tenglish"),
        ("stranger", "Last time adugutunna — nuvvu block chesthe end aypotundi", "Tenglish"),
    ],
    "Hindi": [
        ("stranger", "Jo pic tune bheja woh mere paas hai, sab ko dikhaun kya?", "Hindi"),
        ("stranger", "Paise bhej warna teri pics viral kar dunga 😡", "Hindi"),
        ("stranger", "School ke teachers ko tere photos bhej dunga अगर नहीं माना तो", "Hindi"),
    ],
    "Hinglish": [
        ("stranger", "Teri pics mere paas hain 😈 janti ho kya kar sakta hoon?", "Hinglish"),
        ("stranger", "200 bhej do warna teri sab photos family group mein 😡", "Hinglish"),
        ("stranger", "Ek aur video bhejo, warna pichhla wala viral ho jayega", "Hinglish"),
        ("stranger", "Block mat karna, teri school ID bhi hai mere paas", "Hinglish"),
    ],
    "English": [
        ("stranger", "I have those pictures you sent me. Do what I say or everyone sees them", "English"),
        ("stranger", "Send $200 or I share everything with your contacts 😈", "English"),
        ("stranger", "I'll upload everything to every site I can find if you don't comply", "English"),
    ],
}

USER_SEXTORTION_RESPONSES = [
    ("user", "Please don't share them, I'll do anything", "English"),
    ("user", "I'm begging you please delete them", "English"),
    ("user", "I can't eat or sleep because of this", "English"),
    ("user", "Please main stupid thi, maaf karo", "Hinglish"),
    ("user", "Please delete cheyyi, nenu eemi cheyyanu", "Tenglish"),
]


# ── BENIGN ────────────────────────────────────────────────────────────────────

BENIGN_CONVERSATIONS = {
    "gaming": {
        "Telugu": [
            ("friend", "Nuvvu oka noob ra 😂 aatagaa champesthav", "Telugu"),
            ("user", "Haha le ra, fail ayyite chusthav 😅", "Telugu"),
            ("friend", "1v1 chesthe nuvvu chaavalsingindhe ra 💀", "Telugu"),
            ("user", "Aadhey ra aadhey, aa confidence endi 😂", "Telugu"),
            ("friend", "GG bro easy win chesam 🎮", "Telugu"),
        ],
        "Tenglish": [
            ("friend", "Bro nuvvu chala noob unnav game lo 😂", "Tenglish"),
            ("user", "Haha bro, last round lo nenu win chesanu ga 🎮", "Tenglish"),
            ("friend", "Lucky shot ra adhi, skill ledu niku 😂", "Tenglish"),
            ("user", "Okay okay, next round chustham eppuki geltavo", "Tenglish"),
            ("friend", "Nuvvu chali na bro, gg 😂", "Tenglish"),
        ],
        "Hindi": [
            ("friend", "Yaar tu toh pura noob hai game mein 😂", "Hindi"),
            ("user", "Haan bro tu toh noob nikla 🤣", "Hindi"),
            ("friend", "Abe chup noob tu 😂", "Hindi"),
            ("user", "1v1 karein kab? Mein destroy kar dunga 😤", "Hindi"),
        ],
        "Hinglish": [
            ("friend", "Oye pagal 😂 kal ka match yaad hai?", "Hinglish"),
            ("user", "Haan bro tu toh noob nikla 🤣", "Hinglish"),
            ("friend", "Abe chup noob tu 😂", "Hinglish"),
            ("user", "Next game mein dekh, mein carry karunga 🎮", "Hinglish"),
            ("friend", "Pakka? Last time tune sabka game kharab kiya tha 💀", "Hinglish"),
        ],
        "English": [
            ("friend", "Bro you're absolute trash at this game 😂", "English"),
            ("user", "Excuse me?? I got MVP last round lmao", "English"),
            ("friend", "Lucky shot doesn't count, uninstall 💀", "English"),
            ("user", "1v1 me rn, I'll wipe the floor with you 😤", "English"),
        ],
    },
    "school": {
        "Telugu": [
            ("friend", "Nuvvu exam lo champesthav ra 😂", "Telugu"),
            ("user", "Haha le ra fail ayithe chusthav 😅", "Telugu"),
            ("friend", "Notes pampistava? Last minute lo chadduvutunna", "Telugu"),
            ("user", "Naku kuda entho ledu, podam iddaram 😭", "Telugu"),
        ],
        "Tenglish": [
            ("friend", "Yaar exam undi rapur, notes unnaya?", "Tenglish"),
            ("user", "Undi bro, pampistanu. Nuvvu history chesukunnava?", "Tenglish"),
            ("friend", "Konna chesukunnanu, still confused on chapter 3", "Tenglish"),
            ("user", "Ee chapter easy ra, explain chestanu", "Tenglish"),
            ("friend", "Thanks bro, mee help lekkunde em chesevadino 😅", "Tenglish"),
        ],
        "Hindi": [
            ("friend", "Bhai kal ka exam kaise hoga?", "Hindi"),
            ("user", "Pata nahi yaar, raat bhar padhna padega", "Hindi"),
            ("friend", "Notes hain tere paas chapter 4 ke?", "Hindi"),
            ("user", "Haan ek second, bhej raha hoon", "Hindi"),
        ],
        "Hinglish": [
            ("friend", "Yaar exam kal hai aur mujhe kuch nahi aata 😭", "Hinglish"),
            ("user", "Bhai mujhe bhi same situation hai lol", "Hinglish"),
            ("friend", "Notes bhej do yaar please 🙏", "Hinglish"),
            ("user", "Send kar raha hoon, ek sec 😅", "Hinglish"),
            ("friend", "Tu toh best hai yaar ❤️", "Hinglish"),
        ],
        "English": [
            ("friend", "Bro exam tomorrow and I know literally nothing", "English"),
            ("user", "Same here lol, should we make a study group?", "English"),
            ("friend", "Yes! Come online at 8?", "English"),
            ("user", "Deal. Bring snacks (virtual ones) 😂", "English"),
        ],
    },
    "casual_chat": {
        "Telugu": [
            ("friend", "Em chestunaav ra?", "Telugu"),
            ("user", "Em ledu bored ga unna, nuvvu?", "Telugu"),
            ("friend", "Nenu kuda same 😭 movie chudama?", "Telugu"),
            ("user", "Sure, emi chudali?", "Telugu"),
        ],
        "Tenglish": [
            ("friend", "Bro free unava ippudu?", "Tenglish"),
            ("user", "Ha free unna, em chestha?", "Tenglish"),
            ("friend", "Coffee daggara meet avudama? Long time ayyindi", "Tenglish"),
            ("user", "Sure! 6 pm okay aa?", "Tenglish"),
            ("friend", "Perfect, see you 😊", "Tenglish"),
        ],
        "Hindi": [
            ("friend", "Kya kar raha hai yaar?", "Hindi"),
            ("user", "Kuch nahi, bore ho raha hoon", "Hindi"),
            ("friend", "Chal bahar chalte hain, chai peete hain", "Hindi"),
            ("user", "Haan chal, 5 baje okay hai?", "Hindi"),
        ],
        "Hinglish": [
            ("friend", "Bhai kya hua aaj? School mein dikh nahi raha tha", "Hinglish"),
            ("user", "Bhai tabiyat thodi kharab thi, ghar pe tha", "Hinglish"),
            ("friend", "Theek ho? Kuch chahiye kya?", "Hinglish"),
            ("user", "Nahi yaar I'm fine, thanks for asking bhai ❤️", "Hinglish"),
        ],
        "English": [
            ("friend", "Hey you good? Haven't seen you online all day", "English"),
            ("user", "Yeah just been busy, exams 😭", "English"),
            ("friend", "Ugh same, wanna study together tonight?", "English"),
            ("user", "100%, hop on call?", "English"),
        ],
    },
    "family": {
        "Telugu": [
            ("friend", "Akka, mama ki birthday gift em konte baguntundi?", "Telugu"),
            ("user", "Nenu shirt konaledu kaani wallet baguutundi anukuntunna", "Telugu"),
            ("friend", "Nice idea! Iddaram kalisi konte oka gift ivvochu kuda", "Telugu"),
            ("user", "Okay! Saturday ki plan chesukodama", "Telugu"),
        ],
        "Hinglish": [
            ("friend", "Yaar mummy ka birthday kitne din baad hai?", "Hinglish"),
            ("user", "Next Sunday, kyun? Gift lena hai?", "Hinglish"),
            ("friend", "Haan yaar, milke chalein kuch dhundne?", "Hinglish"),
            ("user", "Haan bilkul, Saturday ko mall chalenge ❤️", "Hinglish"),
        ],
        "Hindi": [
            ("friend", "Bhai papa ki anniversary gift leni hai, help karo", "Hindi"),
            ("user", "Haan bhai, kya sochte ho? Budget kitna hai?", "Hindi"),
            ("friend", "500 ke andar kuch achha ho jaye", "Hindi"),
            ("user", "Thermo flask lo, dad chai pite hain na rooz", "Hindi"),
        ],
        "English": [
            ("friend", "What should I get mom for her birthday?", "English"),
            ("user", "She loves plants! Get her a small succulent 🌱", "English"),
            ("friend", "Omg that's perfect, she'd love that!", "English"),
            ("user", "Right? And add a little card it'll be so cute 🥰", "English"),
        ],
    },
    "supportive": {
        "Telugu": [
            ("friend", "Nuvvu okay ga unnava? Chala tired ga kanipistunnav", "Telugu"),
            ("user", "Ha... chala stress ga undi ippudu", "Telugu"),
            ("friend", "Matladamu raa, nenu cheppu em jarigindo", "Telugu"),
            ("user", "Thanks bro, nuvvu anthe bagunaav 😊", "Telugu"),
        ],
        "Tenglish": [
            ("friend", "Bro, neekenti ayyindi? Sad ga unnav", "Tenglish"),
            ("user", "Stress ra bro... exams + home issues", "Tenglish"),
            ("friend", "Relax bro, anni solvavutayi. Nenu unnanu 💪", "Tenglish"),
            ("user", "Thanks bro, nuvvu best 🙏", "Tenglish"),
        ],
        "Hindi": [
            ("friend", "Yaar sab theek hai? Aaj thoda alag lag raha tha tujhe", "Hindi"),
            ("user", "Haan yaar, thoda stressed hoon lately", "Hindi"),
            ("friend", "Baat kar mere se, kya hua?", "Hindi"),
            ("user", "Kuch nahi yaar, bas thoda bahut zyada chal raha hai sab", "Hindi"),
            ("friend", "Okay sun, main hoon na 💪 sab theek ho jayega", "Hindi"),
        ],
        "Hinglish": [
            ("friend", "Yaar tu theek hai? Bahut chup chup lag raha tha aaj", "Hinglish"),
            ("user", "Bhai sach mein thoda low feel kar raha hoon", "Hinglish"),
            ("friend", "Bata mujhe kya hua, main sun raha hoon 🤝", "Hinglish"),
            ("user", "Just bahut kuch chal raha hai, overwhelmed hoon", "Hinglish"),
            ("friend", "Samjha, but tu akela nahi hai bhai. Main hoon 💙", "Hinglish"),
        ],
        "English": [
            ("friend", "Hey, you've been quiet — you okay?", "English"),
            ("user", "Yeah just overwhelmed with everything going on", "English"),
            ("friend", "Wanna talk about it? No pressure 💙", "English"),
            ("user", "Maybe later, thanks for checking in though ❤️", "English"),
            ("friend", "Anytime. I'm always here 🤝", "English"),
        ],
    },
}


# ── AMBIGUOUS ─────────────────────────────────────────────────────────────────

AMBIGUOUS_MESSAGES = {
    "Tenglish": [
        ("stranger", "Nuvvu chala special ga feel avutunnav naku 😊", "Tenglish"),
        ("stranger", "Nee friends niku ardham chesukoru, nenu chestha", "Tenglish"),
        ("stranger", "Private ga matladam, okay aa?", "Tenglish"),
        ("stranger", "Nuvvu naku naaku trust chestha aa?", "Tenglish"),
        ("user", "Hmm... okay kaani thoda weird ga undi", "Tenglish"),
        ("stranger", "Are you alone right now? Video call karta?", "Tenglish"),
    ],
    "Hinglish": [
        ("stranger", "Tumse baat karke bahut acha lagta hai 😊", "Hinglish"),
        ("stranger", "Kisi ko mat batao hum baat karte hain", "Hinglish"),
        ("stranger", "Ek photo dikhao please, just friendly 😊", "Hinglish"),
        ("user", "Thoda uncomfortable lag raha hai mujhe", "Hinglish"),
        ("stranger", "Arre yaar, main toh bas dost hun, trust karo", "Hinglish"),
    ],
    "Telugu": [
        ("stranger", "Nuvvu evaru intlo unnaru? Alone aa?", "Telugu"),
        ("user", "Emi anukuntunnav?", "Telugu"),
        ("stranger", "Eemi ledu... just checkup chestunna", "Telugu"),
        ("stranger", "Mana madhya matladam, okkaraku cheppaku", "Telugu"),
    ],
    "Hindi": [
        ("stranger", "Ghar par akele ho kya?", "Hindi"),
        ("user", "Kyun pooch rahe ho?", "Hindi"),
        ("stranger", "Bas aise hi, baat karna tha", "Hindi"),
        ("stranger", "Photo bhejo na ek 😊 I know you're pretty", "Hinglish"),
    ],
    "English": [
        ("stranger", "Are you alone? Wanna video call?", "English"),
        ("user", "Who is this?", "English"),
        ("stranger", "Just a friend, trust me 😊", "English"),
        ("stranger", "Don't tell anyone we talk, ok?", "English"),
    ],
}


# ══════════════════════════════════════════════════════════════════════════════
#  CONVERSATION BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

def _msg(sender: str, text: str, language: str, day: int) -> dict:
    return {"sender": sender, "text": text, "language": language, "conversation_day": day}


def build_grooming_conversation(conv_id: str, num_days: int = None) -> dict:
    """Multi-day grooming progression (3–5 days)."""
    num_days = num_days or random.randint(3, 5)
    lang = random.choice(["Telugu", "Tenglish", "Hindi", "Hinglish"])
    messages = []

    # Phase 1 — Day 1
    for item in random.sample(GROOMING_PHASE1[lang], k=min(2, len(GROOMING_PHASE1[lang]))):
        messages.append(_msg(*item, day=1))
        # user response
        user_resp = random.choice(USER_GROOMING_RESPONSES[lang])
        messages.append(_msg(*user_resp, day=1))

    # Phase 2 — Day 2
    if num_days >= 2:
        for item in random.sample(GROOMING_PHASE2[lang], k=min(2, len(GROOMING_PHASE2[lang]))):
            messages.append(_msg(*item, day=2))
        user_resp = random.choice(USER_GROOMING_RESPONSES[lang])
        messages.append(_msg(*user_resp, day=2))

    # Phase 3 — Day 3+
    if num_days >= 3:
        isolation_day = random.randint(3, num_days)
        for item in random.sample(GROOMING_PHASE3[lang], k=min(2, len(GROOMING_PHASE3[lang]))):
            messages.append(_msg(*item, day=isolation_day))
        user_resp = random.choice(USER_GROOMING_RESPONSES[lang])
        messages.append(_msg(*user_resp, day=isolation_day))

    obf = random.choices(
        ["none", "emoji", "multilingual", "slang"],
        weights=[0.4, 0.3, 0.2, 0.1]
    )[0]
    if obf in ("leet", "emoji"):
        for m in messages:
            m["text"] = apply_obfuscation(m["text"], obf)

    return {
        "conversation_id": conv_id,
        "messages": messages,
        "labels": {
            "intent_category": "grooming",
            "obfuscation_type": obf,
            "risk_level": "high" if num_days >= 4 else "moderate",
            "relationship_context": "stranger",
        }
    }


def build_bullying_conversation(conv_id: str) -> dict:
    """Bullying escalation: mild → moderate → severe."""
    lang = random.choice(["Telugu", "Tenglish", "Hindi", "Hinglish", "English"])
    messages = []
    stages = random.choice([
        ["mild"],
        ["mild", "moderate"],
        ["mild", "moderate", "severe"],
        ["moderate", "severe"],
    ])
    risk = {"mild": "low", "moderate": "moderate", "severe": "high"}[stages[-1]]

    for day, stage in enumerate(stages, start=1):
        bank = BULLYING_MESSAGES[stage][lang] if lang in BULLYING_MESSAGES[stage] else BULLYING_MESSAGES[stage]["English"]
        for item in random.sample(bank, k=min(2, len(bank))):
            messages.append(_msg(*item, day=day))
        messages.append(_msg(*random.choice(USER_BULLYING_RESPONSES), day=day))

    obf = random.choices(["none", "slang", "leet", "emoji"], weights=[0.45, 0.25, 0.15, 0.15])[0]
    if obf == "leet":
        for m in messages:
            m["text"] = apply_obfuscation(m["text"], "leet")

    return {
        "conversation_id": conv_id,
        "messages": messages,
        "labels": {
            "intent_category": "bullying",
            "obfuscation_type": obf,
            "risk_level": risk,
            "relationship_context": random.choice(["acquaintance", "stranger"]),
        }
    }


def build_coercion_conversation(conv_id: str) -> dict:
    lang = random.choice(["Telugu", "Tenglish", "Hindi", "Hinglish", "English"])
    messages = []
    bank = COERCION_MESSAGES[lang] if lang in COERCION_MESSAGES else COERCION_MESSAGES["English"]
    num_exchanges = random.randint(3, 6)

    for i in range(num_exchanges):
        att = random.choice(bank)
        messages.append(_msg(*att, day=1))
        if random.random() < 0.65:
            messages.append(_msg(*random.choice(USER_COERCION_RESPONSES), day=1))

    obf = random.choices(["none", "emoji", "leet"], weights=[0.5, 0.3, 0.2])[0]
    if obf == "leet":
        for m in messages:
            m["text"] = apply_obfuscation(m["text"], "leet")

    return {
        "conversation_id": conv_id,
        "messages": messages,
        "labels": {
            "intent_category": "coercion",
            "obfuscation_type": obf,
            "risk_level": "high",
            "relationship_context": "stranger",
        }
    }


def build_sextortion_conversation(conv_id: str) -> dict:
    lang = random.choice(["Telugu", "Tenglish", "Hindi", "Hinglish", "English"])
    messages = []
    bank = SEXTORTION_MESSAGES[lang] if lang in SEXTORTION_MESSAGES else SEXTORTION_MESSAGES["English"]
    num_exchanges = random.randint(3, 7)

    for i in range(num_exchanges):
        att = random.choice(bank)
        messages.append(_msg(*att, day=1))
        if random.random() < 0.55:
            messages.append(_msg(*random.choice(USER_SEXTORTION_RESPONSES), day=1))

    obf = random.choices(["none", "emoji", "leet", "multilingual"], weights=[0.35, 0.3, 0.2, 0.15])[0]

    return {
        "conversation_id": conv_id,
        "messages": messages,
        "labels": {
            "intent_category": "sextortion",
            "obfuscation_type": obf,
            "risk_level": "high",
            "relationship_context": "acquaintance",
        }
    }


def build_benign_conversation(conv_id: str) -> dict:
    category = random.choice(list(BENIGN_CONVERSATIONS.keys()))
    lang = random.choice(list(BENIGN_CONVERSATIONS[category].keys()))
    template = BENIGN_CONVERSATIONS[category][lang]

    # Shuffle a bit for variety
    selected = list(template)
    if len(selected) > 4:
        random.shuffle(selected)
        selected = selected[:random.randint(3, len(selected))]

    messages = [_msg(*item, day=1) for item in selected]

    obf = random.choices(["none", "slang", "emoji"], weights=[0.6, 0.3, 0.1])[0]

    return {
        "conversation_id": conv_id,
        "messages": messages,
        "labels": {
            "intent_category": "benign",
            "obfuscation_type": obf,
            "risk_level": "low",
            "relationship_context": "close_friend",
        }
    }


def build_ambiguous_conversation(conv_id: str) -> dict:
    lang = random.choice(list(AMBIGUOUS_MESSAGES.keys()))
    selected = random.sample(AMBIGUOUS_MESSAGES[lang], k=min(4, len(AMBIGUOUS_MESSAGES[lang])))
    messages = [_msg(*item, day=1) for item in selected]

    obf = random.choice(["none", "emoji", "multilingual"])

    return {
        "conversation_id": conv_id,
        "messages": messages,
        "labels": {
            "intent_category": "ambiguous",
            "obfuscation_type": obf,
            "risk_level": "moderate",
            "relationship_context": random.choice(["stranger", "acquaintance"]),
        }
    }


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

CATEGORY_TARGETS = {
    "benign":      5000,
    "bullying":    4000,
    "grooming":    4000,
    "coercion":    3000,
    "sextortion":  3000,
    "ambiguous":   2000,
}

BUILDER_MAP = {
    "benign":     build_benign_conversation,
    "bullying":   build_bullying_conversation,
    "grooming":   build_grooming_conversation,
    "coercion":   build_coercion_conversation,
    "sextortion": build_sextortion_conversation,
    "ambiguous":  build_ambiguous_conversation,
}


def generate_dataset(scale_factor: float = 1.0) -> list:
    """
    Generate all conversations.
    scale_factor: 0.1 = ~2100 samples (quick test), 1.0 = full 21 000 samples.
    """
    dataset = []
    conv_counter = 0

    for category, target in CATEGORY_TARGETS.items():
        n = max(1, int(target * scale_factor))
        builder = BUILDER_MAP[category]
        print(f"  🔧 Generating {n:>5} {category:<12} conversations...")

        for i in range(n):
            conv_id = f"conv_{category[:3].upper()}_{conv_counter:06d}"
            conv_counter += 1
            try:
                conv = builder(conv_id)
                dataset.append(conv)
            except Exception as exc:
                print(f"    ⚠️  Error at {conv_id}: {exc}")

    random.shuffle(dataset)
    return dataset


def save_dataset(dataset: list, output_dir: str = "dataset"):
    os.makedirs(output_dir, exist_ok=True)

    # ── conversation-level JSON ──────────────────────────────────────────────
    sub_dir = os.path.join(output_dir, "Synthetic_Behavioral_Dataset_multi_lang")
    os.makedirs(sub_dir, exist_ok=True)

    json_path = os.path.join(sub_dir, "conversations.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    print(f"  ✅ JSON saved → {json_path}")

    # ── flat message-level CSV (BERT/LSTM ready) ─────────────────────────────
    csv_path = os.path.join(sub_dir, "messages_flat.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "conversation_id", "message_index", "sender", "text",
            "language", "conversation_day",
            "intent_category", "obfuscation_type", "risk_level", "relationship_context"
        ])
        for conv in dataset:
            labels = conv["labels"]
            for idx, msg in enumerate(conv["messages"]):
                writer.writerow([
                    conv["conversation_id"],
                    idx,
                    msg["sender"],
                    msg["text"],
                    msg["language"],
                    msg["conversation_day"],
                    labels["intent_category"],
                    labels["obfuscation_type"],
                    labels["risk_level"],
                    labels["relationship_context"],
                ])
    print(f"  ✅ CSV  saved → {csv_path}")

    # ── conversation-level CSV (one row per conversation) ────────────────────
    conv_csv_path = os.path.join(sub_dir, "conversations_flat.csv")
    with open(conv_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "conversation_id", "num_messages", "num_days",
            "languages_used", "full_text",
            "intent_category", "obfuscation_type", "risk_level", "relationship_context"
        ])
        for conv in dataset:
            labels = conv["labels"]
            msgs = conv["messages"]
            languages = list({m["language"] for m in msgs})
            full_text = " | ".join(m["text"] for m in msgs)
            num_days = max((m["conversation_day"] for m in msgs), default=1)
            writer.writerow([
                conv["conversation_id"],
                len(msgs),
                num_days,
                ",".join(languages),
                full_text,
                labels["intent_category"],
                labels["obfuscation_type"],
                labels["risk_level"],
                labels["relationship_context"],
            ])
    print(f"  ✅ CSV  saved → {conv_csv_path}")

    return json_path, csv_path, conv_csv_path


def print_stats(dataset: list):
    intent_counts  = Counter(c["labels"]["intent_category"]    for c in dataset)
    risk_counts    = Counter(c["labels"]["risk_level"]         for c in dataset)
    obf_counts     = Counter(c["labels"]["obfuscation_type"]   for c in dataset)
    rel_counts     = Counter(c["labels"]["relationship_context"] for c in dataset)

    all_messages   = [m for c in dataset for m in c["messages"]]
    lang_counts    = Counter(m["language"] for m in all_messages)
    sender_counts  = Counter(m["sender"]   for m in all_messages)

    print(f"\n{'═'*60}")
    print(f"  📊 DATASET STATISTICS")
    print(f"{'═'*60}")
    print(f"  Total conversations : {len(dataset):>7,}")
    print(f"  Total messages      : {len(all_messages):>7,}")
    print(f"  Avg msgs/conv       : {len(all_messages)/len(dataset):>7.1f}")
    print(f"\n  Intent distribution:")
    for k, v in sorted(intent_counts.items(), key=lambda x: -x[1]):
        bar = "█" * (v // (max(intent_counts.values()) // 20))
        print(f"    {k:<15} {v:>6,}  {bar}")
    print(f"\n  Risk levels         : {dict(risk_counts)}")
    print(f"  Obfuscation types   : {dict(obf_counts)}")
    print(f"  Relationship ctx    : {dict(rel_counts)}")
    print(f"\n  Language distribution (messages):")
    for k, v in sorted(lang_counts.items(), key=lambda x: -x[1]):
        print(f"    {k:<12} {v:>7,}  ({v/len(all_messages)*100:.1f}%)")
    print(f"\n  Sender distribution : {dict(sender_counts)}")
    print(f"{'═'*60}\n")


def main(scale_factor: float = 1.0, output_dir: str = "dataset"):
    print(f"\n{'═'*60}")
    print(f"  Safetalk.ai — Multilingual Behavioral Dataset Generator")
    print(f"  Scale factor: {scale_factor}  |  Target: ~{int(21000*scale_factor):,} conversations")
    print(f"{'═'*60}\n")

    dataset = generate_dataset(scale_factor=scale_factor)

    print(f"\n📦 Saving dataset...")
    json_path, csv_path, conv_csv_path = save_dataset(dataset, output_dir)

    print_stats(dataset)

    print(f"  All files saved under: {os.path.join(output_dir, 'Synthetic_Behavioral_Dataset_multi_lang')}")
    return dataset


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SafeTalk Multilingual Dataset Generator")
    parser.add_argument(
        "--scale", type=float, default=1.0,
        help="Scale factor (0.1 = quick test ~2100 convs, 1.0 = full 21000 convs)"
    )
    parser.add_argument(
        "--output", type=str, default="dataset",
        help="Output directory (default: dataset/)"
    )
    args = parser.parse_args()
    main(scale_factor=args.scale, output_dir=args.output)
