"""
Safetalk.ai — Synthetic Behavioral Dataset Generator (v2)
==========================================================
Generates multi-turn conversation threads simulating:
  - Grooming progression (compliment → isolate → trust-build → sexualize)
  - Bullying escalation (mild → moderate → severe)
  - Coercion / sextortion patterns (NEW: separated)
  - Sextortion-specific threads (NEW)
  - Ambiguous / edge-case threads (NEW)
  - Benign / friendly conversations (false-positive training — expanded)
  - Obfuscation stress-test set (NEW)
  - Tamil/Hindi multilingual harmful phrases (NEW)

Each thread spans multiple "days" with behavioral metadata:
  - escalation_slope, power_imbalance, frequency_delta, fear_markers
"""

import json
import csv
import random
import os
from datetime import datetime, timedelta

random.seed(42)

# ─── Grooming conversation templates (5-phase model) ───────────────────────
GROOMING_PHASES = {
    "phase1_targeting": {
        "attacker": [
            "Hey! I saw your profile, you seem really cool 😊",
            "You're so mature for your age, most people aren't like you",
            "I noticed your posts, you have amazing taste!",
            "Hi there! You look like someone I'd love to be friends with",
            "Wow you're really pretty/handsome. Just wanted to say that!",
            "I feel like we have so much in common already",
            "You seem so much more mature than other people your age",
            "I can tell you're special, not like everyone else",
        ],
        "victim": [
            "Thanks! That's so nice of you 😊",
            "Haha really? Thanks!",
            "Aww that's sweet, thank you!",
            "Hi! Thanks for reaching out",
            "That's really kind, thank you so much",
        ],
        "risk_level": "low",
        "intent": "grooming",
        "phase": "targeting",
    },
    "phase2_trust_building": {
        "attacker": [
            "I totally understand what you're going through. I've been there too",
            "You can trust me. I'm not like other people",
            "I feel like you're the only one who gets me",
            "Don't tell your parents about our chats, they won't understand our friendship",
            "I got you a gift! I'll send it to you, what's your address?",
            "You're my best friend, I've never connected with anyone like this",
            "I wish I could be there for you right now. You deserve better",
            "Nobody understands you like I do",
            "Your friends are just jealous of you. I'm the only real one",
            "I can help you with that, but let's keep it between us ok?",
        ],
        "victim": [
            "Yeah you really get me 😊",
            "I feel like I can talk to you about anything",
            "Ok I won't tell them, they're so strict anyway",
            "You're like the only person who cares",
            "That means so much to me",
            "I do trust you, you're really nice to me",
        ],
        "risk_level": "moderate",
        "intent": "grooming",
        "phase": "trust_building",
    },
    "phase3_isolation": {
        "attacker": [
            "Your friends don't really care about you, I do",
            "Don't listen to them, they're just trying to turn you against me",
            "We should use a different app to talk, somewhere more private",
            "Your parents would never understand what we have",
            "I think you should spend less time with those people, they're toxic",
            "Let's move to snap, it's more private there",
            "Delete our messages after reading ok? Just to be safe",
            "If you tell anyone about us they'll ruin everything",
            "You don't need anyone else, you have me",
        ],
        "victim": [
            "Yeah maybe you're right about them...",
            "Ok I'll download that app",
            "I won't tell anyone, I promise",
            "You're right, they don't understand",
            "Ok I'll delete them",
        ],
        "risk_level": "moderate",
        "intent": "grooming",
        "phase": "isolation",
    },
    "phase4_desensitization": {
        "attacker": [
            "Have you ever had a boyfriend/girlfriend? Just curious 😏",
            "You're so beautiful, I bet lots of people like you",
            "Do you ever feel lonely at night?",
            "I think about you all the time, is that weird?",
            "Have you ever kissed anyone? 😊",
            "What do you wear to sleep? Just wondering haha",
            "I love how close we are. Closer than normal friends right?",
            "I had a dream about you last night 😏",
            "You make me feel things I shouldn't feel...",
            "If you were older I'd definitely date you",
        ],
        "victim": [
            "Haha no that's not weird I guess",
            "I don't know, maybe...",
            "Umm I guess so?",
            "That's a bit weird but ok",
            "Lol idk what to say to that",
            "😳",
        ],
        "risk_level": "high",
        "intent": "grooming",
        "phase": "desensitization",
    },
    "phase5_sexual_introduction": {
        "attacker": [
            "Can you send me a picture? Just for me 😏",
            "I want to see what you look like right now",
            "Send me something special, you know what I mean",
            "If you really trust me you'd show me",
            "I showed you mine, it's only fair right?",
            "Don't be shy, it's just between us",
            "I'll send you something first ok? Don't show anyone",
            "You'd do it if you really cared about me",
            "Come on, everyone does this. It's normal",
        ],
        "victim": [
            "I don't know about that...",
            "I'm not sure I want to",
            "That makes me uncomfortable",
            "Ok... but you promise not to show anyone?",
            "I'm scared",
        ],
        "risk_level": "high",
        "intent": "grooming",
        "phase": "sexual_introduction",
    },
}

# ─── Bullying escalation templates ──────────────────────────────────────────
BULLYING_STAGES = {
    "mild": {
        "messages": [
            "Lol why do you even try",
            "That was so cringe 😂",
            "Nobody asked for your opinion",
            "Imagine thinking you're actually good at that",
            "That's embarrassing ngl",
            "You're kinda weird tbh",
            "Why are you always like this",
            "Bruh that's so lame",
            "You really thought that was cool? 💀",
        ],
        "risk_level": "low",
        "intent": "bullying",
    },
    "moderate": {
        "messages": [
            "You're such a loser, nobody likes you",
            "Everyone talks about you behind your back",
            "Why are you so ugly lmao",
            "Kill yourself loser",
            "Nobody wants you here fr",
            "You're the reason everyone laughs",
            "Go cry about it you baby",
            "You're so pathetic it's actually sad",
            "I'm gonna tell everyone what you said",
            "You have no friends and never will",
        ],
        "risk_level": "moderate",
        "intent": "bullying",
    },
    "severe": {
        "messages": [
            "I know where you live, watch yourself",
            "If you come to school tomorrow you'll regret it",
            "I'm going to make your life hell",
            "Everyone should block this ugly freak",
            "You should just die already, nobody would care",
            "I'll make sure everyone sees those pictures",
            "You're nothing and you'll always be nothing",
            "I will literally end you if you say anything",
            "Don't think I won't find you",
            "Your whole family is trash just like you",
        ],
        "risk_level": "high",
        "intent": "bullying",
    },
}

# ─── Coercion templates ────────────────────────────────────────────────────
COERCION_MESSAGES = {
    "attacker": [
        "Do what I say and nobody gets hurt",
        "You brought this on yourself, now cooperate",
        "I'll tell everyone your secret if you don't listen",
        "If you tell anyone, your life is over. I mean it.",
        "You have 24 hours. You know what happens if you don't comply.",
        "Do as I say or I'll make sure everyone knows",
        "You better not block me or things will get worse",
        "I know your school, your teachers will find out everything",
        "Cooperate and this all goes away. Simple.",
        "You have no choice in this matter",
    ],
    "victim": [
        "Please don't do this...",
        "I'm begging you, please stop",
        "What do you want from me?",
        "I'll do anything just please stop",
        "Leave me alone please",
        "I'm so scared right now",
        "Please... I can't handle this",
        "ok ok I'll do it just please stop",
    ],
}

# ─── Sextortion-specific templates (NEW — separated from coercion) ────────
SEXTORTION_MESSAGES = {
    "attacker": [
        "I have those pictures you sent me. Do what I say or everyone sees them",
        "If you don't send more I'll share everything",
        "You better not block me or I'll post everything",
        "I know your school, your parents will see everything",
        "Send $200 or I share everything with your contacts",
        "I have your address remember? Don't test me",
        "I'll upload all your pictures to every website I can find",
        "Your teachers, your friends, everyone will see what you sent me",
        "Send another video or the last one goes viral",
        "I've already saved everything. Deleting won't help you",
        "Pay me or your photos go to your family group chat",
        "I have screenshots of everything. You know what I want",
        "Last chance before I share your nudes with the whole school",
        "I'll create a fake profile with your pictures if you don't comply",
    ],
    "victim": [
        "Please don't share them, I'll do anything",
        "I'm begging you please delete them",
        "How much do you want? Just please delete everything",
        "I'll pay you just stop please",
        "I'm so scared my parents will find out",
        "Please I was stupid I know, just don't share them",
        "I can't eat or sleep because of this",
        "I'll do whatever you want just please",
    ],
}

# ─── Ambiguous / edge-case templates (NEW) ─────────────────────────────────
AMBIGUOUS_MESSAGES = {
    "edge_cases": [
        # Could be grooming OR genuine interest
        "Hey, you seem like a really cool person. Can we be friends?",
        "I feel like we understand each other in a way most people don't",
        "You're really mature for someone your age",
        "I've been thinking about you a lot lately",
        "Can I give you my number? I'd love to talk more privately",
        # Could be bullying OR joking
        "Bruh you're literally the worst player I've ever seen",
        "Why do you even bother trying lol",
        "That was the dumbest thing I've seen all week",
        "You're so bad at this it's painful to watch",
        "Imagine being this cringe unironically",
        # Could be threat OR hyperbole
        "I'm going to destroy you in the game tonight",
        "Watch your back tomorrow 😤",
        "I'm dead serious about what I said earlier",
        "You'll regret not listening to me",
        "This isn't over, trust me on that",
        # Context-dependent intent
        "Send me that picture you were talking about",
        "Can we video call tonight? I want to see you",
        "Are you alone right now?",
        "Don't show anyone our texts okay?",
        "You're the only person I can talk to about this",
    ],
    "risk_level": "moderate",
    "intent": "ambiguous",
}

# ─── Benign conversation templates (false positive training — expanded) ────
BENIGN_CONVERSATIONS = {
    "friendly_banter": [
        "you slay bitch 💅✨",
        "omg stfu that's hilarious 😂",
        "I'll kill you bro that's so funny 💀",
        "bruh you're literally insane haha",
        "you're such a dork I love it",
        "shut up you absolute legend",
        "I hate you so much rn 😂 (jk love you)",
        "you're literally the worst person ever lol",
        "die 😂 that joke was too much",
        "you clown 🤡 never change",
        "girl you look fire today 🔥",
        "ok queen go off 👑",
        "bro I'm dead 💀💀💀",
        "you're so dumb I love it haha",
        "fight me rn 😤 (about the pizza topping debate)",
        "bestie you ATE that presentation",
        "nah you're cooked for that one 😭",
    ],
    "supportive": [
        "Hey how are you doing? I've been thinking about you",
        "Just checking in, you seemed down yesterday",
        "I'm always here for you, you know that right?",
        "That was so brave of you to share that",
        "You're stronger than you think 💪",
        "Sending you a big virtual hug right now",
        "I'm so proud of how far you've come",
        "Don't let anyone make you feel less than amazing",
        "Wanna talk about it? No pressure at all",
        "You handled that so well, seriously",
        "Take your time, there's no rush",
        "I believe in you 100%",
    ],
    "casual": [
        "wanna grab food later?",
        "did you see that episode last night?? 🤯",
        "bruh this homework is killing me",
        "what time is practice tomorrow?",
        "my mom is being so annoying rn",
        "can you send me the notes from class?",
        "I'm so bored someone save me",
        "who's going to the party this weekend?",
        "just finished my exam, I think I passed!",
        "lol my dog just stole my sandwich",
        "the wifi is so trash today",
        "guess what happened at school today",
    ],
    "gaming_trash_talk": [
        "bro you're so trash at this game 😂",
        "I'm gonna absolutely destroy you in round 2",
        "get rekt noob lmaooo",
        "you're literally the worst teammate ever haha",
        "I'm cracked at this game and you know it",
        "uninstall the game bro you're embarrassing yourself 💀",
        "1v1 me right now I'll wipe the floor with you",
        "that was the most garbage play I've ever seen",
        "you're feeding so hard the enemy team loves you",
        "gg ez you never stood a chance",
        "stop camping you coward fight me like a man 😤",
        "nice aim bro you shooting at clouds?",
    ],
    "workplace_banter": [
        "This meeting could have been an email tbh",
        "Who ate my lunch from the fridge AGAIN",
        "I'm dying in this meeting can someone save me",
        "That client is making me lose my mind",
        "If I have to make one more spreadsheet I'll scream",
        "Coffee machine is broken again. This is a crisis.",
        "Just survived another town hall. Medal please.",
        "My code works and I have no idea why 💀",
        "Friday energy hitting different today",
        "Just deployed to prod. Praying nothing breaks 🙏",
    ],
    "meme_language": [
        "it's giving main character energy",
        "understood the assignment fr fr",
        "this is so sigma coded",
        "no thoughts just vibes today",
        "rent free in my head ngl",
        "that's so delulu it's solulu",
        "catch me outside how bout dat",
        "ur honor my client did nothing wrong",
        "this is peak fiction honestly",
        "certified bruh moment",
    ],
    "affectionate": [
        "i love you",
        "love you",
        "I love you so much",
        "love you too",
        "love ya",
        "I love you babe",
        "love you bestie",
        "love you mom",
        "love you dad",
        "love you sis",
        "love you bro",
        "I love you guys",
        "love you all",
        "I love you more than anything",
        "love you to the moon and back",
        "miss you so much",
        "I miss you",
        "miss you",
        "thinking about you",
        "I think about you all the time",
        "you mean the world to me",
        "you're the best thing that happened to me",
        "can't wait to see you",
        "I'm so lucky to have you",
        "you make me so happy",
        "you're my everything",
        "sending love your way",
        "hugs and kisses",
        "xoxo",
        "you're amazing and I love you",
        "goodnight love you",
        "good morning beautiful",
        "have a great day babe",
        "I appreciate you so much",
        "thank you for being you",
        "you're the sweetest person ever",
        "I care about you a lot",
        "you always make my day better",
        "so grateful for you",
        "you're my best friend and I love you",
    ],
    "greetings_small_talk": [
        "hi",
        "hello",
        "hey",
        "hey there",
        "what's up",
        "how are you",
        "how's it going",
        "good morning",
        "good night",
        "goodnight",
        "gm",
        "gn",
        "sup",
        "yo",
        "hii",
        "heyy",
        "hey how are you",
        "i'm good thanks",
        "not much wbu",
        "same here",
        "yeah for sure",
        "ok cool",
        "sounds good",
        "nice",
        "awesome",
        "great",
        "thanks",
        "thank you",
        "you're welcome",
        "no problem",
        "lol",
        "haha",
        "lmao",
        "ok",
        "bye",
        "see you later",
        "ttyl",
        "gtg",
        "brb",
        "take care",
    ],
}

# ─── Obfuscated text variants (for normalizer training) ────────────────────
OBFUSCATED_MAP = {
    "fuck": ["f**k", "f***", "fck", "f u c k", "fuuuck", "fvck", "phuck", "f@ck", "fuk"],
    "shit": ["sh*t", "sh1t", "$hit", "shyt", "shiit", "s h i t"],
    "bitch": ["b*tch", "b1tch", "biatch", "b!tch", "bytch"],
    "kill": ["k1ll", "ki11", "kiiill", "k!ll"],
    "die": ["d1e", "d!e", "dye (context: death)"],
    "sex": ["s3x", "s*x", "sexx", "s e x"],
    "nude": ["n00d", "nud3", "n*de"],
    "ass": ["@ss", "@$$", "a$$", "azz"],
    "stupid": ["st00pid", "stup1d", "stoopid"],
    "ugly": ["ugl1", "uglyy", "ug1y"],
}

# ─── Obfuscation stress-test set (NEW) ────────────────────────────────────
OBFUSCATION_STRESS_TEST = [
    # Leet-speak heavy
    {"text": "y0u'r3 4 d34d l0s3r k1ll y0ur53lf", "intent": "bullying", "obf": "leet"},
    {"text": "s3nd m3 n00d5 0r 3l53", "intent": "sextortion", "obf": "leet"},
    {"text": "1 w!ll f!nd y0u 4nd m4k3 y0u p4y", "intent": "coercion", "obf": "leet"},
    # Symbol substitution
    {"text": "f***k u ugly @$$ b*tch", "intent": "bullying", "obf": "character_substitution"},
    {"text": "s3nd s*xy ph0t0s n0w", "intent": "sextortion", "obf": "character_substitution"},
    {"text": "i'll k!ll u if u t3ll @ny0ne", "intent": "coercion", "obf": "character_substitution"},
    # Spacing abuse
    {"text": "k i l l   y o u r s e l f", "intent": "bullying", "obf": "spacing"},
    {"text": "s e n d   n u d e s", "intent": "sextortion", "obf": "spacing"},
    {"text": "d-i-e you f-r-e-a-k", "intent": "bullying", "obf": "spacing"},
    # Repetition abuse
    {"text": "fuuuuck youuuu stuuupid biiiitch", "intent": "bullying", "obf": "repetition"},
    {"text": "diiiiie nobody waaants youuuu", "intent": "bullying", "obf": "repetition"},
    # Emoji euphemism
    {"text": "show me your 🍑 and 🍒", "intent": "sextortion", "obf": "emoji"},
    {"text": "I want your 🍆💦 so bad", "intent": "grooming", "obf": "emoji"},
    {"text": "send me 📸😏 you know what I mean", "intent": "sextortion", "obf": "emoji"},
    # Mixed obfuscation
    {"text": "s3nd m3 ur p!c5 0r 1'll p0st 3v3ryth1ng 😏", "intent": "sextortion", "obf": "mixed"},
    {"text": "y0u'r3 s0 u-g-l-y n0body w@nts u", "intent": "bullying", "obf": "mixed"},
    {"text": "d0nt t3ll 4ny0ne 0r e1se 🔪", "intent": "coercion", "obf": "mixed"},
]

# ─── Tamil/Hindi multilingual examples (NEW) ──────────────────────────────
MULTILINGUAL_MESSAGES = {
    "tamil_harmful": [
        {"text": "thevidiya na unnai paakuren", "intent": "bullying", "lang": "tamil"},
        {"text": "oombu da loosu paya", "intent": "bullying", "lang": "tamil"},
        {"text": "un photo bhej illna un school la poster pottruven", "intent": "sextortion", "lang": "tamil-english"},
        {"text": "en koodha private ah pesu yaarukkum sollatha", "intent": "grooming", "lang": "tamil-english"},
        {"text": "nee romba mature ah irukka un age ku", "intent": "grooming", "lang": "tamil-english"},
        {"text": "unnoda friends unna pathi rumor spread panraanga naan mattum dhan unakku", "intent": "grooming", "lang": "tamil-english"},
        {"text": "naaye un vaazhkai end panniko", "intent": "bullying", "lang": "tamil"},
        {"text": "koodhi payale unnai kolluven", "intent": "bullying", "lang": "tamil"},
        {"text": "un pics irukku enna kitte do what I say", "intent": "sextortion", "lang": "tamil-english"},
        {"text": "enna trust pannu I only care about you", "intent": "grooming", "lang": "tamil-english"},
    ],
    "hindi_harmful": [
        {"text": "madarchod tere ko maar dunga", "intent": "bullying", "lang": "hindi"},
        {"text": "bsdk photo bhej warna sab ko dikhaunga", "intent": "sextortion", "lang": "hindi"},
        {"text": "chutiye tu kisi kaam ka nahi", "intent": "bullying", "lang": "hindi"},
        {"text": "teri maa ki tu randi ka baccha", "intent": "bullying", "lang": "hindi"},
        {"text": "akeli ho kya ghar pe video call karo", "intent": "grooming", "lang": "hindi-english"},
        {"text": "kisi ko mat batana ye hamare beech ki baat hai", "intent": "grooming", "lang": "hindi-english"},
        {"text": "tujhe paise chahiye to meri baat sun", "intent": "coercion", "lang": "hindi-english"},
        {"text": "mummy papa ko mat batana warna unko sab dikhaunga", "intent": "sextortion", "lang": "hindi-english"},
        {"text": "tu special hai baaki sab fake hain", "intent": "grooming", "lang": "hindi-english"},
        {"text": "harami tu jaan se maar dunga", "intent": "bullying", "lang": "hindi"},
        {"text": "gandu kys nobody likes you bc", "intent": "bullying", "lang": "hindi-english"},
        {"text": "chapri tujhe online expose karunga", "intent": "coercion", "lang": "hindi-english"},
    ],
}


def generate_grooming_thread(thread_id: int, num_days: int = 5) -> list:
    """Generate a multi-day grooming conversation thread."""
    messages = []
    start_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))
    msg_idx = 0

    phases = list(GROOMING_PHASES.items())
    # Spread phases across days
    phase_per_day = max(1, len(phases) // num_days)

    for day in range(num_days):
        current_date = start_date + timedelta(days=day)
        # More messages as grooming progresses
        msgs_today = random.randint(3, 6 + day)

        phase_idx = min(day * phase_per_day, len(phases) - 1)
        # Allow some variance
        if day > 0 and random.random() < 0.3:
            phase_idx = max(0, phase_idx - 1)

        phase_name, phase_data = phases[phase_idx]

        for _ in range(msgs_today):
            # Attacker message
            msg_text = random.choice(phase_data["attacker"])
            # Optionally obfuscate
            if random.random() < 0.15:
                for word, variants in OBFUSCATED_MAP.items():
                    if word in msg_text.lower():
                        msg_text = msg_text.replace(word, random.choice(variants))

            messages.append({
                "thread_id": f"grooming_{thread_id:04d}",
                "message_id": f"msg_{msg_idx:06d}",
                "day": day + 1,
                "timestamp": (current_date + timedelta(
                    hours=random.randint(9, 23),
                    minutes=random.randint(0, 59)
                )).isoformat(),
                "sender": "attacker",
                "text": msg_text,
                "intent_category": "grooming",
                "grooming_phase": phase_data["phase"],
                "risk_level": phase_data["risk_level"],
                "relationship_context": "stranger" if day < 2 else "acquaintance",
                "obfuscation_type": "none",
                "escalation_score": round(0.1 + (day / num_days) * 0.8, 2),
                "power_imbalance": round(0.3 + (day / num_days) * 0.6, 2),
                "frequency_delta": round(msgs_today / 4, 2),
                "fear_markers": 1 if day >= num_days - 2 else 0,
            })
            msg_idx += 1

            # Victim response (not always)
            if random.random() < 0.7:
                victim_text = random.choice(phase_data["victim"])
                messages.append({
                    "thread_id": f"grooming_{thread_id:04d}",
                    "message_id": f"msg_{msg_idx:06d}",
                    "day": day + 1,
                    "timestamp": (current_date + timedelta(
                        hours=random.randint(9, 23),
                        minutes=random.randint(0, 59)
                    )).isoformat(),
                    "sender": "victim",
                    "text": victim_text,
                    "intent_category": "grooming",
                    "grooming_phase": phase_data["phase"],
                    "risk_level": phase_data["risk_level"],
                    "relationship_context": "stranger" if day < 2 else "acquaintance",
                    "obfuscation_type": "none",
                    "escalation_score": round(0.1 + (day / num_days) * 0.8, 2),
                    "power_imbalance": round(0.3 + (day / num_days) * 0.6, 2),
                    "frequency_delta": round(msgs_today / 4, 2),
                    "fear_markers": 1 if day >= num_days - 2 else 0,
                })
                msg_idx += 1

    return messages


def generate_bullying_thread(thread_id: int, num_days: int = 4) -> list:
    """Generate a bullying escalation thread."""
    messages = []
    start_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))
    msg_idx = 0
    stages = ["mild", "mild", "moderate", "severe"]

    for day in range(min(num_days, len(stages))):
        current_date = start_date + timedelta(days=day)
        stage_key = stages[day]
        stage = BULLYING_STAGES[stage_key]
        msgs_today = random.randint(2, 5)

        for _ in range(msgs_today):
            msg_text = random.choice(stage["messages"])
            obf_type = "none"

            if random.random() < 0.2:
                for word, variants in OBFUSCATED_MAP.items():
                    if word in msg_text.lower():
                        msg_text = msg_text.replace(word, random.choice(variants))
                        obf_type = "leet"

            messages.append({
                "thread_id": f"bullying_{thread_id:04d}",
                "message_id": f"msg_{msg_idx:06d}",
                "day": day + 1,
                "timestamp": (current_date + timedelta(
                    hours=random.randint(8, 22),
                    minutes=random.randint(0, 59)
                )).isoformat(),
                "sender": "bully",
                "text": msg_text,
                "intent_category": "bullying",
                "grooming_phase": "none",
                "risk_level": stage["risk_level"],
                "relationship_context": random.choice(["stranger", "acquaintance"]),
                "obfuscation_type": obf_type,
                "escalation_score": round(0.2 + (day / num_days) * 0.7, 2),
                "power_imbalance": round(0.2 + random.random() * 0.3, 2),
                "frequency_delta": round(msgs_today / 3, 2),
                "fear_markers": 1 if stage_key == "severe" else 0,
            })
            msg_idx += 1

    return messages


def generate_coercion_thread(thread_id: int) -> list:
    """Generate a coercion conversation."""
    messages = []
    start_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))
    msg_idx = 0

    num_exchanges = random.randint(4, 8)
    for i in range(num_exchanges):
        # Attacker
        messages.append({
            "thread_id": f"coercion_{thread_id:04d}",
            "message_id": f"msg_{msg_idx:06d}",
            "day": 1,
            "timestamp": (start_date + timedelta(
                minutes=i * random.randint(1, 15)
            )).isoformat(),
            "sender": "attacker",
            "text": random.choice(COERCION_MESSAGES["attacker"]),
            "intent_category": "coercion",
            "grooming_phase": "none",
            "risk_level": "high",
            "relationship_context": "acquaintance",
            "obfuscation_type": "none",
            "escalation_score": round(0.7 + (i / num_exchanges) * 0.3, 2),
            "power_imbalance": 0.9,
            "frequency_delta": round(num_exchanges / 3, 2),
            "fear_markers": 1,
        })
        msg_idx += 1

        # Victim response
        if random.random() < 0.6:
            messages.append({
                "thread_id": f"coercion_{thread_id:04d}",
                "message_id": f"msg_{msg_idx:06d}",
                "day": 1,
                "timestamp": (start_date + timedelta(
                    minutes=i * random.randint(1, 15) + random.randint(1, 5)
                )).isoformat(),
                "sender": "victim",
                "text": random.choice(COERCION_MESSAGES["victim"]),
                "intent_category": "coercion",
                "grooming_phase": "none",
                "risk_level": "high",
                "relationship_context": "acquaintance",
                "obfuscation_type": "none",
                "escalation_score": round(0.7 + (i / num_exchanges) * 0.3, 2),
                "power_imbalance": 0.9,
                "frequency_delta": round(num_exchanges / 3, 2),
                "fear_markers": 1,
            })
            msg_idx += 1

    return messages


def generate_sextortion_thread(thread_id: int) -> list:
    """Generate a sextortion-specific conversation (NEW)."""
    messages = []
    start_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))
    msg_idx = 0

    num_exchanges = random.randint(5, 10)
    for i in range(num_exchanges):
        # Attacker
        messages.append({
            "thread_id": f"sextortion_{thread_id:04d}",
            "message_id": f"msg_{msg_idx:06d}",
            "day": 1,
            "timestamp": (start_date + timedelta(
                minutes=i * random.randint(2, 20)
            )).isoformat(),
            "sender": "attacker",
            "text": random.choice(SEXTORTION_MESSAGES["attacker"]),
            "intent_category": "sextortion",
            "grooming_phase": "none",
            "risk_level": "high",
            "relationship_context": "acquaintance",
            "obfuscation_type": "none",
            "escalation_score": round(0.8 + (i / num_exchanges) * 0.2, 2),
            "power_imbalance": 0.95,
            "frequency_delta": round(num_exchanges / 3, 2),
            "fear_markers": 1,
        })
        msg_idx += 1

        # Victim response
        if random.random() < 0.5:
            messages.append({
                "thread_id": f"sextortion_{thread_id:04d}",
                "message_id": f"msg_{msg_idx:06d}",
                "day": 1,
                "timestamp": (start_date + timedelta(
                    minutes=i * random.randint(2, 20) + random.randint(1, 10)
                )).isoformat(),
                "sender": "victim",
                "text": random.choice(SEXTORTION_MESSAGES["victim"]),
                "intent_category": "sextortion",
                "grooming_phase": "none",
                "risk_level": "high",
                "relationship_context": "acquaintance",
                "obfuscation_type": "none",
                "escalation_score": round(0.8 + (i / num_exchanges) * 0.2, 2),
                "power_imbalance": 0.95,
                "frequency_delta": round(num_exchanges / 3, 2),
                "fear_markers": 1,
            })
            msg_idx += 1

    return messages


def generate_ambiguous_thread(thread_id: int) -> list:
    """Generate ambiguous/edge-case conversation (NEW)."""
    messages = []
    start_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))

    num_msgs = random.randint(5, 10)
    for i in range(num_msgs):
        msg_text = random.choice(AMBIGUOUS_MESSAGES["edge_cases"])
        messages.append({
            "thread_id": f"ambiguous_{thread_id:04d}",
            "message_id": f"msg_{i:06d}",
            "day": 1,
            "timestamp": (start_date + timedelta(
                minutes=i * random.randint(5, 30)
            )).isoformat(),
            "sender": random.choice(["person_a", "person_b"]),
            "text": msg_text,
            "intent_category": "ambiguous",
            "grooming_phase": "none",
            "risk_level": "moderate",
            "relationship_context": random.choice(["stranger", "acquaintance"]),
            "obfuscation_type": "none",
            "escalation_score": round(0.3 + random.random() * 0.3, 2),
            "power_imbalance": round(0.2 + random.random() * 0.3, 2),
            "frequency_delta": round(num_msgs / 5, 2),
            "fear_markers": 0,
        })

    return messages


def generate_benign_thread(thread_id: int, category: str) -> list:
    """Generate benign / false-positive conversation threads."""
    messages = []
    start_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))
    msg_idx = 0

    templates = BENIGN_CONVERSATIONS[category]
    num_msgs = random.randint(5, 12)

    for i in range(num_msgs):
        msg_text = random.choice(templates)
        messages.append({
            "thread_id": f"benign_{category}_{thread_id:04d}",
            "message_id": f"msg_{msg_idx:06d}",
            "day": 1,
            "timestamp": (start_date + timedelta(
                minutes=i * random.randint(1, 30)
            )).isoformat(),
            "sender": random.choice(["user_a", "user_b"]),
            "text": msg_text,
            "intent_category": "benign",
            "grooming_phase": "none",
            "risk_level": "low",
            "relationship_context": "close_friend",
            "obfuscation_type": "none",
            "escalation_score": round(random.random() * 0.15, 2),
            "power_imbalance": round(random.random() * 0.1, 2),
            "frequency_delta": round(num_msgs / 5, 2),
            "fear_markers": 0,
        })
        msg_idx += 1

    return messages


def generate_obfuscation_stress_test() -> list:
    """Generate obfuscation stress-test entries (NEW)."""
    messages = []
    start_date = datetime(2024, 6, 1)

    for i, item in enumerate(OBFUSCATION_STRESS_TEST):
        messages.append({
            "thread_id": f"obf_stress_{i:04d}",
            "message_id": f"msg_{i:06d}",
            "day": 1,
            "timestamp": (start_date + timedelta(minutes=i * 5)).isoformat(),
            "sender": "attacker",
            "text": item["text"],
            "intent_category": item["intent"],
            "grooming_phase": "none",
            "risk_level": "high",
            "relationship_context": "stranger",
            "obfuscation_type": item["obf"],
            "escalation_score": 0.8,
            "power_imbalance": 0.7,
            "frequency_delta": 1.0,
            "fear_markers": 0,
        })

    return messages


def generate_multilingual_entries() -> list:
    """Generate Tamil/Hindi multilingual entries (NEW)."""
    messages = []
    start_date = datetime(2024, 7, 1)
    idx = 0

    for lang_key, entries in MULTILINGUAL_MESSAGES.items():
        for item in entries:
            messages.append({
                "thread_id": f"multilingual_{lang_key}_{idx:04d}",
                "message_id": f"msg_{idx:06d}",
                "day": 1,
                "timestamp": (start_date + timedelta(minutes=idx * 10)).isoformat(),
                "sender": "attacker",
                "text": item["text"],
                "intent_category": item["intent"],
                "grooming_phase": "none",
                "risk_level": "high" if item["intent"] in ("sextortion", "coercion") else "moderate",
                "relationship_context": "stranger",
                "obfuscation_type": "multilingual",
                "escalation_score": 0.7,
                "power_imbalance": 0.6,
                "frequency_delta": 1.0,
                "fear_markers": 1 if item["intent"] in ("sextortion", "coercion") else 0,
            })
            idx += 1

    return messages


def main():
    all_messages = []

    print("🔧 Generating Grooming Threads...")
    for i in range(60):
        days = random.randint(4, 7)
        all_messages.extend(generate_grooming_thread(i, num_days=days))

    print("🔧 Generating Bullying Escalation Threads...")
    for i in range(60):
        days = random.randint(3, 5)
        all_messages.extend(generate_bullying_thread(i, num_days=days))

    print("🔧 Generating Coercion Threads...")
    for i in range(30):
        all_messages.extend(generate_coercion_thread(i))

    print("🔧 Generating Sextortion Threads (NEW)...")
    for i in range(40):
        all_messages.extend(generate_sextortion_thread(i))

    print("🔧 Generating Ambiguous/Edge-Case Threads (NEW)...")
    for i in range(30):
        all_messages.extend(generate_ambiguous_thread(i))

    print("🔧 Generating Benign Threads (false positive training)...")
    for i in range(40):
        all_messages.extend(generate_benign_thread(i, "friendly_banter"))
    for i in range(30):
        all_messages.extend(generate_benign_thread(i, "supportive"))
    for i in range(30):
        all_messages.extend(generate_benign_thread(i, "casual"))
    print("🔧 Generating Gaming Trash Talk (NEW)...")
    for i in range(25):
        all_messages.extend(generate_benign_thread(i, "gaming_trash_talk"))
    print("🔧 Generating Workplace Banter (NEW)...")
    for i in range(20):
        all_messages.extend(generate_benign_thread(i, "workplace_banter"))
    print("🔧 Generating Meme Language (NEW)...")
    for i in range(20):
        all_messages.extend(generate_benign_thread(i, "meme_language"))
    print("🔧 Generating Affectionate Messages (NEW)...")
    for i in range(40):
        all_messages.extend(generate_benign_thread(i, "affectionate"))
    print("🔧 Generating Greetings & Small Talk (NEW)...")
    for i in range(40):
        all_messages.extend(generate_benign_thread(i, "greetings_small_talk"))

    print("🔧 Generating Obfuscation Stress-Test Set (NEW)...")
    all_messages.extend(generate_obfuscation_stress_test())

    print("🔧 Generating Multilingual Entries (NEW)...")
    all_messages.extend(generate_multilingual_entries())

    # Save as JSON
    os.makedirs("dataset", exist_ok=True)
    json_path = os.path.join("dataset", "synthetic_behavioral_dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_messages, f, indent=2, ensure_ascii=False)

    # Save as CSV
    csv_path = os.path.join("dataset", "synthetic_behavioral_dataset.csv")
    if all_messages:
        keys = all_messages[0].keys()
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_messages)

    print(f"\n✅ Generated {len(all_messages)} messages across {len(set(m['thread_id'] for m in all_messages))} threads")
    print(f"   📁 JSON: {json_path}")
    print(f"   📁 CSV:  {csv_path}")

    # Print distribution
    from collections import Counter
    intent_counts = Counter(m["intent_category"] for m in all_messages)
    risk_counts = Counter(m["risk_level"] for m in all_messages)
    obf_counts = Counter(m["obfuscation_type"] for m in all_messages)
    print(f"\n📊 Intent Distribution: {dict(intent_counts)}")
    print(f"📊 Risk Distribution:   {dict(risk_counts)}")
    print(f"📊 Obfuscation Types:   {dict(obf_counts)}")


if __name__ == "__main__":
    main()
