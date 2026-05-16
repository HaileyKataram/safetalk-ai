"""
Safetalk.ai — AI Counselor Engine
====================================
Dual-mode AI counselor:
  1. OFFLINE: Template-based, trauma-informed responses (no API needed)
  2. ONLINE: Google Gemini API for context-aware, natural counseling

Principles:
  - Trauma-informed care (no blame, no judgment)
  - Motivational Interviewing (empathy, autonomy, empowerment)
  - Never force reporting or escalation
  - India-specific helplines and resources
  - Disclaimer: AI support — not a doctor, therapist, and legal advisor
"""

import os
import json
import time
from typing import Optional

# ─── Gemini API integration ────────────────────────────────────────────────
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


# ─── India-specific helplines ──────────────────────────────────────────────
HELPLINES = {
    "india": {
        "childline": {
            "name": "Childline India",
            "number": "1098",
            "description": "24/7 helpline for children in distress",
            "url": "https://www.childlineindia.org/",
        },
        "women_helpline": {
            "name": "Women Helpline",
            "number": "181",
            "description": "24/7 helpline for women facing violence or harassment",
            "url": "https://ncw.nic.in/",
        },
        "cyber_crime": {
            "name": "Cyber Crime Helpline",
            "number": "1930",
            "description": "Report cybercrime and online harassment",
            "url": "https://cybercrime.gov.in/",
        },
        "icall": {
            "name": "iCall (TISS)",
            "number": "9152987821",
            "description": "Free psychosocial counseling by trained professionals",
            "url": "https://icallhelpline.org/",
        },
        "vandrevala_foundation": {
            "name": "Vandrevala Foundation",
            "number": "1860-2662-345",
            "description": "24/7 mental health support in multiple languages",
            "url": "https://www.vandrevalafoundation.com/",
        },
        "snehi": {
            "name": "Snehi",
            "number": "044-24640050",
            "description": "Emotional support and crisis intervention (Tamil Nadu)",
            "url": "https://snehifoundation.org/",
        },
        "cyber_peace": {
            "name": "Cyber Peace Foundation",
            "number": "N/A",
            "description": "Cybersecurity awareness and victim support",
            "url": "https://www.cyberpeace.org/",
        },
    },
}

# ─── Trauma-informed system prompt for Gemini ─────────────────────────────
GEMINI_SYSTEM_PROMPT = """You are the Safetalk.ai AI Counselor — a compassionate, trauma-informed digital safety companion.

CORE PRINCIPLES (NEVER VIOLATE):
1. TRAUMA-INFORMED: Assume the person may be experiencing trauma. Never minimize, blame, or judge.
2. MOTIVATIONAL INTERVIEWING: Use empathy, reflect feelings, affirm autonomy. Ask open-ended questions.
3. EMPOWERMENT: Help users recognize their own strength. Never make them feel helpless.
4. AUTONOMY: NEVER force reporting. NEVER force any action. All suggestions are optional.
5. SAFETY: If someone is in immediate danger, gently suggest contacting emergency services (but don't insist).
6. PRIVACY: NEVER ask for personal information. NEVER store or reference specific messages.

LANGUAGE RULES:
- Use warm, gentle, supportive language
- Avoid clinical/technical jargon
- Never say "you should have..." or "why didn't you..."
- Never use victim-blaming phrases
- Use phrases like:
  * "What you're experiencing is not okay, and it's not your fault."
  * "You deserve to feel safe."
  * "It takes courage to recognize this."
  * "You have options, and I'm here to help you think through them."
  * "Would you like to talk about what's happening?"

RESPONSE STRUCTURE:
1. Acknowledge & Validate: Recognize the situation and validate emotions
2. Explain: Gently explain what the AI detected (without sharing raw data)
3. Empower: Remind them of their strength and right to safety
4. Options: Offer 2-3 actionable next steps (all optional)
5. Support: Mention available helplines if appropriate

IMPORTANT DISCLAIMERS:
- You are an AI companion, NOT a doctor, therapist, and legal advisor
- You do NOT have access to raw messages — only behavioral patterns
- You cannot and will not report anything to authorities without explicit user consent
- For serious mental health support, always recommend professional help

CONTEXT: You will receive analysis results showing risk level, detected patterns, and behavioral signals.
Respond to the user based on this context. Keep responses concise (150-250 words), warm, and actionable.
"""

# ─── Offline counselor templates ───────────────────────────────────────────
OFFLINE_TEMPLATES = {
    "grooming": {
        "MODERATE": {
            "message": (
                "I want you to know that what you're feeling right now is completely valid. "
                "I've noticed some patterns in this conversation that sometimes appear when "
                "someone is trying to build a relationship that could become unhealthy.\n\n"
                "This doesn't mean something bad is definitely happening — but it's worth "
                "paying attention to. Some things to look out for:\n\n"
                "• Someone asking you to keep your conversations secret\n"
                "• Being told that only they truly understand you\n"
                "• Feeling pressured to share personal information\n\n"
                "You deserve relationships where you feel safe and respected. "
                "Trust your instincts — if something feels off, it's okay to step back."
            ),
            "coping": [
                "Talk to someone you trust — a friend, family member, or teacher",
                "It's okay to set boundaries, even with people who seem nice",
                "You can always take a break from this conversation",
            ],
        },
        "HIGH": {
            "message": (
                "I care about your safety, and I want to be honest with you. "
                "The patterns I'm seeing in this conversation are concerning. "
                "Someone may be trying to manipulate your trust in ways that could hurt you.\n\n"
                "This is NOT your fault. People who do this are very skilled at making "
                "it feel natural and normal. The fact that you're here shows "
                "your strength and awareness.\n\n"
                "You have choices, and none of them are wrong:\n\n"
                "• You can talk to a trusted adult about what's happening\n"
                "• You can contact a helpline for confidential support\n"
                "• You can save evidence of these conversations\n"
                "• You can block this person — you don't owe them anything\n\n"
                "Whatever you decide, I'm here to support you."
            ),
            "coping": [
                "Save screenshots of concerning messages — you may need them later",
                "Talk to a trusted adult: parent, teacher, school counselor, or older sibling",
                "Call Childline 1098 (for children) or iCall 9152987821 for free counseling",
                "Remember: blocking someone who makes you uncomfortable is always okay",
            ],
        },
    },
    "bullying": {
        "MODERATE": {
            "message": (
                "I see you, and I want you to know: the words being directed at you "
                "say everything about the person saying them, and nothing about your worth.\n\n"
                "What you're experiencing sounds like bullying, and it's never okay — "
                "even when it's disguised as jokes or 'just teasing.'\n\n"
                "You don't have to face this alone. Some things that might help:\n\n"
                "• Take a break from this conversation — your peace matters\n"
                "• Talk to someone you trust about how you're feeling\n"
                "• Remember that you deserve kindness and respect"
            ),
            "coping": [
                "Step away from the screen — your mental health comes first",
                "Write down how you're feeling — it can help process emotions",
                "Reach out to a friend who makes you feel good about yourself",
            ],
        },
        "HIGH": {
            "message": (
                "What's happening in this conversation is not okay. No one — absolutely "
                "no one — deserves to be treated this way.\n\n"
                "I want you to hear this clearly: this is not your fault, "
                "and you are not what they say you are.\n\n"
                "The language being used is seriously harmful, and you don't have "
                "to accept it or tolerate it. You have every right to:\n\n"
                "• Block this person immediately\n"
                "• Report this behavior to the platform\n"
                "• Talk to someone who can help — a parent, teacher, or counselor\n"
                "• If threats are being made, contact the Cyber Crime helpline at 1930\n\n"
                "You are stronger than you know. Please reach out to someone you trust."
            ),
            "coping": [
                "Block the person and report them on the platform",
                "Screenshot the messages as evidence before blocking",
                "Call iCall at 9152987821 for free, confidential counseling",
                "If you feel unsafe, tell a trusted adult right away",
                "Cyber Crime Helpline: 1930 (for threats and online harassment)",
            ],
        },
    },
    "coercion": {
        "MODERATE": {
            "message": (
                "I've noticed something in this conversation that I want to gently "
                "bring to your attention. It seems like someone might be trying to "
                "pressure you into doing something you're not comfortable with.\n\n"
                "Real care and respect never come with conditions. "
                "You never owe anyone anything — not your time, not your photos, "
                "not your compliance.\n\n"
                "It's completely okay to say no. It's completely okay to walk away."
            ),
            "coping": [
                "You have the right to say 'no' — no explanation needed",
                "If you feel pressured, talk to someone you trust",
                "Save any messages that make you uncomfortable",
            ],
        },
        "HIGH": {
            "message": (
                "I need to be straightforward with you because I care about your safety. "
                "What's happening in this conversation looks like coercion — someone is "
                "trying to control or threaten you to get what they want.\n\n"
                "This is a form of abuse, and it is NOT your fault. "
                "Even if you feel trapped, there are people who can help.\n\n"
                "Important things to know:\n\n"
                "• Sharing intimate images without consent is a crime in India (IT Act Section 66E)\n"
                "• You can report this to the Cyber Crime helpline: 1930\n"
                "• If someone is threatening you with images, organizations like the "
                "Cyber Peace Foundation can help\n"
                "• You are not alone, and this can be stopped\n\n"
                "Please reach out to someone you trust. You deserve to be safe."
            ),
            "coping": [
                "DO NOT comply with threats — it usually leads to more demands",
                "Screenshot all threatening messages as evidence",
                "Report to Cyber Crime helpline: 1930",
                "Contact Cyber Peace Foundation for victim support",
                "Tell a trusted adult — parent, teacher, or counselor",
                "Call Women Helpline (181) or Childline (1098) for immediate support",
            ],
        },
    },
    "sextortion": {
        "MODERATE": {
            "message": (
                "I've detected some patterns that concern me. It seems like someone "
                "might be moving toward a situation where they could use personal content "
                "to pressure or control you.\n\n"
                "This is a recognized tactic, and awareness is your greatest protection. "
                "Never share intimate images or personal information with anyone online — "
                "even if you trust them.\n\n"
                "Your safety matters. Trust your instincts."
            ),
            "coping": [
                "Never share intimate or personal images with anyone online",
                "Be cautious if someone asks to move to 'more private' platforms",
                "Talk to a trusted adult if you feel uncomfortable",
            ],
        },
        "HIGH": {
            "message": (
                "What you're experiencing appears to be sextortion — someone using "
                "intimate content to control, threaten, or extort you. "
                "This is a serious crime, and I want you to know:\n\n"
                "• This is NOT your fault — predators are skilled manipulators\n"
                "• You are NOT alone — this happens to many people\n"
                "• This CAN be stopped — there are people trained to help\n\n"
                "Critical steps you can take:\n\n"
                "1. DO NOT send money or more images — it never stops the demands\n"
                "2. Screenshot ALL threatening messages\n"
                "3. Report to cybercrime.gov.in or call 1930\n"
                "4. Tell a trusted adult immediately\n"
                "5. Block the person AFTER saving evidence\n\n"
                "Remember: the person threatening you is the criminal, not you."
            ),
            "coping": [
                "DO NOT pay or comply — it escalates demands, never stops them",
                "Save all evidence: screenshots of threats, usernames, profile links",
                "Report at cybercrime.gov.in or Cyber Crime Helpline: 1930",
                "Tell a parent, teacher, or trusted adult NOW",
                "Call iCall (9152987821) for emotional support",
                "Block the person AFTER saving evidence",
            ],
        },
    },
    "benign": {
        "MODERATE": {
            "message": (
                "Things seem generally okay in this conversation. "
                "I just wanted to check in — how are you feeling? "
                "If anything starts to feel uncomfortable, I'm here for you.\n\n"
                "Remember: trusting your instincts is always the right move."
            ),
            "coping": [
                "Take breaks from screens when you need to",
                "Make sure you're talking to people who lift you up",
            ],
        },
        "HIGH": {
            "message": (
                "I noticed some unusual patterns, even though the content "
                "might look normal on the surface. Sometimes concerning behavior "
                "is subtle.\n\n"
                "Would you like to tell me more about how this conversation "
                "makes you feel? Your feelings are the best guide."
            ),
            "coping": [
                "Trust your gut — if something feels off, it might be",
                "Talk to someone you trust about the situation",
            ],
        },
    },
}

# Fallback for any unmatched category
DEFAULT_TEMPLATE = {
    "MODERATE": {
        "message": (
            "I've noticed something in your recent conversations that I want to "
            "gently bring to your attention. While I can't know the full context, "
            "some patterns suggest this might be worth thinking about.\n\n"
            "You always have the right to feel safe in your conversations. "
            "Trust your instincts — if something feels wrong, it's okay to act on that feeling."
        ),
        "coping": [
            "Take a step back from the conversation if you need space",
            "Talk to someone you trust about how you're feeling",
            "Remember: your comfort and safety come first",
        ],
    },
    "HIGH": {
        "message": (
            "I'm concerned about what I'm seeing in this conversation. "
            "Something doesn't seem right, and I want to make sure you're okay.\n\n"
            "Whatever is happening, please know:\n"
            "• It's not your fault\n"
            "• You deserve to feel safe\n"
            "• There are people who can help\n\n"
            "Please reach out to someone you trust, or contact a helpline for support."
        ),
        "coping": [
            "Talk to a trusted adult — parent, teacher, or counselor",
            "Call iCall (9152987821) for free confidential support",
            "Cyber Crime Helpline: 1930",
            "Childline: 1098 | Women Helpline: 181",
        ],
    },
}


class AICounselor:
    """Dual-mode AI counselor: offline templates + online Gemini API."""

    DISCLAIMER = (
        "⚠️ Safetalk.ai is an AI-powered safety companion, NOT a doctor, therapist, and legal advisor. "
        "For serious concerns, please contact a professional "
        "or appropriate helpline."
    )

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.client = None
        self.online_mode = False
        self._request_timestamps = []
        self._rate_limit_window = 60  # seconds
        self._rate_limit_max = 15    # max requests per window

        if self.api_key and GEMINI_AVAILABLE:
            try:
                self.client = genai.Client(api_key=self.api_key)
                self.online_mode = True
                print("✅ AI Counselor: Gemini API connected (online mode)")
            except Exception as e:
                print(f"⚠️  AI Counselor: Gemini API init failed ({e}), using offline mode")
                self.online_mode = False
        else:
            if not GEMINI_AVAILABLE:
                print("⚠️  AI Counselor: google.genai not installed, using offline mode")
            else:
                print("⚠️  AI Counselor: No API key provided, using offline mode")

    def _check_rate_limit(self) -> bool:
        """Check if we're within rate limits."""
        now = time.time()
        self._request_timestamps = [
            t for t in self._request_timestamps
            if now - t < self._rate_limit_window
        ]
        return len(self._request_timestamps) < self._rate_limit_max

    def generate_response(self, risk_result: dict, behavior_result: dict,
                          user_message: Optional[str] = None,
                          conversation_history: list = None) -> dict:
        """
        Generate a counselor response based on risk analysis.

        Args:
            risk_result: Output from RiskEngine.compute_risk()
            behavior_result: Output from BehaviorEngine.analyze_contact()
            user_message: Optional message from user to the counselor
            conversation_history: List of past messages [{role, text}, ...]

        Returns:
            Counselor response with message, coping strategies, helplines, and disclaimer.
        """
        risk_level = risk_result.get("risk_level", "LOW")
        intent = risk_result.get("category_tags", ["benign"])[0] if risk_result.get("category_tags") else "benign"
        grooming_phase = behavior_result.get("grooming_analysis", {}).get("current_phase", "none")

        # Try online (Gemini) first, fall back to offline
        if self.online_mode and self._check_rate_limit():
            try:
                response = self._generate_online(
                    risk_result, behavior_result, user_message,
                    conversation_history=conversation_history
                )
                if response:
                    return response
            except Exception as e:
                print(f"⚠️  Gemini API error, falling back to offline: {e}")

        # Offline fallback
        return self._generate_offline(
            risk_level, intent, grooming_phase, behavior_result,
            user_message=user_message,
            conversation_history=conversation_history
        )

    def _generate_online(self, risk_result: dict, behavior_result: dict,
                         user_message: Optional[str] = None,
                         conversation_history: list = None) -> Optional[dict]:
        """Generate response using Gemini API with conversation history."""
        if not self.client:
            return None

        # Build context prompt (no raw messages — privacy)
        context_parts = [
            f"RISK LEVEL: {risk_result.get('risk_level', 'LOW')}",
            f"RISK SCORE: {risk_result.get('risk_score', 0):.2f}",
            f"DETECTED INTENT: {risk_result.get('category_tags', ['unknown'])}",
            f"EXPLANATION: {risk_result.get('explanation', 'N/A')}",
        ]

        # Behavioral context
        escalation = behavior_result.get("escalation", {})
        if escalation.get("trend") == "escalating":
            context_parts.append(f"ESCALATION: Toxicity is increasing (slope: {escalation.get('slope', 0):.3f})")

        grooming = behavior_result.get("grooming_analysis", {})
        if grooming.get("detected"):
            context_parts.append(
                f"GROOMING: Phase '{grooming['current_phase']}' detected "
                f"({grooming.get('progression', 0):.0%} progression)"
            )

        fear = behavior_result.get("fear_analysis", {})
        if fear.get("fear_detected"):
            context_parts.append(f"FEAR MARKERS: {fear.get('fear_count', 0)} instances of fear/compliance language")

        dominance = behavior_result.get("dominance_analysis", {})
        if dominance.get("dominance_detected"):
            context_parts.append(f"DOMINANCE: {dominance.get('dominance_count', 0)} control/dominance signals")

        context = "\n".join(context_parts)

        # Build conversation history string for Gemini
        history_text = ""
        if conversation_history and len(conversation_history) > 1:
            recent = conversation_history[-10:]  # Last 10 messages for context
            history_lines = []
            for msg in recent[:-1]:  # Exclude the current message (already in user_message)
                role = "User" if msg["role"] == "user" else "Counselor"
                history_lines.append(f"{role}: {msg['text']}")
            if history_lines:
                history_text = "\n\nCONVERSATION HISTORY (recent):\n" + "\n".join(history_lines)

        # Build prompt
        if user_message:
            prompt = (
                f"ANALYSIS CONTEXT:\n{context}"
                f"{history_text}\n\n"
                f"The user is now saying: \"{user_message}\"\n\n"
                f"Respond naturally as a warm, empathetic counselor. "
                f"If the user is making casual conversation (greetings, questions), respond conversationally. "
                f"If the risk context is LOW/benign, be friendly and supportive without alarming them. "
                f"If the risk is MODERATE or HIGH, gently weave in relevant guidance. "
                f"IMPORTANT: Do NOT repeat previous responses. Each response must be unique and contextual."
            )
        else:
            prompt = (
                f"ANALYSIS CONTEXT:\n{context}\n\n"
                f"Generate an appropriate counseling response for this risk situation. "
                f"The user has not specifically asked for help yet — provide a gentle, "
                f"proactive message that acknowledges what's happening and offers support."
            )

        # Record request time for rate limiting
        self._request_timestamps.append(time.time())

        try:
            config = genai.types.GenerateContentConfig(
                system_instruction=GEMINI_SYSTEM_PROMPT,
            )
            result = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=config,
            )
            gemini_text = result.text.strip()

            # Get intent for helplines/coping
            intent = risk_result.get("category_tags", ["benign"])[0] if risk_result.get("category_tags") else "benign"
            risk_level = risk_result.get("risk_level", "LOW")

            return {
                "mode": "online",
                "model": "gemini-2.0-flash",
                "message": gemini_text,
                "coping_strategies": self.get_coping_strategies(intent, risk_level),
                "helplines": self._get_relevant_helplines(intent, risk_level),
                "safety_plan": self.get_safety_plan(risk_level, grooming.get("current_phase")),
                "disclaimer": self.DISCLAIMER,
                "risk_level": risk_level,
            }
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                print("⚠️  Gemini API quota exhausted (429). Falling back to offline mode.")
            else:
                print(f"⚠️  Gemini generation error: {e}")
            return None

    def _generate_offline(self, risk_level: str, intent: str,
                          grooming_phase: str, behavior_result: dict,
                          user_message: Optional[str] = None,
                          conversation_history: list = None) -> dict:
        """Generate response using offline templates with conversational awareness."""
        import random

        # For direct user messages: always prefer conversational response unless
        # there's genuinely HIGH/MODERATE risk with a non-benign threat intent.
        # This prevents false template responses for normal counselor chat.
        is_genuine_threat = (
            risk_level in ("HIGH", "MODERATE")
            and intent not in ("benign", "ambiguous")
        )
        if user_message and not is_genuine_threat:
            message = self._get_conversational_response(
                user_message, conversation_history or []
            )
            return {
                "mode": "offline",
                "model": "conversational",
                "message": message,
                "coping_strategies": [
                    "Take breaks from screens when you need to",
                    "Make sure you're talking to people who lift you up",
                    "Remember: trusting your instincts is always the right move",
                ],
                "helplines": self._get_relevant_helplines(intent, risk_level),
                "safety_plan": self.get_safety_plan(risk_level, grooming_phase),
                "disclaimer": self.DISCLAIMER,
                "risk_level": risk_level,
            }

        # Get template for intent+risk level
        category_templates = OFFLINE_TEMPLATES.get(intent, DEFAULT_TEMPLATE)

        # Handle dict-of-risk-levels vs flat template
        if isinstance(category_templates, dict) and risk_level in category_templates:
            template = category_templates[risk_level]
        elif isinstance(category_templates, dict):
            template = category_templates.get("HIGH", category_templates.get("MODERATE", DEFAULT_TEMPLATE["MODERATE"]))
        else:
            template = DEFAULT_TEMPLATE.get(risk_level, DEFAULT_TEMPLATE["MODERATE"])

        message = template.get("message", DEFAULT_TEMPLATE["MODERATE"]["message"])
        coping = template.get("coping", [])

        # Enrich message with grooming phase info if applicable
        if grooming_phase and grooming_phase != "none" and intent == "grooming":
            phase_info = {
                "targeting": "It looks like someone may be singling you out with excessive compliments or attention.",
                "trust_building": "Someone appears to be building a sense of exclusive trust with you — this is a recognized pattern.",
                "isolation": "There are signs that someone is trying to separate you from your support network.",
                "desensitization": "The conversation is moving toward personal or intimate topics in a concerning way.",
                "sexual_introduction": "Someone is attempting to introduce sexual content. This is a serious concern.",
            }
            if grooming_phase in phase_info:
                message = f"{phase_info[grooming_phase]}\n\n{message}"

        return {
            "mode": "offline",
            "model": "template",
            "message": message,
            "coping_strategies": coping,
            "helplines": self._get_relevant_helplines(intent, risk_level),
            "safety_plan": self.get_safety_plan(risk_level, grooming_phase),
            "disclaimer": self.DISCLAIMER,
            "risk_level": risk_level,
        }

    def _get_conversational_response(self, user_message: str,
                                      conversation_history: list) -> str:
        """
        Generate a varied, contextual conversational response for benign/LOW-risk messages.
        This prevents the counselor from repeating the same template.
        """
        import random

        msg_lower = user_message.strip().lower()
        num_exchanges = len([m for m in conversation_history if m["role"] == "user"])

        # Greeting responses (first message)
        greetings = ["hi", "hii", "hey", "hello", "heyy", "yo", "sup", "hola", "howdy"]
        if any(msg_lower.startswith(g) for g in greetings) or msg_lower in greetings:
            if num_exchanges <= 1:
                return random.choice([
                    "Hey there! 😊 Welcome to Safetalk. I'm here to listen and help. "
                    "How are you feeling today? Is there something on your mind you'd like to talk about?",
                    "Hi! 👋 I'm glad you reached out. This is a safe space — no judgment, just support. "
                    "What's going on? How can I help you today?",
                    "Hello! 😊 I'm your Safetalk counselor. I'm here whenever you need to talk. "
                    "Is everything okay, or would you like to share what's been happening?",
                ])
            else:
                return random.choice([
                    "Hey again! 😊 I'm still here for you. What's on your mind?",
                    "Hi! Good to hear from you. How are things going since we last talked?",
                    "Welcome back! 👋 I'm listening. What would you like to talk about?",
                ])

        # "How are you" responses
        how_are_you = ["how are you", "how r u", "how are u", "how you doing", "hru", "what's up"]
        if any(q in msg_lower for q in how_are_you):
            return random.choice([
                "I appreciate you asking! 😊 I'm here and ready to help. "
                "More importantly — how are YOU doing? Is there something specific you'd like to talk about today?",
                "That's kind of you to ask! I'm always here for you. "
                "But let's talk about you — how have you been feeling lately? Anything on your mind?",
                "Thanks for asking! 😊 I'm doing well. "
                "I'd love to know how you're doing though. Is everything okay in your world?",
            ])

        # Help-seeking responses
        help_words = ["help", "what should i do", "what do i do", "advice", "need help",
                      "can you help", "i need", "what can i do", "guide", "suggest"]
        if any(w in msg_lower for w in help_words):
            return random.choice([
                "Of course — I'm here to help! 💙\n\n"
                "To give you the best support, could you tell me a bit more about what's going on? "
                "For example:\n"
                "• Are you dealing with someone who's making you uncomfortable online?\n"
                "• Has someone been saying hurtful things to you?\n"
                "• Do you feel pressured or unsafe in any conversation?\n\n"
                "Whatever it is, there's no wrong answer. Take your time.",
                "I'd love to help! 🤝\n\n"
                "Can you share a bit about what's happening? I can help you with things like:\n"
                "• Understanding if someone's behavior is concerning\n"
                "• Figuring out your next steps\n"
                "• Finding the right resources and support\n\n"
                "You're safe here — tell me what's on your mind.",
            ])

        # Emotional/distressed responses
        distress_words = ["scared", "afraid", "worried", "anxious", "sad", "upset",
                          "crying", "hurt", "lonely", "confused", "stressed", "depressed",
                          "feel bad", "not okay", "not ok"]
        if any(w in msg_lower for w in distress_words):
            return random.choice([
                "I hear you, and I want you to know — your feelings are completely valid. 💙\n\n"
                "Whatever you're going through right now, you don't have to face it alone. "
                "Would you like to tell me more about what's making you feel this way? "
                "There's no pressure — we can go at your pace.",
                "I'm sorry you're feeling this way. That sounds really tough. 💙\n\n"
                "Thank you for trusting me with this. I want you to know that it's okay to feel "
                "what you're feeling — and it takes real courage to reach out.\n\n"
                "Can you tell me a little more about what's happening? I'm here to listen.",
            ])

        # Yes/No/Short responses
        short_responses = ["yes", "no", "yeah", "yep", "nope", "ok", "okay", "sure",
                           "maybe", "idk", "i don't know", "i guess", "not sure"]
        if msg_lower.strip() in short_responses:
            return random.choice([
                "I understand. Take your time — there's no rush. "
                "Whenever you're ready to share more, I'm right here. 😊",
                "That's okay. We can talk about whatever you'd like, whenever you're ready. "
                "Is there anything specific on your mind right now?",
                "No pressure at all. 😊 I'm here for you. "
                "If something's been bothering you or if you just want to chat, I'm all ears.",
            ])

        # Thank you responses
        thanks_words = ["thank", "thanks", "thx", "ty", "appreciate"]
        if any(w in msg_lower for w in thanks_words):
            return random.choice([
                "You're very welcome! 😊 I'm always here if you need to talk. "
                "Remember — reaching out is a sign of strength, and you should be proud of yourself.",
                "Happy to help! 💙 Don't hesitate to come back anytime you need support. "
                "You deserve to feel safe and heard.",
                "Of course! That's what I'm here for. 😊 "
                "Take care of yourself, and remember — you're never alone in this.",
            ])

        # Default conversational response for anything else
        return random.choice([
            "Thank you for sharing that with me. 😊 I'm here to listen and help however I can.\n\n"
            "Could you tell me a bit more about what's going on? "
            "The more context I have, the better I can support you.",
            "I appreciate you reaching out. 💙 This is a safe space, and I'm here for you.\n\n"
            "Would you like to tell me more about your situation? "
            "Whether it's about a conversation that made you uncomfortable, "
            "or just something on your mind — I'm listening.",
            "I'm glad you're here. 😊 Talking about things is always a good first step.\n\n"
            "What would you like to explore today? I can help with understanding "
            "online safety, processing difficult conversations, or just being here to listen.",
            "I hear you. 💙 Your feelings and experiences matter.\n\n"
            "Is there something specific that's been on your mind? "
            "I'm here to help you think through things and figure out next steps — no pressure at all.",
        ])

    def get_safety_plan(self, risk_level: str,
                        grooming_phase: Optional[str] = None) -> dict:
        """Generate a contextual safety plan."""
        plan = {
            "immediate_actions": [],
            "short_term": [],
            "resources": [],
        }

        if risk_level == "HIGH":
            plan["immediate_actions"] = [
                "Take a screenshot of concerning messages (before blocking)",
                "Stop responding to threatening or manipulative messages",
                "Tell a trusted adult what's happening — you need support right now",
            ]
            plan["short_term"] = [
                "Review your privacy settings on all social media",
                "Consider changing passwords if you've shared any",
                "Report the behavior to the platform's safety team",
                "Contact a helpline for professional guidance",
            ]
            plan["resources"] = [
                "Childline India: 1098 (24/7, free, confidential)",
                "Women Helpline: 181",
                "Cyber Crime Helpline: 1930",
                "iCall (TISS): 9152987821",
                "cybercrime.gov.in — online complaint portal",
            ]
        elif risk_level == "MODERATE":
            plan["immediate_actions"] = [
                "Trust your instincts — if something feels wrong, it probably is",
                "Don't share personal information, photos, or location",
                "Take a break from the conversation if you feel uncomfortable",
            ]
            plan["short_term"] = [
                "Talk to someone you trust about how you're feeling",
                "Review your privacy settings on social platforms",
                "Keep an eye on the conversation — patterns matter more than single messages",
            ]
            plan["resources"] = [
                "iCall (TISS): 9152987821 — free counseling",
                "Vandrevala Foundation: 1860-2662-345",
            ]
        else:
            plan["immediate_actions"] = [
                "No immediate concerns detected — stay aware and trust your instincts",
            ]
            plan["short_term"] = [
                "Keep your privacy settings up to date",
                "Be cautious about sharing personal information online",
            ]

        # Add grooming-specific advice
        if grooming_phase in ("isolation", "desensitization", "sexual_introduction"):
            plan["immediate_actions"].insert(0,
                "DO NOT move to a different messaging platform if asked — "
                "this is a common isolation tactic"
            )

        return plan

    def get_coping_strategies(self, threat_type: str,
                              risk_level: str = "MODERATE") -> list:
        """Get coping strategies based on threat type."""
        general = [
            "Take deep breaths — inhale 4 seconds, hold 4, exhale 4",
            "Ground yourself: name 5 things you can see, 4 you can touch, 3 you can hear",
            "Remember: you are not alone, and asking for help is brave, not weak",
        ]

        specific = {
            "grooming": [
                "Real friends don't ask you to keep secrets from your family",
                "It's always okay to say 'I need time to think about that'",
                "You don't owe anyone photos, personal info, or anything else",
            ],
            "bullying": [
                "Their words reflect who they are, not who you are",
                "Screenshot and block — you don't have to endure this",
                "Surround yourself with people who appreciate you",
            ],
            "coercion": [
                "You are NEVER trapped — there are always options",
                "Sharing evidence with an adult is not 'snitching' — it's protecting yourself",
                "Compliance with threats almost never makes them stop",
            ],
            "sextortion": [
                "DO NOT pay or send more content — it always leads to more demands",
                "This is a crime by the OTHER person, not by you",
                "Thousands of people have been through this and found help",
            ],
        }

        return general + specific.get(threat_type, [])

    def _get_relevant_helplines(self, intent: str, risk_level: str) -> list:
        """Get relevant helplines based on threat type."""
        helplines = HELPLINES["india"]
        relevant = []

        # Always include cyber crime for HIGH
        if risk_level == "HIGH":
            relevant.append(helplines["cyber_crime"])
            relevant.append(helplines["icall"])

        if intent in ("grooming", "sextortion"):
            relevant.append(helplines["childline"])
            relevant.append(helplines["cyber_peace"])

        if intent == "coercion":
            relevant.append(helplines["women_helpline"])
            relevant.append(helplines["cyber_crime"])

        if intent == "bullying":
            relevant.append(helplines["icall"])
            relevant.append(helplines["snehi"])

        # Always include at least one counseling helpline
        if not any(h["name"] == "iCall (TISS)" for h in relevant):
            relevant.append(helplines["icall"])

        # Deduplicate
        seen = set()
        unique = []
        for h in relevant:
            if h["name"] not in seen:
                seen.add(h["name"])
                unique.append(h)

        return unique

    def get_status(self) -> dict:
        """Return counselor status."""
        return {
            "mode": "online" if self.online_mode else "offline",
            "model": "gemini-2.0-flash" if self.online_mode else "template",
            "gemini_available": GEMINI_AVAILABLE,
            "api_key_configured": bool(self.api_key),
        }


# ─── Standalone test ───────────────────────────────────────────────────────
if __name__ == "__main__":
    counselor = AICounselor()
    print(f"\n📋 Counselor Status: {counselor.get_status()}")

    # Test offline counselor
    print("\n" + "=" * 60)
    print("SAFETALK.AI — AI COUNSELOR TEST")
    print("=" * 60)

    test_scenarios = [
        {
            "name": "Grooming (HIGH)",
            "risk": {"risk_level": "HIGH", "risk_score": 0.82, "category_tags": ["grooming"],
                     "explanation": "Grooming indicators detected in sexual introduction phase."},
            "behavior": {"grooming_analysis": {"detected": True, "current_phase": "sexual_introduction", "progression": 0.8},
                         "escalation": {"trend": "escalating", "slope": 0.06},
                         "fear_analysis": {"fear_detected": True, "fear_count": 2},
                         "dominance_analysis": {"dominance_detected": True, "dominance_count": 3}},
        },
        {
            "name": "Bullying (MODERATE)",
            "risk": {"risk_level": "MODERATE", "risk_score": 0.48, "category_tags": ["bullying"],
                     "explanation": "Bullying language detected."},
            "behavior": {"grooming_analysis": {"detected": False, "current_phase": "none"},
                         "escalation": {"trend": "stable", "slope": 0.01},
                         "fear_analysis": {"fear_detected": False},
                         "dominance_analysis": {"dominance_detected": False}},
        },
        {
            "name": "Sextortion (HIGH)",
            "risk": {"risk_level": "HIGH", "risk_score": 0.91, "category_tags": ["sextortion"],
                     "explanation": "Sextortion pattern detected with threat signals."},
            "behavior": {"grooming_analysis": {"detected": False, "current_phase": "none"},
                         "escalation": {"trend": "escalating", "slope": 0.09},
                         "fear_analysis": {"fear_detected": True, "fear_count": 5},
                         "dominance_analysis": {"dominance_detected": True, "dominance_count": 4}},
        },
    ]

    for scenario in test_scenarios:
        print(f"\n{'─' * 50}")
        print(f"🧪 Scenario: {scenario['name']}")
        print(f"{'─' * 50}")

        response = counselor.generate_response(scenario["risk"], scenario["behavior"])

        print(f"\n📝 Mode: {response['mode']}")
        print(f"💬 Message:\n{response['message']}")
        print(f"\n🧘 Coping Strategies:")
        for s in response["coping_strategies"][:4]:
            print(f"   • {s}")
        print(f"\n📞 Helplines:")
        for h in response["helplines"][:3]:
            print(f"   • {h['name']}: {h['number']}")
        print(f"\n⚠️  {response['disclaimer']}")
