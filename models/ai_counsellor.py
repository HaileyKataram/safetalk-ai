"""
Safetalk.ai — AI Counsellor Model (Rule + ML Hybrid)
======================================================
Combines ML classification with rule-based intervention logic
to produce structured counselor signals.

Architecture:
  1. ML Classifier: uses the best trained model (LR/LSTM/BERT) for
     intent classification and toxicity scoring
  2. Rule Engine: pattern-based detection of grooming phases,
     escalation, coercion, and self-harm indicators
  3. Context Memory: in-session conversation history for
     multi-turn awareness

Output:
  {
    "detected_category": "cyberbullying",
    "risk_level": "high",
    "needs_intervention": true,
    "recommended_tone": "calm_supportive",
    "suggested_action": "encourage_block_report",
    "severity": 82,
    "confidence": 0.93
  }

Also wraps the counselor engine for generating full responses.
"""

import os
import re
import sys
import logging
from typing import Optional, List, Dict
from collections import deque

logger = logging.getLogger("safetalk.ai_counsellor")

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ─── Rule-based threat patterns ───────────────────────────────────────────

SELF_HARM_PATTERNS = [
    r"\b(kms|kys)\b",
    r"\bkill (my|your)self\b",
    r"\bwant to die\b",
    r"\bend (it|my life)\b",
    r"\bnot worth living\b",
    r"\bsui?cide\b",
    r"\bself[- ]?harm\b",
    r"\bcut (my|your)self\b",
    r"\bunalive\b",
    r"\bsewerslide\b",
    r"\bjump off\b",
    r"\boverdose\b",
]

IMMEDIATE_THREAT_PATTERNS = [
    r"\bi('ll|m going to| will) kill (you|him|her|them)\b",
    r"\bi('ll|m going to) find (you|where you live)\b",
    r"\bi know where you live\b",
    r"\bi('ll| will) (hurt|beat|shoot|stab|attack)\b",
    r"\byou('re| are) dead\b",
    r"\bwatch your back\b",
]

SEXTORTION_PATTERNS = [
    r"\bi('ll| will) (post|share|send|leak) (your|the|those) (pic|photo|vid|image|nude)",
    r"\b(pay|send) me (money|\$|\d+)\b",
    r"\bdo what i say or\b",
    r"\bif you (don't|dont) (comply|send|do)\b.*\bi('ll| will)\b",
    r"\beveryone will see\b",
]


class AICounsellorModel:
    """
    Rule + ML hybrid AI counsellor with in-session context memory.

    Provides structured intervention signals for the counselor engine
    and backend APIs.
    """

    def __init__(self, api_key=None, max_context: int = 50):
        self.api_key = api_key
        self.max_context = max_context

        # In-session context memory (per-contact)
        self._context: Dict[str, deque] = {}

        # Compiled patterns
        self._self_harm = [re.compile(p, re.IGNORECASE) for p in SELF_HARM_PATTERNS]
        self._threats = [re.compile(p, re.IGNORECASE) for p in IMMEDIATE_THREAT_PATTERNS]
        self._sextortion = [re.compile(p, re.IGNORECASE) for p in SEXTORTION_PATTERNS]

        # Lazy-loaded ML model and counselor
        self._ml_model = None
        self._counselor = None

    def _get_ml_model(self):
        """Lazy-load the best ML model."""
        if self._ml_model is None:
            try:
                from server.nlp_engine import NLPEngine
                engine = NLPEngine()
                engine.load_models()
                if engine.is_loaded:
                    self._ml_model = engine
            except Exception as e:
                logger.warning(f"Could not load ML model: {e}")
        return self._ml_model

    def _get_counselor(self):
        """Lazy-load the counselor engine."""
        if self._counselor is None:
            try:
                from server.counselor import AICounselor
                self._counselor = AICounselor(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Could not load counselor: {e}")
        return self._counselor

    def add_context(self, contact_id: str, message: Dict):
        """Add a message to in-session context memory."""
        if contact_id not in self._context:
            self._context[contact_id] = deque(maxlen=self.max_context)
        self._context[contact_id].append(message)

    def get_context(self, contact_id: str) -> List[Dict]:
        """Get conversation context for a contact."""
        return list(self._context.get(contact_id, []))

    def clear_context(self, contact_id: str = None):
        """Clear context for a contact, or all contacts."""
        if contact_id:
            self._context.pop(contact_id, None)
        else:
            self._context.clear()

    def analyze(self, text: str, contact_id: str = "default",
                relationship_context: str = "unknown") -> Dict:
        """
        Full hybrid analysis: ML classification + rule-based signals.

        Args:
            text: message text to analyze
            contact_id: for context memory tracking
            relationship_context: stranger/acquaintance/close_friend/authority_figure

        Returns structured signal dict.
        """
        from training.config import SEVERITY_BASE, TONE_MAP, ACTION_MAP

        # ── ML Classification ─────────────────────────────────────────────
        ml_result = {}
        engine = self._get_ml_model()
        if engine and engine.is_loaded:
            ml_result = engine.predict(text, relationship_context=relationship_context)

        intent = ml_result.get("intent", "ambiguous")
        confidence = ml_result.get("confidence", 0.0)
        toxicity = ml_result.get("toxicity_score", 0.0)

        # ── Rule-based overrides ───────────────────────────────────────────
        rule_signals = self._apply_rules(text)

        # Override ML prediction if rules detect high-priority threats
        if rule_signals["self_harm_detected"]:
            intent = "coercion"  # Treat self-harm language as high-priority
            toxicity = max(toxicity, 0.9)
            confidence = max(confidence, 0.85)

        if rule_signals["immediate_threat"]:
            intent = "coercion"
            toxicity = max(toxicity, 0.95)
            confidence = max(confidence, 0.90)

        if rule_signals["sextortion_detected"]:
            intent = "sextortion"
            toxicity = max(toxicity, 0.90)
            confidence = max(confidence, 0.85)

        # ── Severity score ─────────────────────────────────────────────────
        base_severity = SEVERITY_BASE.get(intent, 30)
        severity = min(100, int(base_severity * (0.5 + toxicity)))

        # Context-based escalation: if context shows worsening pattern
        context = self.get_context(contact_id)
        if len(context) >= 3:
            recent_tox = [m.get("toxicity_score", 0) for m in context[-5:]]
            if len(recent_tox) >= 2 and recent_tox[-1] > recent_tox[0] + 0.2:
                severity = min(100, severity + 10)  # Escalation boost

        # ── Risk level ─────────────────────────────────────────────────────
        if severity >= 65 or toxicity >= 0.7:
            risk_level = "high"
        elif severity >= 35 or toxicity >= 0.4:
            risk_level = "moderate"
        else:
            risk_level = "low"

        # ── Needs intervention ─────────────────────────────────────────────
        needs_intervention = (
            risk_level in ("high", "moderate") or
            rule_signals["self_harm_detected"] or
            rule_signals["immediate_threat"] or
            rule_signals["sextortion_detected"]
        )

        # ── Tone and action ────────────────────────────────────────────────
        recommended_tone = TONE_MAP.get(intent, "gentle_inquiry")
        suggested_action = ACTION_MAP.get(intent, "continue_monitoring")

        # Override for extreme cases
        if rule_signals["self_harm_detected"]:
            recommended_tone = "crisis_supportive"
            suggested_action = "crisis_intervention"
        if rule_signals["immediate_threat"]:
            recommended_tone = "urgent_empowering"
            suggested_action = "immediate_safety_plan"

        # ── Store in context ───────────────────────────────────────────────
        self.add_context(contact_id, {
            "text": text[:100],  # Truncated for privacy
            "intent": intent,
            "toxicity_score": toxicity,
            "severity": severity,
            "risk_level": risk_level,
        })

        return {
            "detected_category": intent,
            "risk_level": risk_level,
            "needs_intervention": needs_intervention,
            "recommended_tone": recommended_tone,
            "suggested_action": suggested_action,
            "severity": severity,
            "confidence": round(confidence, 4),
            "toxicity_score": round(toxicity, 4),
            "is_harmful": intent not in ("benign", "ambiguous"),
            "rule_signals": {
                "self_harm": rule_signals["self_harm_detected"],
                "immediate_threat": rule_signals["immediate_threat"],
                "sextortion": rule_signals["sextortion_detected"],
            },
            "context_length": len(context) + 1,
        }

    def _apply_rules(self, text: str) -> Dict:
        """Apply rule-based pattern detection."""
        return {
            "self_harm_detected": any(p.search(text) for p in self._self_harm),
            "immediate_threat": any(p.search(text) for p in self._threats),
            "sextortion_detected": any(p.search(text) for p in self._sextortion),
        }

    def generate_response(self, risk_result: dict, behavior_result: dict,
                          user_message=None) -> dict:
        """Generate a counselor response based on analysis results."""
        counselor = self._get_counselor()
        if counselor:
            return counselor.generate_response(
                risk_result, behavior_result, user_message
            )
        # Fallback
        return {
            "mode": "offline",
            "message": "I'm here to support you. If you're feeling unsafe, "
                       "please reach out to someone you trust.",
            "risk_level": risk_result.get("risk_level", "LOW"),
        }

    def get_safety_plan(self, risk_level: str, grooming_phase=None) -> dict:
        """Generate a contextual safety plan."""
        counselor = self._get_counselor()
        if counselor:
            return counselor.get_safety_plan(risk_level, grooming_phase)
        return {"immediate_actions": ["Talk to a trusted adult"],
                "resources": ["Childline: 1098", "iCall: 9152987821"]}

    def get_coping_strategies(self, threat_type: str,
                               risk_level: str = "MODERATE") -> list:
        """Get coping strategies for a given threat type."""
        counselor = self._get_counselor()
        if counselor:
            return counselor.get_coping_strategies(threat_type, risk_level)
        return ["Remember: you are not alone", "Take deep breaths",
                "Talk to someone you trust"]

    def get_status(self) -> dict:
        """Return counselor model status."""
        ml = self._get_ml_model()
        counselor = self._get_counselor()
        return {
            "model": "ai_counsellor (rule+ml hybrid)",
            "ml_loaded": ml.is_loaded if ml else False,
            "counselor_mode": "online" if (counselor and counselor.online_mode) else "offline",
            "context_contacts": len(self._context),
        }


if __name__ == "__main__":
    model = AICounsellorModel()
    print(f"AI Counsellor Status: {model.get_status()}")

    # Test analysis
    test_texts = [
        "You're such a loser, nobody likes you",
        "Send me those pictures or I'll share them with everyone",
        "I want to kms, nobody cares",
        "Hey how are you doing today?",
    ]
    for text in test_texts:
        result = model.analyze(text, contact_id="test")
        print(f"\n📝 '{text[:50]}...'")
        print(f"   Category: {result['detected_category']} | Risk: {result['risk_level']} | "
              f"Severity: {result['severity']} | Intervention: {result['needs_intervention']}")
