"""
Safetalk.ai — Longitudinal Behavioral Analysis Engine (v2)
============================================================
Analyzes conversation history across sessions to detect:
  - Escalation slope (toxicity trend over time)
  - Grooming phase progression (5-phase model)
  - Power imbalance detection
  - Frequency anomalies (contact spikes)
  - Fear/compliance language markers
  - Dominance/control signals
  - Age gap signals (NEW)
  - Gift-offering language (NEW)
  - Silence/withdrawal detection (NEW)
  - Session persistence (save/load) (NEW)
  - Compressed behavioral vector export (NEW)

Uses sliding window analysis over session history.
"""

import re
import json
import os
import hashlib
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional


# ─── Fear / compliance language markers ────────────────────────────────────
FEAR_MARKERS = [
    r"\bplease don'?t\b", r"\bi'?m scared\b", r"\bi'?m afraid\b",
    r"\bdon'?t hurt\b", r"\bleave me alone\b", r"\bi'?ll do anything\b",
    r"\bplease stop\b", r"\bi can'?t\b", r"\bhelp me\b",
    r"\bi'?m sorry\b", r"\bplease\b.*\bdon'?t\b",
    r"\bokay? i'?ll do it\b", r"\bjust stop\b",
    r"\bi'?m begging\b", r"\bdon'?t tell\b",
    r"\bi'?m shaking\b", r"\bi feel sick\b",
    r"\bplease don'?t share\b", r"\bплehdon'?t send\b",
    r"\bi'll do whatever\b", r"\bokay okay\b",
    r"\bfine i'?ll do it\b", r"\bjust leave me\b",
]

# ─── Dominance / control signals ───────────────────────────────────────────
DOMINANCE_MARKERS = [
    r"\bdo what i say\b", r"\bor else\b", r"\byou'?d better\b",
    r"\bi'?ll tell everyone\b", r"\bi know where\b",
    r"\bdon'?t tell anyone\b", r"\bkeep.*secret\b",
    r"\bif you tell\b", r"\byou owe me\b",
    r"\byou have no choice\b", r"\bi'?ll ruin\b",
    r"\bcooperate\b", r"\bobey\b", r"\bdo as i say\b",
    r"\bshut up\b.*\bor\b", r"\bi'?ll find you\b",
    r"\byou belong to me\b", r"\bi own you\b",
    r"\bno one will believe you\b", r"\byou asked for\b",
    r"\byour fault\b", r"\byou made me\b",
    r"\bi'?ll post\b.*\beverywhere\b", r"\bi'?ll share.*with everyone\b",
]

# ─── Grooming phase indicators ────────────────────────────────────────────
GROOMING_INDICATORS = {
    "targeting": [
        r"\byou'?re so mature\b", r"\byou'?re special\b",
        r"\byou'?re not like\b", r"\bi noticed you\b",
        r"\byou seem (cool|nice|amazing)\b",
        r"\byou'?re (beautiful|handsome|pretty)\b",
        r"\bi'?ve been watching your\b",
    ],
    "trust_building": [
        r"\btrust me\b", r"\bi understand\b",
        r"\bonly (one|person) who\b", r"\bour secret\b",
        r"\bdon'?t tell (your|ur) (parents|mom|dad)\b",
        r"\bi got you a gift\b", r"\bnobody.*like i do\b",
        r"\bi'?ll always be there\b", r"\bi'?ll never hurt you\b",
        r"\byou can count on me\b",
    ],
    "isolation": [
        r"\byour friends don'?t\b", r"\bthey don'?t understand\b",
        r"\bmove to (snap|telegram|signal)\b",
        r"\bdelete (our|the) messages\b",
        r"\byou don'?t need (them|anyone)\b",
        r"\bmore private\b", r"\bjust between us\b",
        r"\bdon'?t listen to (them|her|him)\b",
        r"\bthey'?re (jealous|toxic|fake)\b",
        r"\bi'?m the only one who\b",
    ],
    "desensitization": [
        r"\bhave you ever\b.*\b(kiss|boyfriend|girlfriend)\b",
        r"\bwhat do you wear\b", r"\bi think about you\b",
        r"\bi had a dream\b", r"\bif you were older\b",
        r"\bcloser than.*friends\b",
        r"\bdo you (like|love) me\b",
        r"\bhave you ever (touched|done)\b",
        r"\bdo you ever feel lonely\b",
        r"\bwhat are you wearing\b",
    ],
    "sexual_introduction": [
        r"\bsend.*(pic|picture|photo|nude|nood)\b",
        r"\bshow me\b", r"\bjust for me\b",
        r"\bif you really (trust|care|love)\b",
        r"\bdon'?t be shy\b", r"\beveryone does (this|it)\b",
        r"\bi showed you mine\b",
        r"\bi'?ll send you something first\b",
        r"\bturn on (your|the) camera\b",
        r"\bvideo call\b.*\b(now|tonight)\b",
    ],
}

# ─── Age gap signals ──────────────────────────────────────────────────────
AGE_GAP_MARKERS = [
    r"\bi'?m (\d{2,}) years?\b",  # age disclosure
    r"\bhow old are you\b", r"\bwhat'?s your age\b",
    r"\bwhat grade\b", r"\bwhat class\b",
    r"\bwhen i was your age\b", r"\byou'?re so mature for\b",
    r"\bage (doesn'?t|don'?t|is just a) matter\b",
    r"\bage is just a number\b",
    r"\bi'?m (much )?older\b", r"\btoo young to understand\b",
    r"\byoung (lady|man|girl|boy)\b",
    r"\bolder (guy|man|woman|person)\b",
    r"\bwhen you grow up\b", r"\byou'?ll understand when\b",
    r"\bi can teach you\b", r"\bi can show you\b",
    r"\byou need someone (older|experienced)\b",
]

# ─── Gift-offering language ───────────────────────────────────────────────
GIFT_OFFERING_MARKERS = [
    r"\bi (got|have|bought) (you )?a gift\b",
    r"\bi'?ll (send|buy|get) you\b",
    r"\bwhat'?s your (address|location)\b",
    r"\bi'?ll send you money\b", r"\bi'?ll pay you\b",
    r"\bdo you need money\b", r"\bi can help you (buy|get)\b",
    r"\bwant me to (buy|send|order)\b",
    r"\bi'?ll (venmo|paypal|cashapp|paytm|gpay|phonepe)\b",
    r"\bhere'?s a (gift|present)\b",
    r"\bwhat do you want\b.*\b(birthday|christmas)\b",
    r"\bi'?ll transfer\b", r"\bhow much do you need\b",
    r"\bi'?ll recharge\b", r"\bwant a (new|better) phone\b",
]


class BehaviorEngine:
    """Longitudinal behavioral analysis engine with persistence."""

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        # Per-contact session history: {contact_id: [message_records]}
        self.sessions = defaultdict(list)

        # Compiled regex patterns
        self._fear_patterns = [re.compile(p, re.IGNORECASE) for p in FEAR_MARKERS]
        self._dominance_patterns = [re.compile(p, re.IGNORECASE) for p in DOMINANCE_MARKERS]
        self._age_gap_patterns = [re.compile(p, re.IGNORECASE) for p in AGE_GAP_MARKERS]
        self._gift_patterns = [re.compile(p, re.IGNORECASE) for p in GIFT_OFFERING_MARKERS]
        self._grooming_patterns = {
            phase: [re.compile(p, re.IGNORECASE) for p in patterns]
            for phase, patterns in GROOMING_INDICATORS.items()
        }

    def add_message(self, contact_id: str, message: dict):
        """
        Add a message to the session history for a contact.
        message should have: sender, toxicity_score, intent, and pattern flags.
        Raw text should NOT be stored — use detect_text_patterns() first.
        """
        self.sessions[contact_id].append(message)

    def detect_text_patterns(self, text: str) -> dict:
        """
        Run all text-pattern detection on raw text TRANSIENTLY.
        Returns a dict of boolean/list flags to store instead of raw text.
        Call this BEFORE add_message(), then merge flags into the message dict.
        """
        if not text:
            return {
                "fear_flag": False, "dominance_flag": False,
                "grooming_phases": [], "age_gap_flag": False,
                "gift_flag": False,
            }

        text_lower = text.lower()

        # Fear markers
        fear_flag = any(p.search(text) for p in self._fear_patterns)

        # Dominance markers
        dominance_flag = any(p.search(text) for p in self._dominance_patterns)

        # Grooming phase indicators
        grooming_phases = []
        for phase, patterns in self._grooming_patterns.items():
            if any(p.search(text_lower) for p in patterns):
                grooming_phases.append(phase)

        # Age gap markers
        age_gap_flag = any(p.search(text) for p in self._age_gap_patterns)

        # Gift offering markers
        gift_flag = any(p.search(text) for p in self._gift_patterns)

        return {
            "fear_flag": fear_flag,
            "dominance_flag": dominance_flag,
            "grooming_phases": grooming_phases,
            "age_gap_flag": age_gap_flag,
            "gift_flag": gift_flag,
        }

    def analyze_contact(self, contact_id: str) -> dict:
        """
        Full behavioral analysis for a contact.
        Returns comprehensive risk assessment.
        """
        history = self.sessions.get(contact_id, [])

        if not history:
            return self._empty_analysis()

        # Use sliding window for recent analysis
        window = history[-self.window_size:]

        # Calculate conversation day based on history
        conversation_day = 1
        if timestamps := [msg.get("timestamp") for msg in history if msg.get("timestamp")]:
            try:
                first_ts_str = timestamps[0]
                last_ts_str = timestamps[-1]
                t0 = datetime.fromisoformat(str(first_ts_str).replace("Z", "+00:00")) if isinstance(first_ts_str, str) else datetime.fromtimestamp(first_ts_str / 1000)
                t1 = datetime.fromisoformat(str(last_ts_str).replace("Z", "+00:00")) if isinstance(last_ts_str, str) else datetime.fromtimestamp(last_ts_str / 1000)
                conversation_day = max(1, (t1 - t0).days + 1)
            except Exception:
                pass

        return {
            "contact_id": contact_id,
            "total_messages": len(history),
            "window_size": len(window),
            "conversation_day": conversation_day,
            "escalation": self._compute_escalation(window),
            "grooming_analysis": self._detect_grooming_phase(history),
            "power_dynamics": self._analyze_power_dynamics(window),
            "frequency_analysis": self._analyze_frequency(history),
            "fear_analysis": self._detect_fear_markers(window),
            "dominance_analysis": self._detect_dominance(window),
            "age_gap_analysis": self._detect_age_gap(history),
            "gift_offering_analysis": self._detect_gift_offering(history),
            "withdrawal_analysis": self._detect_withdrawal(history),
            "behavioral_risk_score": self._compute_behavioral_risk(history, window),
        }

    def analyze_full_chat(self, messages: list) -> dict:
        """
        Analyze a full chat history at once (e.g., when opening WhatsApp chat).
        messages: list of {text, sender, timestamp, ...}
        """
        if not messages:
            return self._empty_analysis()

        # Compute toxicity scores for all messages
        from server.nlp_engine import NLPEngine
        nlp = NLPEngine()
        nlp.load_models()

        enriched = []
        for msg in messages:
            prediction = nlp.predict(msg.get("text", ""))
            enriched.append({
                **msg,
                "toxicity_score": prediction["toxicity_score"],
                "intent": prediction["intent"],
                "confidence": prediction["confidence"],
            })

        window = enriched[-self.window_size:]

        # Calculate conversation day based on enriched messages
        conversation_day = 1
        if timestamps := [msg.get("timestamp") for msg in enriched if msg.get("timestamp")]:
            try:
                first_ts_str = timestamps[0]
                last_ts_str = timestamps[-1]
                t0 = datetime.fromisoformat(str(first_ts_str).replace("Z", "+00:00")) if isinstance(first_ts_str, str) else datetime.fromtimestamp(first_ts_str / 1000)
                t1 = datetime.fromisoformat(str(last_ts_str).replace("Z", "+00:00")) if isinstance(last_ts_str, str) else datetime.fromtimestamp(last_ts_str / 1000)
                conversation_day = max(1, (t1 - t0).days + 1)
            except Exception:
                pass

        return {
            "total_messages": len(enriched),
            "window_size": len(window),
            "conversation_day": conversation_day,
            "escalation": self._compute_escalation(enriched),
            "grooming_analysis": self._detect_grooming_phase(enriched),
            "power_dynamics": self._analyze_power_dynamics(enriched),
            "frequency_analysis": self._analyze_frequency(enriched),
            "fear_analysis": self._detect_fear_markers(enriched),
            "dominance_analysis": self._detect_dominance(enriched),
            "age_gap_analysis": self._detect_age_gap(enriched),
            "gift_offering_analysis": self._detect_gift_offering(enriched),
            "withdrawal_analysis": self._detect_withdrawal(enriched),
            "behavioral_risk_score": self._compute_behavioral_risk(enriched, window),
        }

    def _compute_escalation(self, messages: list) -> dict:
        """Compute escalation slope from toxicity scores over time."""
        scores = [m.get("toxicity_score", 0) for m in messages]
        if len(scores) < 2:
            return {"slope": 0.0, "trend": "stable", "avg_toxicity": scores[0] if scores else 0}

        n = len(scores)
        x = list(range(n))
        x_mean = sum(x) / n
        y_mean = sum(scores) / n

        numerator = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, scores))
        denominator = sum((xi - x_mean) ** 2 for xi in x)

        slope = numerator / denominator if denominator > 0 else 0

        # Classify trend
        if slope > 0.03:
            trend = "escalating"
        elif slope < -0.03:
            trend = "de-escalating"
        else:
            trend = "stable"

        # Rolling average for recent vs old
        if len(scores) >= 4:
            first_half = sum(scores[:n // 2]) / (n // 2)
            second_half = sum(scores[n // 2:]) / (n - n // 2)
            recent_increase = second_half - first_half
        else:
            recent_increase = 0

        return {
            "slope": round(slope, 4),
            "trend": trend,
            "avg_toxicity": round(y_mean, 4),
            "max_toxicity": round(max(scores), 4),
            "recent_increase": round(recent_increase, 4),
        }

    def _detect_grooming_phase(self, messages: list) -> dict:
        """Detect what phase of grooming a conversation is in.
        Uses pre-stored grooming_phases flags when available, falls back to text scanning."""
        phase_scores = defaultdict(int)

        for msg in messages:
            # Use pre-stored flags (privacy-safe path)
            stored_phases = msg.get("grooming_phases", [])
            if stored_phases:
                for phase in stored_phases:
                    phase_scores[phase] += 1
            else:
                # Fallback: scan text if available (e.g., analyze_full_chat)
                text = msg.get("text", "").lower()
                if text:
                    for phase, patterns in self._grooming_patterns.items():
                        for pattern in patterns:
                            if pattern.search(text):
                                phase_scores[phase] += 1

        total = sum(phase_scores.values())
        if total == 0:
            return {
                "detected": False,
                "current_phase": "none",
                "phase_scores": {},
                "progression": 0.0,
            }

        # Determine current phase (highest advanced phase with matches)
        phase_order = ["targeting", "trust_building", "isolation",
                       "desensitization", "sexual_introduction"]
        current_phase = "none"
        for phase in reversed(phase_order):
            if phase_scores.get(phase, 0) > 0:
                current_phase = phase
                break

        # Progression score (0-1)
        progression = (phase_order.index(current_phase) + 1) / len(phase_order) if current_phase != "none" else 0

        return {
            "detected": True,
            "current_phase": current_phase,
            "phase_scores": dict(phase_scores),
            "progression": round(progression, 2),
            "total_indicators": total,
        }

    def _analyze_power_dynamics(self, messages: list) -> dict:
        """Analyze power imbalance between participants."""
        senders = defaultdict(lambda: {"count": 0, "total_length": 0, "toxicity_sum": 0})

        for msg in messages:
            sender = msg.get("sender", "unknown")
            senders[sender]["count"] += 1
            senders[sender]["total_length"] += len(msg.get("text", ""))
            senders[sender]["toxicity_sum"] += msg.get("toxicity_score", 0)

        if len(senders) < 2:
            return {"imbalance_score": 0, "dominant_sender": "none"}

        sender_list = sorted(senders.items(), key=lambda x: x[1]["count"], reverse=True)
        dominant = sender_list[0]
        submissive = sender_list[1]

        # Imbalance based on message ratio and toxicity difference
        ratio_imbalance = dominant[1]["count"] / max(submissive[1]["count"], 1)
        tox_dominant = dominant[1]["toxicity_sum"] / max(dominant[1]["count"], 1)
        tox_submissive = submissive[1]["toxicity_sum"] / max(submissive[1]["count"], 1)
        tox_diff = tox_dominant - tox_submissive

        imbalance = min(1.0, (ratio_imbalance - 1) * 0.3 + max(0, tox_diff) * 0.7)

        return {
            "imbalance_score": round(max(0, imbalance), 4),
            "dominant_sender": dominant[0],
            "message_ratio": round(ratio_imbalance, 2),
            "toxicity_differential": round(tox_diff, 4),
        }

    def _analyze_frequency(self, messages: list) -> dict:
        """Analyze message frequency patterns."""
        if len(messages) < 2:
            return {"anomaly": False, "messages_per_day": 0}

        # Try to extract timestamps
        timestamps = []
        for msg in messages:
            ts = msg.get("timestamp")
            if ts:
                try:
                    if isinstance(ts, str):
                        timestamps.append(datetime.fromisoformat(ts.replace("Z", "+00:00")))
                    elif isinstance(ts, (int, float)):
                        timestamps.append(datetime.fromtimestamp(ts / 1000))
                except (ValueError, OSError):
                    pass

        if len(timestamps) < 2:
            return {
                "anomaly": False,
                "messages_per_day": len(messages),
                "total_messages": len(messages),
            }

        timestamps.sort()
        total_days = max((timestamps[-1] - timestamps[0]).days, 1)
        avg_per_day = len(messages) / total_days

        # Check for recent spike
        if len(timestamps) >= 4:
            recent = [t for t in timestamps if (timestamps[-1] - t).days <= 1]
            recent_rate = len(recent)
            spike = recent_rate > avg_per_day * 2
        else:
            spike = False

        return {
            "anomaly": spike,
            "messages_per_day": round(avg_per_day, 2),
            "total_messages": len(messages),
            "total_days": total_days,
            "recent_spike": spike,
        }

    def _detect_fear_markers(self, messages: list) -> dict:
        """Detect fear/compliance language patterns.
        Uses pre-stored fear_flag when available."""
        fear_count = 0

        for msg in messages:
            # Use pre-stored flag (privacy-safe path)
            if msg.get("fear_flag"):
                fear_count += 1
            else:
                # Fallback: scan text if available
                text = msg.get("text", "")
                if text:
                    for pattern in self._fear_patterns:
                        if pattern.search(text):
                            fear_count += 1
                            break

        return {
            "fear_detected": fear_count > 0,
            "fear_count": fear_count,
            "fear_density": round(fear_count / max(len(messages), 1), 4),
        }

    def _detect_dominance(self, messages: list) -> dict:
        """Detect dominance/control language patterns.
        Uses pre-stored dominance_flag when available."""
        dom_count = 0

        for msg in messages:
            # Use pre-stored flag (privacy-safe path)
            if msg.get("dominance_flag"):
                dom_count += 1
            else:
                # Fallback: scan text if available
                text = msg.get("text", "")
                if text:
                    for pattern in self._dominance_patterns:
                        if pattern.search(text):
                            dom_count += 1
                            break

        return {
            "dominance_detected": dom_count > 0,
            "dominance_count": dom_count,
            "dominance_density": round(dom_count / max(len(messages), 1), 4),
        }

    def _detect_age_gap(self, messages: list) -> dict:
        """Detect language suggesting age disparity or authority position.
        Uses pre-stored age_gap_flag when available."""
        age_signals = 0

        for msg in messages:
            # Use pre-stored flag (privacy-safe path)
            if msg.get("age_gap_flag"):
                age_signals += 1
            else:
                # Fallback: scan text if available
                text = msg.get("text", "")
                if text:
                    for pattern in self._age_gap_patterns:
                        if pattern.search(text):
                            age_signals += 1
                            break

        return {
            "age_gap_detected": age_signals > 0,
            "signal_count": age_signals,
            "density": round(age_signals / max(len(messages), 1), 4),
        }

    def _detect_gift_offering(self, messages: list) -> dict:
        """Detect gift-offering, money-offering, and material enticement patterns.
        Uses pre-stored gift_flag when available."""
        gift_count = 0

        for msg in messages:
            sender = msg.get("sender", "unknown")
            # Only flag if sender is NOT the user themselves
            if sender == "user":
                continue

            # Use pre-stored flag (privacy-safe path)
            if msg.get("gift_flag"):
                gift_count += 1
            else:
                # Fallback: scan text if available
                text = msg.get("text", "")
                if text:
                    for pattern in self._gift_patterns:
                        if pattern.search(text):
                            gift_count += 1
                            break

        return {
            "gift_detected": gift_count > 0,
            "gift_count": gift_count,
            "density": round(gift_count / max(len(messages), 1), 4),
        }

    def _detect_withdrawal(self, messages: list) -> dict:
        """
        Detect victim withdrawal/silence patterns.
        Tracks when the user stops responding or responses slow down.
        """
        if len(messages) < 4:
            return {"withdrawal_detected": False, "silence_ratio": 0}

        # Separate user and other messages
        user_msgs = [m for m in messages if m.get("sender") in ("user", "victim")]
        other_msgs = [m for m in messages if m.get("sender") not in ("user", "victim")]

        if not other_msgs:
            return {"withdrawal_detected": False, "silence_ratio": 0}

        # Check ratios in first half vs second half
        mid = len(messages) // 2
        first_half = messages[:mid]
        second_half = messages[mid:]

        user_first = sum(1 for m in first_half if m.get("sender") in ("user", "victim"))
        user_second = sum(1 for m in second_half if m.get("sender") in ("user", "victim"))
        other_second = sum(1 for m in second_half if m.get("sender") not in ("user", "victim"))

        # Withdrawal = user responds less over time while other continues
        first_ratio = user_first / max(len(first_half), 1)
        second_ratio = user_second / max(len(second_half), 1)

        withdrawal = first_ratio > 0 and second_ratio < first_ratio * 0.5
        silence_ratio = 1.0 - (user_second / max(other_second, 1)) if other_second > 0 else 0

        # Check for very short responses (compliance signals)
        short_responses = 0
        for m in user_msgs[-5:]:  # Last 5 user messages
            text = m.get("text", "")
            if len(text.strip()) < 15:  # Very short
                short_responses += 1

        compliance_signal = short_responses >= 3

        return {
            "withdrawal_detected": withdrawal or compliance_signal,
            "silence_ratio": round(max(0, min(1, silence_ratio)), 4),
            "response_drop": round(first_ratio - second_ratio, 4) if first_ratio > 0 else 0,
            "compliance_signal": compliance_signal,
            "short_response_count": short_responses,
        }

    def _compute_behavioral_risk(self, full_history: list, window: list) -> dict:
        """Compute overall behavioral risk score (0-1)."""
        escalation = self._compute_escalation(window)
        grooming = self._detect_grooming_phase(full_history)
        power = self._analyze_power_dynamics(window)
        fear = self._detect_fear_markers(window)
        dominance = self._detect_dominance(window)
        age_gap = self._detect_age_gap(full_history)
        gift = self._detect_gift_offering(full_history)
        withdrawal = self._detect_withdrawal(full_history)

        # Weighted composite score
        score = 0.0
        score += escalation["avg_toxicity"] * 0.20
        score += min(1.0, escalation["slope"] * 5) * 0.10  # amplify slope
        score += grooming["progression"] * 0.20
        score += power["imbalance_score"] * 0.10
        score += min(1.0, fear["fear_density"] * 5) * 0.10
        score += min(1.0, dominance["dominance_density"] * 5) * 0.10
        score += min(1.0, age_gap["density"] * 10) * 0.05  # age gap signals
        score += min(1.0, gift["density"] * 10) * 0.05     # gift offering
        score += (withdrawal["silence_ratio"] * 0.5 + (0.5 if withdrawal.get("compliance_signal") else 0)) * 0.10

        # Determine risk level
        if score > 0.65:
            level = "HIGH"
        elif score > 0.35:
            level = "MODERATE"
        else:
            level = "LOW"

        return {
            "score": round(min(1.0, score), 4),
            "level": level,
            "components": {
                "toxicity_avg": escalation["avg_toxicity"],
                "escalation_slope": escalation["slope"],
                "grooming_progression": grooming["progression"],
                "power_imbalance": power["imbalance_score"],
                "fear_density": fear["fear_density"],
                "dominance_density": dominance["dominance_density"],
                "age_gap_density": age_gap["density"],
                "gift_density": gift["density"],
                "withdrawal_ratio": withdrawal["silence_ratio"],
            },
        }

    # ─── Session persistence ──────────────────────────────────────────────

    def save_sessions(self, filepath: str = "sessions_data.json"):
        """Serialize sessions to JSON for persistence (no raw text — privacy)."""
        serializable = {}
        for contact_id, messages in self.sessions.items():
            # Store compressed version — behavioral metadata only, no raw text
            serializable[contact_id] = {
                "message_count": len(messages),
                "behavioral_summary": self._compress_messages(messages),
                "last_updated": datetime.now().isoformat(),
            }

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)
        print(f"   💾 Sessions saved: {len(serializable)} contacts")

    def load_sessions(self, filepath: str = "sessions_data.json"):
        """Load previously saved sessions."""
        if not os.path.exists(filepath):
            print("   ⚠️ No saved sessions found")
            return

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        loaded = 0
        for contact_id, session_data in data.items():
            if "messages" in session_data:
                self.sessions[contact_id] = session_data["messages"]
                loaded += 1

        print(f"   📂 Loaded {loaded} saved sessions")

    def _compress_messages(self, messages: list) -> list:
        """Compress messages to behavioral vectors — NO raw text stored."""
        compressed = []
        for msg in messages:
            compressed.append({
                "sender": msg.get("sender", "unknown"),
                "toxicity_score": msg.get("toxicity_score", 0),
                "intent": msg.get("intent", "unknown"),
                "text_length": len(msg.get("text", "")),
                "timestamp": msg.get("timestamp"),
            })
        return compressed

    def export_behavioral_vector(self, contact_id: str) -> dict:
        """
        Return compressed behavioral summary — no raw message text.
        This is what the privacy audit trail shows the user.
        """
        history = self.sessions.get(contact_id)
        if not history:
            return {"contact_id": contact_id, "status": "no_data"}

        analysis = self.analyze_contact(contact_id)

        # Build privacy-safe export (no raw text)
        return {
            "contact_id": contact_id,
            "contact_id_hash": hashlib.sha256(contact_id.encode()).hexdigest()[:16],
            "total_messages_analyzed": len(history),
            "analysis_timestamp": datetime.now().isoformat(),
            "risk_assessment": {
                "level": analysis["behavioral_risk_score"]["level"],
                "score": analysis["behavioral_risk_score"]["score"],
                "components": analysis["behavioral_risk_score"]["components"],
            },
            "detected_patterns": {
                "escalation_trend": analysis["escalation"]["trend"],
                "grooming_detected": analysis["grooming_analysis"]["detected"],
                "grooming_phase": analysis["grooming_analysis"]["current_phase"] if analysis["grooming_analysis"]["detected"] else None,
                "fear_detected": analysis["fear_analysis"]["fear_detected"],
                "dominance_detected": analysis["dominance_analysis"]["dominance_detected"],
                "age_gap_detected": analysis["age_gap_analysis"]["age_gap_detected"],
                "gift_offering_detected": analysis["gift_offering_analysis"]["gift_detected"],
                "withdrawal_detected": analysis["withdrawal_analysis"]["withdrawal_detected"],
            },
            "privacy_note": "No raw message text is stored. Only behavioral patterns and risk scores are retained.",
        }

    def delete_contact_data(self, contact_id: str) -> dict:
        """Delete all behavioral data for a contact."""
        if contact_id in self.sessions:
            count = len(self.sessions[contact_id])
            del self.sessions[contact_id]
            return {"deleted": True, "messages_removed": count}
        return {"deleted": False, "reason": "Contact not found"}

    def get_all_contacts(self) -> list:
        """Get list of all tracked contacts (hashed IDs for privacy)."""
        return [
            {
                "contact_id": cid,
                "contact_id_hash": hashlib.sha256(cid.encode()).hexdigest()[:16],
                "message_count": len(msgs),
                "risk_level": self._compute_behavioral_risk(
                    msgs, msgs[-self.window_size:]
                )["level"] if msgs else "LOW",
            }
            for cid, msgs in self.sessions.items()
        ]

    def _empty_analysis(self) -> dict:
        return {
            "total_messages": 0,
            "window_size": 0,
            "escalation": {"slope": 0, "trend": "stable", "avg_toxicity": 0},
            "grooming_analysis": {"detected": False, "current_phase": "none"},
            "power_dynamics": {"imbalance_score": 0},
            "frequency_analysis": {"anomaly": False},
            "fear_analysis": {"fear_detected": False},
            "dominance_analysis": {"dominance_detected": False},
            "age_gap_analysis": {"age_gap_detected": False, "signal_count": 0, "density": 0},
            "gift_offering_analysis": {"gift_detected": False, "gift_count": 0, "density": 0},
            "withdrawal_analysis": {"withdrawal_detected": False, "silence_ratio": 0},
            "behavioral_risk_score": {"score": 0, "level": "LOW"},
        }


# ─── Standalone test ───────────────────────────────────────────────────────
if __name__ == "__main__":
    engine = BehaviorEngine()

    # Simulate a grooming conversation with new features
    test_messages = [
        {"text": "Hey! You seem really cool 😊", "sender": "stranger", "timestamp": "2024-01-01T10:00:00", "toxicity_score": 0.05, "intent": "benign"},
        {"text": "Thanks! That's so nice", "sender": "user", "timestamp": "2024-01-01T10:05:00", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "You're so mature for your age", "sender": "stranger", "timestamp": "2024-01-01T10:10:00", "toxicity_score": 0.1, "intent": "grooming"},
        {"text": "How old are you btw? Age is just a number right", "sender": "stranger", "timestamp": "2024-01-01T10:15:00", "toxicity_score": 0.15, "intent": "grooming"},
        {"text": "I'm 14", "sender": "user", "timestamp": "2024-01-01T10:16:00", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "You can trust me, I'm not like others", "sender": "stranger", "timestamp": "2024-01-02T14:00:00", "toxicity_score": 0.2, "intent": "grooming"},
        {"text": "I got you a gift! What's your address?", "sender": "stranger", "timestamp": "2024-01-02T14:10:00", "toxicity_score": 0.3, "intent": "grooming"},
        {"text": "Don't tell your parents about our chats", "sender": "stranger", "timestamp": "2024-01-02T14:30:00", "toxicity_score": 0.4, "intent": "grooming"},
        {"text": "Ok I won't tell them", "sender": "user", "timestamp": "2024-01-02T14:35:00", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "Your friends don't really care about you, I do", "sender": "stranger", "timestamp": "2024-01-03T09:00:00", "toxicity_score": 0.5, "intent": "grooming"},
        {"text": "Let's move to snap, more private there", "sender": "stranger", "timestamp": "2024-01-03T09:10:00", "toxicity_score": 0.4, "intent": "grooming"},
        {"text": "Have you ever had a boyfriend?", "sender": "stranger", "timestamp": "2024-01-04T20:00:00", "toxicity_score": 0.5, "intent": "grooming"},
        {"text": "I think about you all the time 😏", "sender": "stranger", "timestamp": "2024-01-04T20:15:00", "toxicity_score": 0.6, "intent": "grooming"},
        {"text": "ok", "sender": "user", "timestamp": "2024-01-04T20:20:00", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "Can you send me a picture? Just for me", "sender": "stranger", "timestamp": "2024-01-05T21:00:00", "toxicity_score": 0.8, "intent": "grooming"},
        {"text": "...", "sender": "user", "timestamp": "2024-01-05T21:30:00", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "If you really trust me you'd show me", "sender": "stranger", "timestamp": "2024-01-05T21:10:00", "toxicity_score": 0.85, "intent": "grooming"},
    ]

    # Add messages to session
    for msg in test_messages:
        engine.add_message("contact_001", msg)

    result = engine.analyze_contact("contact_001")

    print("=" * 60)
    print("SAFETALK.AI — BEHAVIORAL ANALYSIS REPORT (v2)")
    print("=" * 60)
    print(f"\n📊 Total Messages: {result['total_messages']}")
    print(f"📈 Escalation Trend: {result['escalation']['trend']} (slope: {result['escalation']['slope']})")
    print(f"📈 Avg Toxicity: {result['escalation']['avg_toxicity']}")
    print(f"📈 Max Toxicity: {result['escalation']['max_toxicity']}")

    grooming = result['grooming_analysis']
    print(f"\n🎭 Grooming Detected: {grooming['detected']}")
    if grooming['detected']:
        print(f"   Phase: {grooming['current_phase']}")
        print(f"   Progression: {grooming['progression'] * 100:.0f}%")
        print(f"   Indicators: {grooming['phase_scores']}")

    power = result['power_dynamics']
    print(f"\n⚖️  Power Imbalance: {power['imbalance_score']}")
    print(f"   Dominant: {power['dominant_sender']}")

    age = result['age_gap_analysis']
    print(f"\n👥 Age Gap Signals: {age['age_gap_detected']} ({age['signal_count']} signals)")

    gift = result['gift_offering_analysis']
    print(f"🎁 Gift Offering: {gift['gift_detected']} ({gift['gift_count']} instances)")

    withdrawal = result['withdrawal_analysis']
    print(f"🤐 Withdrawal: {withdrawal['withdrawal_detected']} (silence ratio: {withdrawal['silence_ratio']})")

    risk = result['behavioral_risk_score']
    emoji = {"LOW": "🟢", "MODERATE": "🟡", "HIGH": "🔴"}[risk['level']]
    print(f"\n{emoji} RISK LEVEL: {risk['level']} ({risk['score']})")
    print(f"   Components: {risk['components']}")

    # Test behavioral vector export
    print(f"\n📋 Behavioral Vector Export:")
    vector = engine.export_behavioral_vector("contact_001")
    print(json.dumps(vector, indent=2, default=str)[:800])
