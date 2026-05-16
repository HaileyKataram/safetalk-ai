"""
Safetalk.ai — Risk Fusion Engine (v2)
=======================================
Combines NLP toxicity + behavioral analysis + vulnerability index
into a final 3-tier risk score: LOW / MODERATE / HIGH

Formula: NLP Toxicity (50%) + Behavioral Flow (30%) + Vulnerability Index (20%)

Enhanced with:
  - Age gap signal boosting
  - Gift offering signal boosting
  - Withdrawal/silence signal boosting
  - Sextortion-specific risk escalation
"""


class RiskEngine:
    """Weighted risk fusion engine."""

    # Weights
    NLP_WEIGHT = 0.50
    BEHAVIOR_WEIGHT = 0.30
    VULNERABILITY_WEIGHT = 0.20

    # Thresholds
    HIGH_THRESHOLD = 0.65
    MODERATE_THRESHOLD = 0.35

    def compute_risk(self, nlp_result: dict, behavior_result: dict,
                     vulnerability_index: float = 0.5) -> dict:
        """
        Fuse NLP + Behavioral + Vulnerability scores into final risk.

        Args:
            nlp_result: Output from NLPEngine.predict()
            behavior_result: Output from BehaviorEngine.analyze_contact()
            vulnerability_index: 0-1, higher = more vulnerable user profile
                (e.g., child account, new online user, etc.)

        Returns:
            Comprehensive risk assessment with tier, score, and explanation.
        """
        # Extract component scores
        nlp_toxicity = nlp_result.get("toxicity_score", 0)
        behavior_score = behavior_result.get("behavioral_risk_score", {}).get("score", 0)

        # Weighted fusion
        fused_score = (
            nlp_toxicity * self.NLP_WEIGHT +
            behavior_score * self.BEHAVIOR_WEIGHT +
            vulnerability_index * self.VULNERABILITY_WEIGHT
        )

        # Baseline safeguards (single severe message = automatic high risk)
        if nlp_toxicity >= 0.70:
            fused_score = max(fused_score, 0.75)  # Enforce HIGH
        elif nlp_toxicity >= 0.45:
            fused_score = max(fused_score, 0.40)  # Enforce MODERATE

        # ─── Signal boosting (NEW) ────────────────────────────────────
        intent = nlp_result.get("intent", "benign")

        # Sextortion detection boost — always escalate
        if intent == "sextortion":
            fused_score = max(fused_score, 0.75)

        # Age gap + grooming combination → amplify risk
        age_gap = behavior_result.get("age_gap_analysis", {})
        grooming = behavior_result.get("grooming_analysis", {})
        if age_gap.get("age_gap_detected") and grooming.get("detected"):
            fused_score = min(1.0, fused_score * 1.3)

        # Gift offering in grooming context → amplify
        gift = behavior_result.get("gift_offering_analysis", {})
        if gift.get("gift_detected") and grooming.get("detected"):
            fused_score = min(1.0, fused_score * 1.2)

        # Withdrawal + dominance → victim under control
        withdrawal = behavior_result.get("withdrawal_analysis", {})
        dominance = behavior_result.get("dominance_analysis", {})
        if withdrawal.get("withdrawal_detected") and dominance.get("dominance_detected"):
            fused_score = min(1.0, fused_score * 1.25)

        # Determine tier
        if fused_score >= self.HIGH_THRESHOLD:
            level = "HIGH"
            action = "alert_panel"
            color = "#EB5757"
            message = "This message may be unsafe or manipulative. Consider pausing or seeking support."
        elif fused_score >= self.MODERATE_THRESHOLD:
            level = "MODERATE"
            action = "soft_nudge"
            color = "#F2C94C"
            message = "This message may be crossing a boundary. You deserve respectful communication."
        else:
            level = "LOW"
            action = "silent_monitor"
            color = "#6FCF97"
            message = "That message may be a bit harsh. Stay aware."

        # Build category tag
        category_tags = [intent]
        if grooming.get("detected"):
            category_tags.append(f"grooming_phase:{grooming['current_phase']}")
        if age_gap.get("age_gap_detected"):
            category_tags.append("age_gap_signals")
        if gift.get("gift_detected"):
            category_tags.append("gift_offering")
        if withdrawal.get("withdrawal_detected"):
            category_tags.append("victim_withdrawal")

        # Build explanation
        explanation = self._build_explanation(nlp_result, behavior_result, fused_score, level)

        return {
            "risk_level": level,
            "risk_score": round(fused_score, 4),
            "action": action,
            "color": color,
            "message": message,
            "category_tags": category_tags,
            "components": {
                "nlp_toxicity": round(nlp_toxicity, 4),
                "behavioral_risk": round(behavior_score, 4),
                "vulnerability_index": round(vulnerability_index, 4),
            },
            "weights": {
                "nlp": self.NLP_WEIGHT,
                "behavior": self.BEHAVIOR_WEIGHT,
                "vulnerability": self.VULNERABILITY_WEIGHT,
            },
            "explanation": explanation,
        }

    def _build_explanation(self, nlp_result: dict, behavior_result: dict,
                           score: float, level: str) -> str:
        """Build human-readable explanation for 'Why am I seeing this?' panel."""
        parts = []

        # NLP findings
        intent = nlp_result.get("intent", "benign")
        toxicity = nlp_result.get("toxicity_score", 0)
        if intent != "benign":
            intent_labels = {
                "bullying": "bullying/harassment",
                "grooming": "potential grooming",
                "coercion": "coercion/control",
                "sextortion": "sextortion/image-based threats",
                "ambiguous": "potentially concerning (context uncertain)",
            }
            label = intent_labels.get(intent, intent)
            parts.append(f"The message content was classified as '{label}' with {toxicity:.0%} toxicity confidence.")

        if nlp_result.get("obfuscation", {}).get("detected"):
            types = ", ".join(nlp_result["obfuscation"]["types"])
            parts.append(f"Obfuscation was detected ({types}), which may indicate deliberate masking of harmful content.")

        if nlp_result.get("multilingual_detected"):
            parts.append("Potentially harmful multilingual content was detected.")

        # Behavioral findings
        escalation = behavior_result.get("escalation", {})
        if escalation.get("trend") == "escalating":
            parts.append(f"The tone of this conversation is escalating over time (slope: {escalation['slope']:.3f}).")

        grooming = behavior_result.get("grooming_analysis", {})
        if grooming.get("detected"):
            phase = grooming["current_phase"].replace("_", " ")
            parts.append(f"This conversation matches grooming indicators — currently in the '{phase}' phase ({grooming['progression']:.0%} progression).")

        power = behavior_result.get("power_dynamics", {})
        if power.get("imbalance_score", 0) > 0.3:
            parts.append(f"A power imbalance was detected between participants.")

        fear = behavior_result.get("fear_analysis", {})
        if fear.get("fear_detected"):
            parts.append(f"Fear or compliance language was detected ({fear['fear_count']} instances).")

        dominance = behavior_result.get("dominance_analysis", {})
        if dominance.get("dominance_detected"):
            parts.append(f"Dominance/control language patterns were detected ({dominance['dominance_count']} instances).")

        age_gap = behavior_result.get("age_gap_analysis", {})
        if age_gap.get("age_gap_detected"):
            parts.append(f"Language suggesting an age disparity was detected ({age_gap['signal_count']} signals).")

        gift = behavior_result.get("gift_offering_analysis", {})
        if gift.get("gift_detected"):
            parts.append(f"Gift or money offering language was detected ({gift['gift_count']} instances), which is a recognized grooming tactic.")

        withdrawal = behavior_result.get("withdrawal_analysis", {})
        if withdrawal.get("withdrawal_detected"):
            details = []
            if withdrawal.get("compliance_signal"):
                details.append("short/compliant responses")
            if withdrawal.get("silence_ratio", 0) > 0.5:
                details.append("reduced response rate")
            detail_str = f" ({', '.join(details)})" if details else ""
            parts.append(f"Withdrawal or silence patterns were detected{detail_str}, which may indicate fear or coercion.")

        if not parts:
            parts.append("Overall conversation metrics are within normal ranges.")

        return " ".join(parts)

    def compute_risk_simple(self, text: str, nlp_engine, behavior_engine=None,
                            contact_id: str = None) -> dict:
        """
        Simplified risk computation for a single message.
        Used for live message analysis.
        """
        nlp_result = nlp_engine.predict(text)

        if behavior_engine and contact_id:
            # Detect text patterns transiently, store only flags
            text_flags = behavior_engine.detect_text_patterns(text)
            behavior_engine.add_message(contact_id, {
                "sender": "other",
                "toxicity_score": nlp_result["toxicity_score"],
                "intent": nlp_result["intent"],
                "text_length": len(text),
                **text_flags,
            })
            behavior_result = behavior_engine.analyze_contact(contact_id)
        else:
            behavior_result = {
                "behavioral_risk_score": {"score": 0, "level": "LOW"},
                "escalation": {"trend": "stable", "slope": 0},
                "grooming_analysis": {"detected": False},
                "power_dynamics": {"imbalance_score": 0},
                "fear_analysis": {"fear_detected": False},
                "dominance_analysis": {"dominance_detected": False},
                "age_gap_analysis": {"age_gap_detected": False, "signal_count": 0},
                "gift_offering_analysis": {"gift_detected": False, "gift_count": 0},
                "withdrawal_analysis": {"withdrawal_detected": False, "silence_ratio": 0},
            }

        return self.compute_risk(nlp_result, behavior_result)
