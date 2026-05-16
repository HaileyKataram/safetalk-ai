"""
Safetalk.ai — User Feedback Handler
=====================================
Manages the continuous feedback loop for model improvement:
  - Stores labeled misclassification examples (separate file)
  - Never mixed with base training dataset without explicit review
  - No raw conversation storage — only the flagged message
  - Supports export for periodic model retraining

Schema per entry:
  {text, predicted_intent, correct_intent, timestamp, contact_id_hash, confidence}
"""

import os
import json
import hashlib
from datetime import datetime
from typing import Optional


class FeedbackHandler:
    """Handles user feedback for model improvement."""

    def __init__(self, feedback_dir: str = "feedback"):
        self.feedback_dir = feedback_dir
        self.feedback_file = os.path.join(feedback_dir, "user_feedback.json")
        self.feedback_log = []

        os.makedirs(feedback_dir, exist_ok=True)
        self._load_feedback()

    def _load_feedback(self):
        """Load existing feedback from disk."""
        if os.path.exists(self.feedback_file):
            try:
                with open(self.feedback_file, "r", encoding="utf-8") as f:
                    self.feedback_log = json.load(f)
                print(f"   📋 Loaded {len(self.feedback_log)} feedback entries")
            except (json.JSONDecodeError, IOError):
                self.feedback_log = []
        else:
            self.feedback_log = []

    def _save_feedback(self):
        """Persist feedback to disk."""
        with open(self.feedback_file, "w", encoding="utf-8") as f:
            json.dump(self.feedback_log, f, indent=2, ensure_ascii=False)

    def submit_feedback(self, text: str, predicted_intent: str,
                        correct_intent: str, confidence: float = 0.0,
                        contact_id: Optional[str] = None,
                        risk_level: Optional[str] = None,
                        feedback_type: str = "misclassification",
                        user_comment: Optional[str] = None) -> dict:
        """
        Submit user feedback for a misclassified or incorrectly scored message.

        Args:
            text: The message text that was misclassified
            predicted_intent: What the model predicted
            correct_intent: What the user says it should be
            confidence: Model's confidence score
            contact_id: Contact identifier (will be hashed for privacy)
            risk_level: The risk level that was assigned
            feedback_type: "misclassification" | "false_positive" | "false_negative"
            user_comment: Optional user explanation

        Returns:
            Confirmation with feedback ID
        """
        # Validate correct_intent
        valid_intents = [
            "benign", "bullying", "grooming", "coercion",
            "sextortion", "ambiguous",
        ]
        if correct_intent not in valid_intents:
            return {
                "status": "error",
                "message": f"Invalid intent. Must be one of: {valid_intents}",
            }

        # Hash contact_id for privacy
        contact_hash = None
        if contact_id:
            contact_hash = hashlib.sha256(
                contact_id.encode("utf-8")
            ).hexdigest()[:16]

        # Create feedback entry
        entry = {
            "feedback_id": f"fb_{len(self.feedback_log):06d}",
            "timestamp": datetime.now().isoformat(),
            "text": text[:500],  # Limit text length for privacy
            "predicted_intent": predicted_intent,
            "correct_intent": correct_intent,
            "confidence": round(confidence, 4),
            "risk_level": risk_level,
            "contact_id_hash": contact_hash,
            "feedback_type": feedback_type,
            "user_comment": user_comment[:200] if user_comment else None,
            "reviewed": False,  # Flag for human review before retraining
        }

        self.feedback_log.append(entry)
        self._save_feedback()

        return {
            "status": "ok",
            "feedback_id": entry["feedback_id"],
            "message": "Thank you for your feedback. It helps improve Safetalk.ai for everyone.",
            "total_feedback": len(self.feedback_log),
        }

    def get_feedback_stats(self) -> dict:
        """Get summary statistics of collected feedback."""
        if not self.feedback_log:
            return {
                "total": 0,
                "reviewed": 0,
                "unreviewed": 0,
                "by_type": {},
                "by_correct_intent": {},
            }

        by_type = {}
        by_intent = {}
        reviewed = 0

        for entry in self.feedback_log:
            fb_type = entry.get("feedback_type", "unknown")
            by_type[fb_type] = by_type.get(fb_type, 0) + 1

            correct = entry.get("correct_intent", "unknown")
            by_intent[correct] = by_intent.get(correct, 0) + 1

            if entry.get("reviewed"):
                reviewed += 1

        return {
            "total": len(self.feedback_log),
            "reviewed": reviewed,
            "unreviewed": len(self.feedback_log) - reviewed,
            "by_type": by_type,
            "by_correct_intent": by_intent,
        }

    def export_for_retraining(self, only_reviewed: bool = True) -> list:
        """
        Export feedback entries formatted for NLP retraining.
        Returns list of {text, intent, toxicity_score} dicts.
        """
        entries = []
        for entry in self.feedback_log:
            if only_reviewed and not entry.get("reviewed"):
                continue

            # Map intent to approximate toxicity score
            toxicity_map = {
                "benign": 0.05,
                "bullying": 0.7,
                "grooming": 0.6,
                "coercion": 0.85,
                "sextortion": 0.9,
                "ambiguous": 0.35,
            }

            entries.append({
                "text": entry["text"],
                "intent": entry["correct_intent"],
                "toxicity_score": toxicity_map.get(
                    entry["correct_intent"], 0.5
                ),
            })

        return entries

    def mark_reviewed(self, feedback_ids: list) -> dict:
        """Mark feedback entries as reviewed (approved for retraining)."""
        marked = 0
        for entry in self.feedback_log:
            if entry["feedback_id"] in feedback_ids:
                entry["reviewed"] = True
                marked += 1

        if marked > 0:
            self._save_feedback()

        return {"marked": marked, "total": len(feedback_ids)}

    def delete_all(self) -> dict:
        """Delete all feedback data."""
        count = len(self.feedback_log)
        self.feedback_log = []
        self._save_feedback()
        return {"deleted": count}

    def get_recent(self, count: int = 20) -> list:
        """Get most recent feedback entries."""
        return self.feedback_log[-count:]
