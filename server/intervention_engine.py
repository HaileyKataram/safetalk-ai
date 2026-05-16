"""
Safetalk.ai — Intervention Engine
====================================
⚠️  STATUS: UNUSED PLACEHOLDER — Do not import or instantiate yet.
    This module is reserved for future intervention logic.
    Currently, intervention decisions are handled by the extension's content.js.

Future features:
  - Soft nudge overlays for MODERATE risk
  - Alert panels for HIGH risk
  - Trusted contact escalation
  - Cool-down period management
  - Safe exit button logic
"""


class InterventionEngine:
    """Manages intervention responses based on risk assessment."""

    # Intervention types per risk tier
    INTERVENTIONS = {
        "LOW": {
            "action": "silent_monitor",
            "ui": None,
            "description": "Continue monitoring without user interruption.",
        },
        "MODERATE": {
            "action": "soft_nudge",
            "ui": "nudge_overlay",
            "description": "Show a gentle, non-intrusive nudge to the user.",
        },
        "HIGH": {
            "action": "alert_panel",
            "ui": "alert_panel",
            "description": "Show the full alert panel with counselor access.",
        },
    }

    def __init__(self):
        self.active_interventions = {}

    def get_intervention(self, risk_level: str, contact_id: str = None) -> dict:
        """
        Determine the appropriate intervention based on risk level.

        Args:
            risk_level: "LOW" | "MODERATE" | "HIGH"
            contact_id: Optional contact identifier

        Returns:
            Intervention configuration dict.
        """
        intervention = self.INTERVENTIONS.get(risk_level, self.INTERVENTIONS["LOW"])

        if contact_id:
            self.active_interventions[contact_id] = intervention

        return {
            **intervention,
            "contact_id": contact_id,
            "risk_level": risk_level,
        }

    def dismiss_intervention(self, contact_id: str) -> dict:
        """Dismiss an active intervention for a contact."""
        if contact_id in self.active_interventions:
            del self.active_interventions[contact_id]
            return {"status": "dismissed", "contact_id": contact_id}
        return {"status": "not_found", "contact_id": contact_id}

    def get_active_interventions(self) -> list:
        """Get all currently active interventions."""
        return [
            {"contact_id": cid, **intervention}
            for cid, intervention in self.active_interventions.items()
        ]
