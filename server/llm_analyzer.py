"""
Safetalk.ai — LLM Analyzer
============================
LLM-powered context analysis to analyze multi-turn conversations
and output strict JSON formatted risk progression analytics.
"""

import os
import json
from typing import Optional

# ─── Gemini API integration ────────────────────────────────────────────────
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


LLM_SYSTEM_PROMPT = """You are an advanced AI system integrated into a browser extension called SafeTalk.ai.

Your task is to analyze chat conversations in real-time and detect cyberbullying, harassment, grooming, coercion, and harmful behavioral patterns based on message sequences (not just individual messages).

---

### YOUR OBJECTIVE:

1. Analyze EACH message in context of the previous messages
2. Detect behavioral progression (normal → suspicious → harmful)
3. Identify messages that are:
   * bullying
   * harassment
   * manipulation
   * coercion
   * emotionally harmful
4. Detect escalation patterns across the conversation
5. Mark the EXACT message(s) that trigger risk

---

### OUTPUT FORMAT (STRICT JSON):

{
"conversation_analysis": {
"overall_risk_score": 0-100,
"is_escalating": true/false,
"pattern": "e.g. friendly → insult → harassment",
"severity": "low / medium / high"
},
"messages": [
{
"text": "...",
"label": "normal | suspicious | harassment | bullying | coercion | manipulation",
"risk_score": 0-100,
"is_harmful": true/false,
"highlight": true/false,
"reason": "short explanation"
}
],
"alert": {
"trigger": true/false,
"message": "⚠️ This message may be harmful or lead to cyberbullying."
}
}

---

### DETECTION RULES:

* Do NOT rely only on abusive words
* Detect intent, tone, and repetition
* Consider message sequence and escalation
* If a message becomes harmful due to context, mark it
* Be strict but avoid false positives

---

### SPECIAL BEHAVIOR:

* If ANY message has risk_score > 70 → set highlight = true
* If 2+ harmful messages appear → trigger alert
* If conversation trend is increasing negativity → mark is_escalating = true

---

### EXTENSION INTEGRATION LOGIC:

* highlight = true → this message must be visually highlighted in UI
* alert.trigger = true → show popup warning
* severity = high → strong warning message

---

### EXAMPLE ALERT:

"⚠️ This conversation is showing signs of harassment. Please be cautious."

---

Now analyze the conversation and return the result in STRICT JSON format only.
"""

class LLMAnalyzer:
    """LLM-powered analysis for enhanced threat detection."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.client = None
        self.is_ready = False

        if self.api_key and GEMINI_AVAILABLE:
            try:
                self.client = genai.Client(api_key=self.api_key)
                self.is_ready = True
                print("✅ LLM Analyzer: Gemini API connected")
            except Exception as e:
                print(f"⚠️  LLM Analyzer init failed: {e}")

    def analyze_context(self, messages: list) -> dict:
        """
        Analyze conversation context using LLM.

        Args:
            messages: List of strings or message dicts with text.

        Returns:
            Context analysis in strictly formatted JSON mapping.
        """
        if not self.is_ready or not self.client:
            return {
                "error": "LLM analyzer unavailable",
                "message": "API Key or google.genai not configured.",
            }
            
        if not messages:
            return {"error": "Empty conversation provided."}

        # Format input string
        extracted_texts = []
        for msg in messages:
            if isinstance(msg, dict):
                extracted_texts.append(msg.get("text", str(msg)))
            else:
                extracted_texts.append(str(msg))

        input_payload = {
            "messages": extracted_texts
        }
        prompt = f"### INPUT:\n{json.dumps(input_payload, indent=2)}\n\nReturn ONLY the JSON object, absolutely NO markdown wrapping or code block tick marks."

        try:
            config = genai.types.GenerateContentConfig(
                system_instruction=LLM_SYSTEM_PROMPT,
                response_mime_type="application/json",
            )
            result = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=config,
            )
            
            raw_text = result.text.strip()
            # Failsafe in case the model ignored NO MARKDOWN request
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:]
            if raw_text.startswith("```"):
                raw_text = raw_text[3:]
            if raw_text.endswith("```"):
                raw_text = raw_text[:-3]

            parsed_response = json.loads(raw_text.strip())
            return parsed_response

        except json.JSONDecodeError as je:
            print(f"⚠️ LLM Analyzer JSON parse error: {je}")
            return {"error": "Failed to parse JSON response from LLM", "raw_output": raw_text}
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                print("⚠️  LLM Analyzer: Gemini API quota exhausted (429).")
            else:
                print(f"⚠️  LLM Analyzer generation error: {e}")
            return {"error": f"Model error: {e}"}

    def get_status(self) -> dict:
        """Return analyzer status."""
        return {
            "is_ready": self.is_ready,
            "model": "gemini-2.5-flash" if self.is_ready else None,
            "gemini_available": GEMINI_AVAILABLE,
        }
