"""
Safetalk.ai — Ensemble Engine (v2)
======================================
Fuses predictions from NLPEngine (LR) and LSTMModel (PyTorch).
Handles exact mapping to the 7.3 Label Schema.
Includes Continuous Learning Awareness by logging outputs that
can be queried by the feedback loop.
"""

import json
import os
from typing import Dict, List
import logging

from server.nlp_engine import NLPEngine
from models.lstm_model import LSTMModel

logger = logging.getLogger("safetalk.ensemble")

class EnsembleEngine:
    def __init__(self, model_dir=None):
        self.nlp_engine = NLPEngine(model_dir=model_dir)
        self.lstm_model = LSTMModel(model_dir=model_dir)
        self.is_loaded = False
        
        # Logging for continuous learning feedback loop
        self.log_path = os.path.join(model_dir if model_dir else "models", "prediction_logs.jsonl")

    def load_models(self):
        """Load both LR and LSTM models."""
        print("🧠 Loading NLP Engine (LR)...")
        self.nlp_engine.load_models()
        
        print("🧠 Loading LSTM Engine...")
        lstm_success = self.lstm_model.load()
        if not lstm_success:
            print("⚠️ LSTM failed to load. Ensemble will fallback to LR ONLY.")
            
        self.is_loaded = self.nlp_engine.is_loaded
        return self.is_loaded

    def predict(self, text: str, relationship_context: str = "unknown", target_audience: str = "general") -> dict:
        """
        Runs both models, fuses probabilities (50/50), and formats output
        to EXACTLY match the 7.3 Label Schema.
        """
        if not self.is_loaded:
            return {"error": "Models not loaded"}

        # 1. Run LR model (always runs)
        lr_result = self.nlp_engine.predict(text, relationship_context)
        
        # 2. Run LSTM model
        lstm_result = None
        if self.lstm_model.is_loaded:
            lstm_result = self.lstm_model.predict_text(text)

        # 3. Fuse Probabilities (50/50 if both exist)
        fused_probs = {}
        if lstm_result and "probabilities" in lstm_result and not "error" in lstm_result:
            all_classes = set(lr_result.get("probabilities", {}).keys()) | set(lstm_result.get("probabilities", {}).keys())
            for cls in all_classes:
                lr_p = lr_result.get("probabilities", {}).get(cls, 0.0)
                lstm_p = lstm_result.get("probabilities", {}).get(cls, 0.0)
                fused_probs[cls] = (lr_p + lstm_p) / 2.0
        else:
            fused_probs = lr_result.get("probabilities", {}).copy()

        # 4. Determine final intent from fused probabilities
        # Resolve 'intent_category' per 7.3 Schema
        SCHEMA_INTENTS = {"grooming", "bullying", "coercion", "sextortion", "benign", "ambiguous"}
        
        if fused_probs:
            best_intent = max(fused_probs, key=fused_probs.get)
            intent = best_intent if best_intent in SCHEMA_INTENTS else "ambiguous"
        else:
            intent = lr_result.get("intent", "benign")

        # Fallback to ambiguity if confidence is too low
        if fused_probs and fused_probs.get(intent, 0) < 0.35 and max(fused_probs.values()) < 0.35:
            intent = "ambiguous"

        # Re-compute toxicity based on fused harmful classes
        harmful_classes = {"bullying", "grooming", "coercion", "sextortion"}
        toxicity_score = sum(fused_probs.get(c, 0.0) for c in harmful_classes)

        # 5. Extract obfuscation_type per 7.3 Schema
        # "leet | emoji | slang | multilingual | none"
        raw_obf_types = lr_result.get("obfuscation", {}).get("types", [])
        is_multilingual = lr_result.get("multilingual_detected", False)
        
        obfuscation_type = "none"
        if is_multilingual:
            obfuscation_type = "multilingual"
        elif "leet" in raw_obf_types:
            obfuscation_type = "leet"
        elif "emoji" in raw_obf_types:
            obfuscation_type = "emoji"
        elif "slang" in raw_obf_types:
            obfuscation_type = "slang"
        elif raw_obf_types:
            obfuscation_type = raw_obf_types[0] # fallback

        # Construct final ensemble result
        result = {
            # 7.3 Strict Schema Fields mapped initially
            "intent_category": intent,
            "obfuscation_type": obfuscation_type,
            
            # Legacy fields for compatibility
            "intent": intent,
            
            # Engine extra details
            "toxicity_score": round(toxicity_score, 4),
            "confidence": round(max(fused_probs.values()) if fused_probs else 0.0, 4),
            "fused_probabilities": fused_probs,
            "lr_intent": lr_result.get("intent"),
            "lstm_intent": lstm_result.get("intent") if lstm_result else None,
            
            # Subsystems (passed through)
            "obfuscation": lr_result.get("obfuscation"),
            "context_adjustments": lr_result.get("context_adjustments", []),
        }
        
        # Continuous Learning Awareness
        # Log prediction to loop back later on /api/feedback
        self._log_prediction(text, result)

        return result

    def _log_prediction(self, text: str, result: dict):
        """Append to JSONL for continuous learning loop."""
        try:
            log_entry = {
                "text": text,
                "intent_category": result["intent_category"],
                "obfuscation_type": result["obfuscation_type"],
                "toxicity_score": result["toxicity_score"],
                "lstm_active": result["lstm_intent"] is not None
            }
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception as e:
            logger.warning(f"Failed to log prediction for continuous learning: {e}")

    def get_model_info(self) -> dict:
        """Returns metadata about loaded models in the ensemble."""
        if not self.is_loaded:
            return {"status": "not loaded"}
        
        info = self.nlp_engine.get_model_info() if self.nlp_engine.is_loaded else {"status": "fallback"}
        info["lstm_loaded"] = self.lstm_model.is_loaded
        return info
