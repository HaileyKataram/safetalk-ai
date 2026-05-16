"""
Safetalk.ai — API Server (v2)
==============================
Lightweight API server using Python http.server.

Routes:
  POST /api/analyze         — Analyze a single message (live analysis)
  POST /api/analyze_chat    — Analyze full chat history (past chat report)
  POST /api/analyze_batch   — Analyze multiple messages
  POST /api/counselor       — Get AI counselor response
  POST /api/feedback        — Submit misclassification feedback
  GET  /api/privacy/audit   — See what behavioral data is stored
  POST /api/privacy/delete  — Delete behavioral data for a contact
  GET  /api/session/export  — Export session data (user-auditable)
  GET  /api/health          — Health check
  GET  /api/status          — Model & engine status

CORS enabled for browser extension communication.
"""

import json
import sys
import os
import time
import mimetypes
import traceback
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import urlparse, parse_qs

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_ROOT, '.env'))
except ImportError:
    pass  # python-dotenv not installed, rely on system env vars

from server.ensemble_engine import EnsembleEngine
from server.behavior_engine import BehaviorEngine
from server.risk_engine import RiskEngine
from server.counselor import AICounselor
from server.feedback_handler import FeedbackHandler
from server.llm_analyzer import LLMAnalyzer

# Maximum request body size (1MB)
MAX_BODY_SIZE = 1024 * 1024


class SafetalkHandler(BaseHTTPRequestHandler):
    """HTTP request handler for Safetalk API."""

    # Shared engines (initialized once)
    nlp_engine = None
    behavior_engine = None
    risk_engine = None
    counselor = None
    feedback_handler = None
    llm_analyzer = None
    _start_time = None
    _metrics = {
        'total_messages_analyzed': 0,
        'risks_flagged': 0,
        'counselor_sessions': 0,
    }

    @classmethod
    def initialize_engines(cls):
        """Load models and initialize all engines."""
        print("\n🚀 Initializing Safetalk.ai engines...")
        cls._start_time = time.time()

        cls.nlp_engine = EnsembleEngine()
        try:
            cls.nlp_engine.load_models()
        except Exception as e:
            print(f"❌ Failed to load NLP models: {e}")
            cls.nlp_engine.is_loaded = False

        if not cls.nlp_engine.is_loaded:
            print("⚠️  Models not loaded. Running in fallback mode (run training first).")
            print("   To train: python -m training.train")

        cls.behavior_engine = BehaviorEngine(window_size=20)
        cls.risk_engine = RiskEngine()
        cls.counselor = AICounselor(api_key=os.environ.get("GEMINI_API_KEY"))
        cls.llm_analyzer = LLMAnalyzer(api_key=os.environ.get("GEMINI_API_KEY"))
        cls.feedback_handler = FeedbackHandler()

        print("✅ All engines initialized!")

    def do_OPTIONS(self):
        """Handle CORS preflight requests."""
        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self):
        """Handle GET requests."""
        path = urlparse(self.path).path
        query = parse_qs(urlparse(self.path).query)

        if path == "/api/health":
            self._send_json({
                "status": "ok",
                "message": "Safetalk.ai API is running",
                "uptime_seconds": round(time.time() - self._start_time, 1) if self._start_time else 0,
            })

        elif path == "/api/status":
            metrics = dict(SafetalkHandler._metrics)
            metrics['threads_tracked'] = len(self.behavior_engine.sessions) if self.behavior_engine else 0
            self._send_json({
                "model_loaded": self.nlp_engine.is_loaded if self.nlp_engine else False,
                "model_info": self.nlp_engine.get_model_info() if self.nlp_engine else {},
                "sessions_active": len(self.behavior_engine.sessions) if self.behavior_engine else 0,
                "counselor_status": self.counselor.get_status() if self.counselor else {},
                "feedback_stats": self.feedback_handler.get_feedback_stats() if self.feedback_handler else {},
                "metrics": metrics,
            })

        elif path == "/api/privacy/audit":
            self._handle_privacy_audit(query)

        elif path == "/api/session/export":
            self._handle_session_export(query)

        elif path == "/api/session/latest":
            self._handle_session_latest(query)

        elif path == "/api/contacts":
            self._handle_contacts_list()

        elif path.startswith("/api/"):
            self._send_json({"error": "API route not found"}, 404)

        else:
            self._serve_static_file(path)

    def do_POST(self):
        """Handle POST requests."""
        path = urlparse(self.path).path

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length > MAX_BODY_SIZE:
                self._send_json({"error": "Request body too large"}, 413)
                return
            body = self.rfile.read(content_length)
            data = json.loads(body) if body else {}
        except (json.JSONDecodeError, ValueError):
            self._send_json({"error": "Invalid JSON"}, 400)
            return

        try:
            if path == "/api/analyze":
                self._handle_analyze(data)
            elif path == "/api/analyze_chat":
                self._handle_analyze_chat(data)
            elif path == "/api/analyze_batch":
                self._handle_analyze_batch(data)
            elif path == "/api/analyze_sequence":
                self._handle_analyze_sequence(data)
            elif path == "/api/counselor":
                self._handle_counselor(data)
            elif path == "/api/feedback":
                self._handle_feedback(data)
            elif path == "/api/privacy/delete":
                self._handle_privacy_delete(data)
            else:
                self._send_json({"error": "Not found"}, 404)
        except Exception as e:
            print(f"❌ Unhandled error on {path}: {e}")
            traceback.print_exc()
            self._send_json({
                "error": "Internal server error",
                "details": str(e),
            }, 500)

    # ─── Analyze single message ───────────────────────────────────────────

    def _handle_analyze(self, data: dict):
        """
        Analyze a single message (live analysis).
        Request: {"text": "...", "contact_id": "...", "sender": "other", "relationship_context": "stranger"}
        """
        text = data.get("text", "")
        if not text:
            self._send_json({"error": "Missing 'text' field"}, 400)
            return
        if len(text) > 5000:
            self._send_json({"error": "Text exceeds 5000 character limit"}, 400)
            return

        if not self.nlp_engine or not self.nlp_engine.is_loaded:
            self._send_json({"error": "NLP engine not loaded. Train models first."}, 503)
            return

        contact_id = data.get("contact_id", "default")
        sender = data.get("sender", "other")
        relationship_context = data.get("relationship_context", "unknown")

        # NLP analysis with relationship context
        nlp_result = self.nlp_engine.predict(text, relationship_context=relationship_context)

        # Add to behavior session — transient text approach:
        # Run text-pattern detection now, store only derived flags (no raw text).
        text_pattern_flags = self.behavior_engine.detect_text_patterns(text)
        self.behavior_engine.add_message(contact_id, {
            "sender": sender,
            "toxicity_score": nlp_result["toxicity_score"],
            "intent": nlp_result["intent"],
            "text_length": len(text),
            "timestamp": data.get("timestamp"),
            "obfuscation_detected": nlp_result.get("obfuscation", {}).get("detected", False),
            **text_pattern_flags,
        })

        # Behavioral analysis
        behavior_result = self.behavior_engine.analyze_contact(contact_id)

        # Risk fusion
        vulnerability = data.get("vulnerability_index", 0.5)
        risk_result = self.risk_engine.compute_risk(nlp_result, behavior_result, vulnerability)

        schema_labels = {
            "intent_category": nlp_result["intent_category"],
            "obfuscation_type": nlp_result["obfuscation_type"],
            "conversation_day": behavior_result.get("conversation_day", 1),
            "risk_level": risk_result.get("risk_level", "LOW").lower(),
            "relationship_context": relationship_context
        }

        response = {
            "schema_labels": schema_labels,
            "nlp": nlp_result,
            "behavior": {
                "escalation": behavior_result["escalation"],
                "grooming": behavior_result["grooming_analysis"],
                "power_dynamics": behavior_result["power_dynamics"],
                "fear": behavior_result["fear_analysis"],
                "dominance": behavior_result["dominance_analysis"],
                "age_gap": behavior_result.get("age_gap_analysis", {}),
                "gift_offering": behavior_result.get("gift_offering_analysis", {}),
                "withdrawal": behavior_result.get("withdrawal_analysis", {}),
                "behavioral_score": behavior_result["behavioral_risk_score"],
            },
            "risk": risk_result,
        }

        # Track metrics
        SafetalkHandler._metrics['total_messages_analyzed'] += 1
        if risk_result.get('risk_level') in ('MODERATE', 'HIGH'):
            SafetalkHandler._metrics['risks_flagged'] += 1

        self._send_json(response)

    # ─── Analyze full chat history ────────────────────────────────────────

    def _handle_analyze_chat(self, data: dict):
        """
        Analyze full chat history (when user opens a chat).
        Request: {"messages": [{"text": "...", "sender": "...", "timestamp": "..."}, ...]}
        """
        messages = data.get("messages", [])
        if not messages:
            self._send_json({"error": "Missing 'messages' array"}, 400)
            return
        if len(messages) > 500:
            self._send_json({"error": "Maximum 500 messages per request"}, 400)
            return

        relationship_context = data.get("relationship_context", "unknown")

        if not self.nlp_engine or not self.nlp_engine.is_loaded:
            self._send_json({"error": "NLP engine not loaded. Train models first."}, 503)
            return

        start_time = time.time()

        # Analyze each message through NLP
        enriched = []
        for msg in messages:
            text = msg.get("text", "")
            if not text:
                continue

            nlp_result = self.nlp_engine.predict(text, relationship_context=relationship_context)
            enriched.append({
                "sender": msg.get("sender", "unknown"),
                "timestamp": msg.get("timestamp"),
                "toxicity_score": nlp_result["toxicity_score"],
                "intent": nlp_result["intent"],
                "confidence": nlp_result["confidence"],
                "obfuscation": nlp_result["obfuscation"],
                "text_length": len(text),
                "text_preview": text[:120],
            })

        # Behavioral analysis on full history
        be = BehaviorEngine(window_size=20)
        contact_id = data.get("contact_id", "chat_analysis")

        for msg in enriched:
            # Detect text patterns transiently for behavioral analysis
            be.add_message(contact_id, msg)

        behavior_result = be.analyze_contact(contact_id)

        # Risk score (PRIORITIZE PEAK THREAT, do NOT dilute via average)
        max_toxicity = max((m["toxicity_score"] for m in enriched), default=0.0)
        
        obfuscation_types = set()
        for m in enriched:
            obf = m.get("obfuscation", {})
            if obf.get("detected"):
                obfuscation_types.update(obf.get("types", []))
                
        # Find the most severe intent in the chat, not the most common
        severity_map = {"benign": 0, "ambiguous": 1, "bullying": 2, "grooming": 3, "coercion": 4, "sextortion": 5}
        worst_intent = max((m["intent"] for m in enriched), key=lambda i: severity_map.get(i, 0), default="benign")

        nlp_summary = {
            "toxicity_score": max_toxicity,
            "intent": worst_intent,
            "obfuscation": {
                "detected": len(obfuscation_types) > 0,
                "types": list(obfuscation_types)
            },
        }

        risk_result = self.risk_engine.compute_risk(
            nlp_summary, behavior_result,
            data.get("vulnerability_index", 0.5)
        )

        # ─── SEQUENCE OVERRIDE (Gemini LLM Context-Aware Analysis) ───
        if hasattr(self, 'llm_analyzer') and self.llm_analyzer and self.llm_analyzer.is_ready:
            llm_res = self.llm_analyzer.analyze_context(messages)
            if "error" not in llm_res:
                ca = llm_res.get("conversation_analysis", {})
                if ca:
                    # Override Risk Math with Sequence AI Intelligence
                    llm_score = ca.get("overall_risk_score", 0) / 100.0
                    risk_result["risk_score"] = max(risk_result.get("risk_score", 0), llm_score)
                    
                    if risk_result["risk_score"] >= 0.70:
                        risk_result["risk_level"] = "HIGH"
                    elif risk_result["risk_score"] >= 0.40:
                        risk_result["risk_level"] = "MODERATE"
                        
                    if ca.get("pattern"):
                        risk_result["explanation"] = f"Sequence Analysis: {ca.get('pattern')}"
                    
                    # Store alert suggestion if triggered globally
                    _llm_alert = llm_res.get("alert", {})
                    if _llm_alert.get("trigger"):
                        risk_result["risk_level"] = "HIGH"
                        risk_result["explanation"] = _llm_alert.get("message", risk_result["explanation"])

        # Mapping to the requested Feature 1 UI JSON format
        flags = []
        if behavior_result.get("fear_analysis", {}).get("fear_detected"):
            flags.append("Emotional pressure")
        if behavior_result.get("dominance_analysis", {}).get("dominance_detected"):
            flags.append("Boundary crossing")
        if behavior_result.get("power_dynamics", {}).get("power_imbalance", False):
            flags.append("Power imbalance")

        conversation_health = "Good"
        if risk_result.get("risk_level") == "HIGH":
            conversation_health = "Unsafe"
        elif risk_result.get("risk_level") == "MODERATE":
            conversation_health = "Concerning"

        tone = "Neutral"
        if nlp_summary["intent"] in ["threat", "harassment"]:
            tone = "Aggressive"
        elif nlp_summary["intent"] in ["grooming", "coercion", "sexting"]:
            tone = "Manipulative"
        elif nlp_summary["intent"] in ["benign"]:
            tone = "Friendly"
            
        escalation_trend = behavior_result.get("escalation", {}).get("trend", "stable").capitalize()
        if escalation_trend == "Escalating":
            escalation_trend = "Increasing"
             
        manipulation_score = behavior_result.get("grooming_analysis", {}).get("progression", 0)
        manipulation_level = "None"
        if manipulation_score > 0.7:
             manipulation_level = "Strong"
        elif manipulation_score > 0.3:
             manipulation_level = "Mild"

        suggestion = "No action"
        if risk_result.get("risk_level") == "MODERATE":
            suggestion = "You may want to set boundaries."
        elif risk_result.get("risk_level") == "HIGH":
            suggestion = "You may want to set boundaries or consult the AI counselor."

        schema_labels = {
            "intent_category": nlp_summary["intent"],
            "obfuscation_type": "none" if not nlp_summary["obfuscation"]["detected"] else nlp_summary["obfuscation"]["types"][0],
            "conversation_day": behavior_result.get("conversation_day", 1),
            "risk_level": risk_result.get("risk_level", "LOW").lower(),
            "relationship_context": relationship_context
        }

        report = {
            "schema_labels": schema_labels,
            "risk_score": int(risk_result.get("risk_score", 0) * 100),
            "messages_scanned": len(enriched),
            "current_chat": risk_result.get("risk_level", "Low").capitalize(),
            "conversation_health": conversation_health,
            "tone": tone,
            "escalation": escalation_trend,
            "manipulation": manipulation_level,
            "flags": flags,
            "explanation": risk_result.get("explanation", "The conversation appears normal."),
            "suggestion": suggestion,
            "scan_time_seconds": round(time.time() - start_time, 2),
            
            # Legacy fields for background.js backward compatibility
            "total_messages": len(enriched),
            "risk": risk_result,
            "summary": {"harmful_message_count": sum(1 for m in enriched if m["toxicity_score"] > 0.5)},
            "grooming": behavior_result.get("grooming_analysis")
        }

        self._send_json(report)

    # ─── Batch analysis ───────────────────────────────────────────────────

    def _handle_analyze_batch(self, data: dict):
        """
        Analyze multiple messages.
        Request: {"texts": ["...", "..."], "relationship_context": "stranger"}
        """
        texts = data.get("texts", [])
        if not texts:
            self._send_json({"error": "Missing 'texts' array"}, 400)
            return
        if len(texts) > 100:
            self._send_json({"error": "Maximum 100 texts per batch"}, 400)
            return

        relationship_context = data.get("relationship_context", "unknown")

        results = []
        for text in texts:
            nlp_result = self.nlp_engine.predict(text, relationship_context=relationship_context)
            risk = self.risk_engine.compute_risk_simple(
                text, self.nlp_engine, self.behavior_engine
            )
            results.append({
                "text": text,
                "intent": nlp_result["intent"],
                "toxicity": nlp_result["toxicity_score"],
                "risk_level": risk["risk_level"],
                "risk_score": risk["risk_score"],
            })

        self._send_json({"results": results})

    # ─── LLM Sequence Analysis ────────────────────────────────────────────

    def _handle_analyze_sequence(self, data: dict):
        """
        Analyze a sequence of messages using the strict JSON LLM engine.
        Request: {"messages": ["msg1", "msg2", ...]}
        """
        if not self.llm_analyzer:
            self._send_json({"error": "LLM analyzer not initialized"}, 503)
            return

        messages = data.get("messages", [])
        if not messages:
            self._send_json({"error": "Missing 'messages' array"}, 400)
            return

        # Cap messages to prevent token limits
        if len(messages) > 100:
            self._send_json({"error": "Maximum 100 messages per sequence"}, 400)
            return

        result = self.llm_analyzer.analyze_context(messages)
        if "error" in result:
            status_code = 500 if "Model error" in result.get("error", "") else 400
            self._send_json(result, status_code)
        else:
            self._send_json(result)

    # ─── AI Counselor ─────────────────────────────────────────────────────


    # Conversation history per session for contextual counselor responses
    _counselor_history = {}

    def _handle_counselor(self, data: dict):
        """
        Get AI counselor response.
        Request: {
            "text": "user message",
            "contact_id": "session id",
            "sender": "user"
        }
        OR:
        {
            "risk_result": {...},
            "behavior_result": {...},
            "user_message": "optional message from user"
        }
        """
        if not self.counselor:
            self._send_json({"error": "Counselor not initialized"}, 503)
            return

        user_message = data.get("text") or data.get("user_message")
        contact_id = data.get("contact_id", "counselor_session")

        # Build/retrieve conversation history for this session
        if contact_id not in self._counselor_history:
            self._counselor_history[contact_id] = []

        # Add user message to conversation history
        if user_message:
            self._counselor_history[contact_id].append({
                "role": "user",
                "text": user_message,
            })

        # Determine mode: direct user chat vs. pre-computed risk analysis
        if "risk_result" in data:
            # External caller provided pre-computed risk data (e.g., extension panel)
            risk_result = data.get("risk_result", {})
            behavior_result = data.get("behavior_result", {})
        elif "text" in data:
            # User is chatting directly with the counselor.
            # Run NLP for CONTEXT (to understand what they're describing)
            # but do NOT feed into the behavior engine (no session accumulation
            # that causes false risk escalation over multiple messages).
            text = data.get("text", "")
            nlp_result = self.nlp_engine.predict(text, relationship_context="unknown")

            # Build risk context from per-message NLP (no behavioral accumulation)
            nlp_intent = nlp_result.get("intent", "benign")
            nlp_toxicity = nlp_result.get("toxicity_score", 0.0)

            # For counselor chat: use a lower vulnerability index since user is
            # DESCRIBING a situation, not being directly targeted
            risk_result = {
                "risk_level": "LOW",
                "risk_score": nlp_toxicity,
                "category_tags": [nlp_intent],
                "explanation": "Direct counselor conversation — NLP context only.",
            }
            behavior_result = {
                "grooming_analysis": {"detected": False, "current_phase": "none"},
                "escalation": {"trend": "stable", "slope": 0},
                "fear_analysis": {"fear_detected": False},
                "dominance_analysis": {"dominance_detected": False},
                "behavioral_risk_score": {"score": 0, "level": "LOW"},
            }
        else:
            risk_result = {}
            behavior_result = {}

        # Generate counselor response with conversation history
        response = self.counselor.generate_response(
            risk_result, behavior_result, user_message,
            conversation_history=self._counselor_history.get(contact_id, [])
        )

        # Add counselor response to history
        if response.get("message"):
            self._counselor_history[contact_id].append({
                "role": "counselor",
                "text": response["message"],
            })
            # Keep only last 20 exchanges to avoid memory bloat
            if len(self._counselor_history[contact_id]) > 40:
                self._counselor_history[contact_id] = self._counselor_history[contact_id][-40:]

        # Track counselor sessions
        SafetalkHandler._metrics['counselor_sessions'] += 1

        self._send_json(response)

    # ─── Feedback ─────────────────────────────────────────────────────────

    def _handle_feedback(self, data: dict):
        """
        Submit misclassification feedback.
        Request: {
            "text": "the message that was misclassified",
            "predicted_intent": "what the model said",
            "correct_intent": "what it should be",
            "contact_id": "optional",
            "feedback_type": "misclassification|false_positive|false_negative"
        }
        """
        if not self.feedback_handler:
            self._send_json({"error": "Feedback handler not initialized"}, 503)
            return

        text = data.get("text", "")
        predicted = data.get("predicted_intent", "")
        correct = data.get("correct_intent", "")

        if not text or not correct:
            self._send_json({
                "error": "Missing required fields: 'text' and 'correct_intent'"
            }, 400)
            return

        result = self.feedback_handler.submit_feedback(
            text=text,
            predicted_intent=predicted,
            correct_intent=correct,
            confidence=data.get("confidence", 0),
            contact_id=data.get("contact_id"),
            risk_level=data.get("risk_level"),
            feedback_type=data.get("feedback_type", "misclassification"),
            user_comment=data.get("user_comment"),
        )

        self._send_json(result)

    # ─── Privacy audit ────────────────────────────────────────────────────

    def _handle_privacy_audit(self, query: dict):
        """
        Show what behavioral data is stored.
        GET /api/privacy/audit?contact_id=xxx (specific contact)
        GET /api/privacy/audit (all contacts summary)
        """
        if not self.behavior_engine:
            self._send_json({"error": "Behavior engine not initialized"}, 503)
            return

        contact_id = query.get("contact_id", [None])[0]

        if contact_id:
            # Specific contact vector export
            vector = self.behavior_engine.export_behavioral_vector(contact_id)
            self._send_json({
                "audit_type": "contact_detail",
                "data": vector,
                "privacy_note": "No raw message text is stored. Only behavioral patterns and risk scores are retained.",
            })
        else:
            # All contacts summary
            contacts = self.behavior_engine.get_all_contacts()
            self._send_json({
                "audit_type": "summary",
                "total_contacts": len(contacts),
                "contacts": contacts,
                "feedback_count": self.feedback_handler.get_feedback_stats()["total"] if self.feedback_handler else 0,
                "privacy_note": "No raw message text is stored anywhere. Only behavioral patterns and risk scores.",
            })

    # ─── Privacy delete ───────────────────────────────────────────────────

    def _handle_privacy_delete(self, data: dict):
        """
        Delete behavioral data for a contact.
        Request: {"contact_id": "xxx"} or {"delete_all": true}
        """
        if not self.behavior_engine:
            self._send_json({"error": "Behavior engine not initialized"}, 503)
            return

        if data.get("delete_all"):
            count = len(self.behavior_engine.sessions)
            self.behavior_engine.sessions.clear()
            # Also delete feedback if requested
            if data.get("delete_feedback") and self.feedback_handler:
                self.feedback_handler.delete_all()
            
            # Clear aggregate metrics and session history
            SafetalkHandler._metrics = {
                'total_messages_analyzed': 0,
                'risks_flagged': 0,
                'counselor_sessions': 0,
            }
            SafetalkHandler._counselor_history.clear()
            
            self._send_json({
                "status": "ok",
                "deleted_contacts": count,
                "message": "All behavioral data has been deleted.",
            })
        elif "contact_id" in data:
            result = self.behavior_engine.delete_contact_data(data["contact_id"])
            self._send_json({
                "status": "ok" if result["deleted"] else "not_found",
                **result,
            })
        else:
            self._send_json({"error": "Missing 'contact_id' or 'delete_all' flag"}, 400)

    # ─── Session export ───────────────────────────────────────────────────

    def _handle_session_export(self, query: dict):
        """
        Export session data in user-auditable format.
        GET /api/session/export?contact_id=xxx
        """
        if not self.behavior_engine:
            self._send_json({"error": "Behavior engine not initialized"}, 503)
            return

        contact_id = query.get("contact_id", [None])[0]

        if contact_id:
            vector = self.behavior_engine.export_behavioral_vector(contact_id)
            self._send_json({
                "export_type": "behavioral_vector",
                "data": vector,
                "privacy_note": "This export contains NO raw message text — only derived behavioral metrics.",
            })
        else:
            # Export all contacts
            all_vectors = {}
            for cid in self.behavior_engine.sessions:
                all_vectors[cid] = self.behavior_engine.export_behavioral_vector(cid)
            self._send_json({
                "export_type": "all_contacts",
                "total": len(all_vectors),
                "data": all_vectors,
                "privacy_note": "This export contains NO raw message text — only derived behavioral metrics.",
            })

    # ─── Session latest (for Risk Insight page) ──────────────────────────

    def _handle_session_latest(self, query: dict):
        """
        Get latest behavioral analysis for a contact.
        GET /api/session/latest?contact_id=xxx
        """
        if not self.behavior_engine:
            self._send_json({"error": "Behavior engine not initialized"}, 503)
            return

        contact_id = query.get("contact_id", [None])[0]
        if not contact_id:
            # Return the most recently active contact
            sessions = self.behavior_engine.sessions
            if not sessions:
                self._send_json({"error": "No active sessions", "status": "empty"}, 200)
                return
            contact_id = list(sessions.keys())[-1]

        behavior_result = self.behavior_engine.analyze_contact(contact_id)
        vector = self.behavior_engine.export_behavioral_vector(contact_id)

        # Build a risk-insight-friendly response
        self._send_json({
            "contact_id": contact_id,
            "behavior": {
                "escalation": behavior_result.get("escalation", {}),
                "grooming": behavior_result.get("grooming_analysis", {}),
                "power_dynamics": behavior_result.get("power_dynamics", {}),
                "fear": behavior_result.get("fear_analysis", {}),
                "dominance": behavior_result.get("dominance_analysis", {}),
                "frequency": behavior_result.get("frequency_analysis", {}),
            },
            "vector": vector,
            "risk": behavior_result.get("behavioral_risk_score", {}),
        })

    # ─── Contacts list (for dashboard conversation list) ─────────────────

    def _handle_contacts_list(self):
        """
        Get list of all tracked contacts with their risk summary.
        GET /api/contacts
        """
        if not self.behavior_engine:
            self._send_json({"contacts": []})
            return

        contacts = []
        for contact_id, msgs in self.behavior_engine.sessions.items():
            # sessions is a defaultdict(list) — msgs is a list of message dicts
            if not isinstance(msgs, list):
                continue
            try:
                analysis = self.behavior_engine.analyze_contact(contact_id)
                risk_score = analysis.get("behavioral_risk_score", {}).get("score", 0)
                risk_level = analysis.get("behavioral_risk_score", {}).get("level", "LOW")

                last_active = None
                if msgs:
                    last_msg = msgs[-1]
                    last_active = last_msg.get("timestamp") if isinstance(last_msg, dict) else None

                contacts.append({
                    "contact_id": contact_id,
                    "message_count": len(msgs),
                    "risk_level": risk_level,
                    "risk_score": round(risk_score, 3),
                    "last_active": last_active,
                })
            except Exception as e:
                print(f"   ⚠️ Error analyzing contact {contact_id}: {e}")
                continue

        # Sort by most recent first
        contacts.sort(key=lambda c: c.get("last_active") or "", reverse=True)

        self._send_json({"contacts": contacts})

    # ─── Static file serving ─────────────────────────────────────────────

    # Directory containing website files
    WEBSITE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "website")

    def _serve_static_file(self, path: str):
        """Serve static files from the website/ directory."""
        # Map / to /index.html
        if path == "/" or path == "":
            path = "/index.html"

        # Remove leading slash and normalize
        file_path = os.path.join(self.WEBSITE_DIR, path.lstrip("/"))
        file_path = os.path.normpath(file_path)

        # Security: prevent path traversal
        if not file_path.startswith(os.path.normpath(self.WEBSITE_DIR)):
            self._send_json({"error": "Forbidden"}, 403)
            return

        if not os.path.isfile(file_path):
            self._send_json({"error": "Not found"}, 404)
            return

        # Determine MIME type
        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type is None:
            mime_type = "application/octet-stream"

        try:
            with open(file_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self._set_cors_headers()
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except IOError:
            self._send_json({"error": "Could not read file"}, 500)

    # ─── Helpers ──────────────────────────────────────────────────────────

    def _send_json(self, data: dict, status: int = 200):
        """Send JSON response with CORS headers."""
        self.send_response(status)
        self._set_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _set_cors_headers(self):
        """Set CORS headers for extension communication."""
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def log_message(self, format, *args):
        """Custom log format — suppress noisy static file logs."""
        try:
            msg = format % args
            if "/api/" in msg:
                print(f"   📡 {self.command} {self.path} → {args[1] if len(args) > 1 else ''}")
        except Exception:
            pass


def main():
    port = int(os.environ.get("PORT", 5000))

    print("=" * 50)
    print("  SAFETALK.AI — API SERVER (v2)")
    print("=" * 50)

    # Initialize engines
    SafetalkHandler.initialize_engines()

    # Start server
    # Use threaded server to prevent blocking on Gemini/NLP calls
    class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    server = ThreadingHTTPServer(("0.0.0.0", port), SafetalkHandler)
    print(f"\n🌐 Server running at http://localhost:{port}")
    print(f"   🏠 Website at http://localhost:{port}/")
    print(f"   POST /api/analyze         — Live message analysis")
    print(f"   POST /api/analyze_chat    — Full chat history report")
    print(f"   POST /api/analyze_batch   — Batch analysis")
    print(f"   POST /api/counselor       — AI counselor response")
    print(f"   POST /api/feedback        — Submit feedback")
    print(f"   GET  /api/privacy/audit   — Privacy audit trail")
    print(f"   POST /api/privacy/delete  — Delete behavioral data")
    print(f"   GET  /api/session/export  — Export session data")
    print(f"   GET  /api/health          — Health check")
    print(f"   GET  /api/status          — System status")
    print(f"\nPress Ctrl+C to stop.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n\n🛑 Server stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
