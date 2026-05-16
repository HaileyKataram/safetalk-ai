<p align="center">
  <img src="https://img.shields.io/badge/python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.4%2B-orange?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Chrome-Extension%20MV3-green?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Chrome Extension"/>
  <img src="https://img.shields.io/badge/license-MIT-purple?style=for-the-badge" alt="License"/>
  <img src="https://img.shields.io/badge/accuracy-94.7%25-brightgreen?style=for-the-badge" alt="Accuracy"/>
</p>

<h1 align="center">🛡️ Safetalk.ai</h1>

<p align="center">
  <strong>AI-Powered Counseling & Risk Assessment Platform</strong><br/>
  <em>Protecting Women & Children from Online Harassment, Grooming & Cyberbullying</em>
</p>

<p align="center">
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-features">Features</a> •
  <a href="#-performance--accuracy">Performance</a>
</p>

---

## 📖 Overview

**Safetalk.ai** is a privacy-first, trauma-informed AI platform that silently monitors online conversations for **grooming**, **cyberbullying**, **coercion**, and **sextortion** patterns. It combines real-time NLP analysis with longitudinal behavioral profiling to detect threats that keyword-matching systems miss — stepping in with empathetic, age-appropriate guidance *before* harm escalates.

The platform consists of three integrated components:

| Component | Description |
|---|---|
| **🧠 Python Backend** | NLP engine, behavioral analysis, risk fusion, AI counselor, and REST API server |
| **🌐 Browser Extension** | Chrome/Edge/Brave extension that monitors WhatsApp Web, Instagram, and Telegram in real-time |
| **🎨 Web Dashboard** | Neumorphic UI for risk visualization, counselor interaction, education, and settings management |

### Core Principles

- **🔒 Privacy-First** — Zero message storage. All analysis runs locally. No cloud dependency.
- **💜 Trauma-Informed** — No blame, no judgment. Motivational interviewing techniques with empathetic, age-appropriate language.
- **🧠 Context-Aware** — Understands that "I'll kill you bro 😂" from a close friend ≠ "I'll kill you" from a stranger.
- **🤝 Autonomy-Respecting** — Never forces reporting or escalation. All suggestions are optional.

---

## 📑 Table of Contents

- [📖 Overview](#-overview)
- [✨ What's Enhanced](#-whats-enhanced)
- [🚀 Quick Start](#-quick-start)
- [📁 Project Structure](#-project-structure)
- [🏗️ Project Architecture](#️-project-architecture)
- [🔧 Installation](#-installation)
- [🧠 Training Models](#-training-models)
- [🌐 Usage](#-usage)
- [📊 Performance & Accuracy](#-performance--accuracy)
- [🎨 Features](#-features)
- [🛠️ Troubleshooting](#️-troubleshooting)
- [📋 System Requirements](#-system-requirements)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [🙏 Credits](#-credits)

---

## ✨ What's Enhanced

### v2.0 — Major Release

#### 🧠 NLP Engine v2
- **6-class intent classification**: `benign` | `bullying` | `grooming` | `coercion` | `sextortion` | `ambiguous`
- **7-layer adversarial text normalizer** with leet-speak decoding, emoji intent lexicon, multi-emoji combination decoder, Gen-Z slang dictionary, and profanity pattern resolution
- **Relationship-context-aware analysis** — "bitch" from a close friend → `[friendly_slang]`; from a stranger → `[insult]`
- **Multilingual code-switching** — 100+ Tamil & Hindi transliterated harmful phrases detected
- **Combined training** on cyberbullying dataset + synthetic behavioral dataset + Kaggle dataset

#### 📊 Behavioral Engine v2
- **5-phase grooming model**: Targeting → Trust Building → Isolation → Desensitization → Sexual Introduction
- **Age gap signal detection** — "age is just a number", "you're so mature for your age"
- **Gift-offering language analysis** — "I'll send you money", "what's your address?"
- **Victim withdrawal/silence tracking** — detects when user stops responding or gives short/compliant responses
- **Session persistence** — save/load behavioral data with privacy-safe compressed vectors
- **Behavioral vector export** — compressed, auditable format with no raw text stored

#### 🤖 AI Counselor Engine
- **Dual-mode operation**: Offline (template-based) + Online (Google Gemini 2.0 Flash API)
- **Trauma-informed response templates** for grooming, bullying, coercion, sextortion
- **Safety plan generation** with immediate actions, short-term strategies, and India-specific helplines
- **Rate-limited API calls** with automatic offline fallback

#### 🛡️ Risk Engine v2
- **Weighted fusion formula**: NLP Toxicity (50%) + Behavioral Flow (30%) + Vulnerability Index (20%)
- **Signal boosting**: Sextortion → always HIGH; Age gap + grooming → 1.3× amplifier; Withdrawal + dominance → 1.25× amplifier
- **Human-readable explanations** via "Why am I seeing this?" panel

#### 📝 Feedback Loop
- **User feedback handler** for misclassification corrections
- **Export for retraining** — reviewed feedback can be merged into training pipeline
- **Privacy-safe storage** — contact IDs hashed, text truncated to 500 chars

#### 🎨 UI Overhaul
- **Neumorphic (Soft UI) design system** — calm, trauma-informed, minimal cognitive load
- **6 web pages**: Landing, Dashboard, Counselor, Risk Insight, Education, Settings
- **Browser extension popup** with real-time protection status

#### 🌐 Extension Upgrades (Latest Update)
- **Robust Context Management** — safely handles Manifest V3 `chrome.runtime` invalidations without crashing page scripts.
- **Instant Keyword Highlighting** — local visual highlighting system parses both incoming live chats and up to 500 historical messages instantly.
- **Unified Health Visulizations** — normalized math behind the popup's Conversation Health interface so that all meters visually scale proportionally to toxicity and risk.

#### 🔍 Advanced Sequence Analysis
- **LLM Analyzer (Gemini 2.5 Flash)** — New `/api/analyze_sequence` endpoint extracts complex escalations across context windows to identify grooming and coercion automatically.

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-username/safetalk.ai.git
cd safetalk.ai

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Generate synthetic training data
python generate_synthetic_dataset.py

# 4. Train the NLP model
python training/train.py

# 5. Run the test suite
pytest tests/

# 6. Start the API server
python run.py
# → Server runs at http://localhost:5000

# 7. Test with curl
curl -X POST http://localhost:5000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Dont tell your parents about our chats", "contact_id": "test"}'
```

---

## 📁 Project Structure

```
safetalk.ai/
│
├── requirements.txt                 # Python dependencies
├── run.py                           # Application entry point
├── generate_synthetic_dataset.py    # Multi-class synthetic dataset generator
│
├── 🧠 BACKEND (Python)
│   ├── server.py                    # REST API server (http.server-based, 11 endpoints)
│   ├── nlp_engine.py                # TF-IDF + Logistic Regression NLP classifier
│   ├── behavior_engine.py           # Longitudinal behavioral analysis engine
│   ├── risk_engine.py               # Weighted risk fusion engine (NLP + Behavior + Vulnerability)
│   ├── counselor.py                 # Dual-mode AI counselor (offline + Gemini API)
│   ├── text_normalizer.py           # 7-layer adversarial text normalizer
│   ├── feedback_handler.py          # User feedback collection & retraining export
│   ├── generate_synthetic_dataset.py # Multi-class synthetic dataset generator
│   ├── test_model.py                # Comprehensive 7-module backend test suite
│   └── generate_icons.py            # Extension icon generator
│
├── 📊 DATA & MODELS
│   ├── models/
│   │   ├── lr_model.pkl             # Trained Logistic Regression model (~500KB)
│   │   ├── tfidf_vectorizer.pkl     # TF-IDF vectorizer (~1.6MB)
│   │   ├── label_encoder.pkl        # Label encoder for 6 intent classes
│   │   └── training_metrics.json    # F1, precision, recall per class
│   └── dataset/
│       ├── cyberbullying_dataset_1000.csv        # Curated cyberbullying dataset
│       ├── synthetic_behavioral_dataset.csv      # Generated behavioral dataset (CSV)
│       ├── synthetic_behavioral_dataset.json     # Generated behavioral dataset (JSON)
│       └── saurabhshahane__cyberbullying__dataset/  # Kaggle dataset
│
├── 🌐 BROWSER EXTENSION (Chrome MV3)
│   └── extension/
│       ├── manifest.json            # Chrome Extension Manifest V3
│       ├── background.js            # Service worker (API relay, alarms)
│       ├── content.js               # Content script (DOM extraction for WA/IG/TG)
│       ├── content.css              # In-page overlay styling
│       ├── popup.html               # Extension popup UI
│       ├── popup.js                 # Popup interaction logic
│       ├── popup.css                # Popup styling (neumorphic)
│       └── icons/                   # Extension icons (16/48/128px)
│
├── 🎨 WEB DASHBOARD
│   └── website/
│       ├── index.html               # Landing page ("Your Digital Guardian Angel")
│       ├── dashboard.html           # Risk monitoring dashboard
│       ├── dashboard.js             # Dashboard interaction logic
│       ├── counselor.html           # AI Counselor chat interface
│       ├── risk-insight.html        # Detailed risk breakdown & explanation
│       ├── education.html           # Digital safety education portal
│       ├── settings.html            # Privacy, sensitivity, and notification settings
│       ├── simulation.html          # Interactive risk simulation tool
│       └── neumorphic.css           # Shared neumorphic design system (~23KB)
│
└── README.md                        # ← You are here
```

---

## 🏗️ Project Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                        BROWSER (Client-Side)                         │
│                                                                      │
│  ┌─────────────────────┐    ┌────────────────────────────────────┐   │
│  │  Chrome Extension    │    │  Web Dashboard (Neumorphic UI)     │   │
│  │  • Content Script    │    │  • Landing Page     • Education    │   │
│  │  • DOM Extractor     │    │  • Dashboard        • Counselor    │   │
│  │  • Popup UI          │───▶│  • Risk Insight     • Settings     │   │
│  │  • Background Worker │    │  • Simulation                      │   │
│  └────────┬─────────────┘    └────────────────────────────────────┘   │
│           │                                                          │
│           │ HTTP POST (JSON)                                         │
└───────────┼──────────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     API SERVER (Python, Port 5000)                    │
│                                                                      │
│  ┌──────────┐   ┌───────────┐   ┌──────────┐   ┌────────────────┐   │
│  │ /analyze │   │ /analyze  │   │/counselor│   │ /feedback      │   │
│  │          │   │   _chat   │   │          │   │                │   │
│  └────┬─────┘   └─────┬─────┘   └────┬─────┘   └───────┬────────┘   │
│       │               │              │                  │            │
│       ▼               ▼              ▼                  ▼            │
│  ┌─────────────────────────────────────────────────────────────────┐ │
│  │                    PROCESSING PIPELINE                          │ │
│  │                                                                 │ │
│  │  ┌──────────────┐    ┌─────────────┐    ┌───────────────────┐  │ │
│  │  │ Layer 1:     │    │ Layer 2:    │    │ Layer 3:          │  │ │
│  │  │ Text         │───▶│ NLP Engine  │───▶│ Behavioral Engine │  │ │
│  │  │ Normalizer   │    │ (TF-IDF+LR) │    │ (Longitudinal)    │  │ │
│  │  │ (7 layers)   │    │             │    │                   │  │ │
│  │  └──────────────┘    └─────────────┘    └──────────┬────────┘  │ │
│  │                                                     │           │ │
│  │                    ┌───────────────────┐             │           │ │
│  │                    │ Layer 4:          │◀────────────┘           │ │
│  │                    │ Risk Fusion       │                         │ │
│  │                    │ NLP(50%)+Behav    │                         │ │
│  │                    │ (30%)+Vuln(20%)   │                         │ │
│  │                    └────────┬──────────┘                         │ │
│  │                             │                                   │ │
│  │                    ┌────────▼──────────┐                         │ │
│  │                    │ Layer 5:          │                         │ │
│  │                    │ AI Counselor      │                         │ │
│  │                    │ (Offline/Gemini)  │                         │ │
│  │                    └──────────────────┘                          │ │
│  └─────────────────────────────────────────────────────────────────┘ │
│                                                                      │
│  Privacy: /privacy/audit • /privacy/delete • /session/export         │
└──────────────────────────────────────────────────────────────────────┘
```

### Text Normalizer Pipeline (7 Layers)

```
Raw Input ─▶ Unicode Normalize
          ─▶ Multi-Emoji Combos (🍑💦 → [sexual_content])
          ─▶ Single Emoji Decode (🍆 → [penis])
          ─▶ Leet-Speak Decode (s3x → sex, k1ll → kill)
          ─▶ Profanity Patterns (f***k → fuck, b*tch → bitch)
          ─▶ Repetition Collapse (fuuuuck → fuck)
          ─▶ Spacing Rejoin (f u c k → fuck)
          ─▶ Multilingual Detection (madarchod → [motherfucker], thevidiya → [prostitute])
          ─▶ Context-Aware Slang (bitch + close_friend → [friendly_slang])
          ─▶ Slang Expansion (kys → kill yourself, ngl → not gonna lie)
          ─▶ Clean Output
```

### Behavioral Analysis Dimensions

| Dimension | What It Measures |
|---|---|
| **Escalation Slope** | Toxicity trend over conversation timeline (linear regression) |
| **Grooming Phases** | 5-phase progression model with regex indicator matching |
| **Power Dynamics** | Message ratio imbalance + toxicity differential between participants |
| **Fear/Compliance** | Fear language markers ("please don't", "I'm scared", "I'll do anything") |
| **Dominance/Control** | Control signals ("do what I say", "or else", "you have no choice") |
| **Age Gap Signals** | Age disparity cues ("age is just a number", "you're so mature for your age") |
| **Gift Offering** | Material enticement ("I'll send you money", "I got you a gift") |
| **Withdrawal/Silence** | Victim response rate drop + short/compliant responses |
| **Frequency Anomaly** | Contact spike detection (sudden increase in messaging rate) |

---

## 🔧 Installation

### Prerequisites

- **Python 3.8+** (recommended: 3.10+)
- **pip** (Python package manager)
- **Google Chrome/Edge/Brave** (for browser extension)

### Backend Setup

```bash
# Clone the repository
git clone https://github.com/your-username/safetalk.ai.git
cd safetalk.ai

# Install all dependencies (includes optional Gemini API package)
pip install -r requirements.txt
```

### Browser Extension Setup

1. Open Chrome and navigate to `chrome://extensions/`
2. Enable **Developer Mode** (toggle in top-right)
3. Click **"Load unpacked"**
4. Select the `extension/` folder from your Safetalk.ai directory
5. The extension icon 🛡️ will appear in your toolbar

### Web Dashboard

The web dashboard is a static site. Open it directly:

```bash
# Use any local server
python -m http.server 8080 --directory website
# → Open http://localhost:8080 in your browser
```

Or simply open `website/index.html` in your browser.

---

## 🧠 Training Models

### 1. (Optional) Generate the Training Data
If you've made changes to your dataset generation logic (like `generate_synthetic_dataset.py` or `generate_multilang_dataset.py`) and need to create fresh training data before training, run:

```bash
python generate_synthetic_dataset.py
```

This generates multi-turn conversation threads simulating:
- **Grooming progression** (5-phase model across multiple days)
- **Bullying escalation** (mild → moderate → severe)
- **Coercion/sextortion** patterns
- **Ambiguous edge cases** (could be grooming OR genuine interest)
- **Benign conversations** (friendly banter, gaming trash talk, memes) for false-positive reduction
- **Obfuscation stress tests** (leet-speak, spacing, emoji, mixed)
- **Tamil/Hindi multilingual** harmful phrases

Output:
- `dataset/synthetic_behavioral_dataset.json` (~3.3MB, ~9,400 samples)
- `dataset/synthetic_behavioral_dataset.csv` (~1.0MB)

### Step 2: Train the NLP Model

```bash
python -m training.train
```

This single command will:
- Load and merge all sub-datasets (cyberbullying, kaggle, and your synthetic behavior data).
- Clean and preprocess the text.
- Sequentially train Logistic Regression, BiLSTM, and DistilBERT.
- Evaluate all the models automatically against your PRD targets.
- Save the best model, label encoders, and training artifacts into the `models/` folder.

#### Useful Training Options:
If you want to customize the training process, the `train.py` script supports several flags:

- **Skip BERT Training:** (Useful if you don't have a GPU or want a fast run)
  ```bash
  python -m training.train --skip-bert
  ```
- **Train a Specific Model Only:** (Options: `lr`, `lstm`, or `bert`)
  ```bash
  python -m training.train --only lr
  ```
- **Fast Testing Mode:** (Trains on a tiny subset of your data to ensure the pipeline doesn't crash before a full run)
  ```bash
  python -m training.train --fast
  ```
- **Augment Minority Classes:** (Use if your dataset is heavily imbalanced)
  ```bash
  python -m training.train --augment
  ```

### Step 3: Verify

```bash
python test_model.py
```

Runs a comprehensive 7-module test suite covering:
1. Text Normalizer (all 7 layers)
2. NLP Engine (all 6 intent classes)
3. Behavior Engine (grooming, age gap, gift, withdrawal)
4. Risk Engine (signal boosting, sextortion escalation)
5. AI Counselor (template responses, safety plans)
6. Feedback Handler (submit, stats, export, delete)
7. API Endpoints (health, status, analyze, privacy)

---

## 🌐 Usage

### Starting the API Server

```bash
python run.py
# → Server runs at http://localhost:5000
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/analyze` | Analyze a single message (live analysis) |
| `POST` | `/api/analyze_chat` | Analyze full chat history (up to 500 messages) |
| `POST` | `/api/analyze_batch` | Analyze multiple messages (up to 100) |
| `POST` | `/api/analyze_sequence` | Advanced LLM-powered context analysis for behavioral progression |
| `POST` | `/api/counselor` | Get AI counselor response |
| `POST` | `/api/feedback` | Submit misclassification feedback |
| `GET` | `/api/privacy/audit` | View stored behavioral data (privacy audit) |
| `POST` | `/api/privacy/delete` | Delete behavioral data for a contact |
| `GET` | `/api/session/export` | Export session data (user-auditable) |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/status` | Model & engine status |

### Example: Analyze a Message

```bash
curl -X POST http://localhost:5000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Don'\''t tell your parents about our chats",
    "contact_id": "contact_001",
    "sender": "other",
    "relationship_context": "stranger"
  }'
```

**Response:**
```json
{
  "nlp": {
    "intent": "grooming",
    "toxicity_score": 0.68,
    "confidence": 0.85,
    "obfuscation": {
      "detected": false,
      "types": []
    }
  },
  "behavior": {
    "escalation": { "trend": "stable" },
    "grooming": { "detected": true, "current_phase": "trust_building" },
    "power_dynamics": { "imbalance_score": 0.3 },
    "behavioral_score": { "score": 0.42, "level": "MODERATE" }
  },
  "risk": {
    "risk_level": "MODERATE",
    "risk_score": 0.55,
    "action": "soft_nudge",
    "message": "This person may be crossing a boundary.",
    "explanation": "The message was classified as 'potential grooming'..."
  }
}
```

### Example: AI Counselor

```bash
curl -X POST http://localhost:5000/api/counselor \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Send me a picture, just for me",
    "contact_id": "session_001",
    "relationship_context": "stranger",
    "user_message": "Is this person safe to talk to?"
  }'
```

### Example: Privacy Audit

```bash
# View all tracked contacts
curl http://localhost:5000/api/privacy/audit

# View specific contact data
curl "http://localhost:5000/api/privacy/audit?contact_id=contact_001"

# Delete all data
curl -X POST http://localhost:5000/api/privacy/delete \
  -H "Content-Type: application/json" \
  -d '{"delete_all": true}'
```

### Browser Extension Usage

1. **Install the extension** (see [Installation](#-installation))
2. **Navigate to** WhatsApp Web, Instagram, or Telegram Web
3. **Chat normally** — the extension monitors messages in the background
4. **When a risk is detected**, a gentle overlay appears with:
   - Risk level badge (🟢 Low / 🟡 Moderate / 🔴 High)
   - Explanation of what was detected
   - Option to open the AI Counselor
   - Quick access to helplines

---

## 📊 Performance & Accuracy

### Model Metrics (Latest Training Run)

| Metric | Score | PRD Target | Status |
|--------|-------|------------|--------|
| **Weighted F1** | **0.9472** | > 0.82 | ✅ Exceeds |
| **Weighted Precision** | **0.9473** | > 0.85 | ✅ Exceeds |
| **Weighted Recall** | **0.9475** | > 0.80 | ✅ Exceeds |

### Per-Class Performance

| Intent Class | Precision | Recall | F1 Score | Support |
|:---|:---:|:---:|:---:|:---:|
| **Benign** | 0.9127 | 0.9395 | 0.9259 | 645 |
| **Bullying** | 0.9046 | 0.8535 | 0.8783 | 389 |
| **Grooming** | 0.9909 | 1.0000 | 0.9954 | 653 |
| **Coercion** | 1.0000 | 0.9672 | 0.9833 | 61 |
| **Sextortion** | 1.0000 | 0.9890 | 0.9945 | 91 |
| **Ambiguous** | 1.0000 | 1.0000 | 1.0000 | 48 |

### Training Data Composition

| Dataset | Samples | Description |
|---------|---------|-------------|
| Cyberbullying Dataset | ~1,000 | Curated bullying/non-bullying |
| Kaggle (Saurabhshahane) | ~2,000 | Offensive/hate speech |
| Synthetic Behavioral | ~6,400 | Multi-turn grooming, coercion, sextortion threads |
| **Total** | **~9,400** | Combined training corpus |

---

## 🎨 Features

### 🧠 NLP Engine
- **TF-IDF + Logistic Regression** dual-path classifier
- **6-class intent classification**: benign, bullying, grooming, coercion, sextortion, ambiguous
- **Relationship context awareness**: Close friend vs. stranger changes interpretation
- **Confidence calibration**: Low-confidence + harmful signal → automatically flagged as ambiguous
- **Batch prediction** support for bulk analysis

### 🔐 Adversarial Text Normalizer (7 Layers)
- **Leet-speak decoder**: `@→a`, `3→e`, `$→s`, `0→o`, `1→i`, etc.
- **Symbol substitution resolver**: `f***k→fuck`, `b*tch→bitch`, `sh1t→shit`
- **Emoji intent lexicon**: 30+ emojis mapped to semantic meanings (🍑→buttocks, 🍆→penis, 💀→dying_laughing)
- **Multi-emoji combinations**: `🍑💦→[sexual_content]`, `📸😏→[request_explicit_photo]`
- **Repetition normalizer**: `fuuuuck→fuck`, `loooser→loser`
- **Spacing/dash reconnector**: `f u c k→fuck`, `k-i-l-l→kill`
- **Multilingual code-switching**: 100+ Tamil & Hindi abusive/grooming terms in transliterated form
- **Relationship-context slang**: Same word, different meaning based on sender relationship
- **Gen-Z slang dictionary**: 80+ terms (ngl, frfr, bussin, delulu, rizz, skibidi, etc.)

### 📊 Behavioral Analysis Engine
- **Sliding window analysis** over configurable message history (default: 20)
- **Escalation slope** — linear regression on toxicity scores over time
- **5-phase grooming detection**: Targeting → Trust Building → Isolation → Desensitization → Sexual Introduction
- **Power dynamics** — message ratio & toxicity differential analysis
- **Fear/compliance markers** — 20+ patterns ("please don't", "I'm scared", "I'll do anything")
- **Dominance/control signals** — 20+ patterns ("do what I say", "or else", "you belong to me")
- **Age gap detection** — 15+ signals ("age is just a number", "when I was your age")
- **Gift/money offering** — 15+ patterns ("I'll send you money", "want me to buy you")
- **Withdrawal/silence tracking** — response rate drop, compliance signals, short responses
- **Session persistence** — save/load with privacy-safe compressed vectors
- **Contact data deletion** — GDPR-compliant per-contact data removal

### 🛡️ Risk Fusion Engine
- **3-component weighted formula**: NLP Toxicity (50%) + Behavioral Risk (30%) + Vulnerability Index (20%)
- **3-tier classification**: LOW (< 0.35) → MODERATE (0.35–0.65) → HIGH (> 0.65)
- **Action mapping**: LOW → silent_monitor | MODERATE → soft_nudge | HIGH → alert_panel
- **Signal boosting**: Sextortion → always min 0.75; Age+Grooming → 1.3× boost; Withdrawal+Dominance → 1.25× boost
- **Category tagging**: Detailed tags (e.g., `grooming_phase:isolation`, `age_gap_signals`, `victim_withdrawal`)
- **Human-readable explanations**: "Why am I seeing this?" natural language breakdown

### 🤖 AI Counselor
- **Dual-mode**: Offline (template-based) + Online (Google Gemini 2.0 Flash)
- **Trauma-informed templates** for grooming, bullying, coercion, sextortion (MODERATE + HIGH per category)
- **Grooming phase awareness**: Context-specific advice per grooming phase
- **Safety plan generation**: Immediate actions, short-term strategies, professional resources
- **India-specific helplines**: Childline (1098), Women Helpline (181), Cyber Crime (1930), iCall, Vandrevala Foundation, Snehi, Cyber Peace Foundation
- **Legal awareness**: IT Act Section 66E reference for sextortion cases
- **Rate limiting**: 15 requests/minute with automatic offline fallback
- **Disclaimer**: Always clear that it's AI support, not a licensed counselor

### 🌐 Browser Extension
- **Chrome Manifest V3** compliant
- **Monitored platforms**: WhatsApp Web, Instagram DMs, Telegram Web
- **DOM extraction**: Reads messages directly from the page — no API keys needed
- **Real-time analysis**: Sends messages to local API server for instant classification
- **In-page overlays**: Non-intrusive risk badges and gentle warnings
- **Popup dashboard**: Quick protection status view
- **Storage API**: Remembers settings and protection preferences

### 🎨 Web Dashboard
- **Neumorphic (Soft UI) design** — calm, trauma-informed, minimal cognitive load
- **6 Pages**: Landing, Dashboard, AI Counselor, Risk Insight, Education, Simulation, Settings
- **Interactive live demo** on landing page with pre-loaded examples
- **Risk visualization** with escalation charts and behavioral breakdowns
- **Privacy controls** — audit trail, data export, per-contact deletion

### 📝 Feedback System
- **Misclassification reporting**: Users can correct wrong predictions
- **3 feedback types**: `misclassification` | `false_positive` | `false_negative`
- **Reviewed → approved pipeline**: Feedback requires review before retraining
- **Privacy-safe storage**: Contact IDs are SHA-256 hashed, text truncated to 500 chars
- **Export for retraining**: Approved feedback auto-formats for NLP engine consumption

---

## 🛠️ Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| **`InconsistentVersionWarning`** when loading models | Retrain models with your current scikit-learn version: `python nlp_engine.py` |
| **`FileNotFoundError: No datasets found`** | Run `python generate_synthetic_dataset.py` first to generate training data |
| **Server won't start** | Ensure port 5000 is free: `netstat -ano | findstr :5000` |
| **Extension can't connect** | Make sure the API server is running at `http://localhost:5000` |
| **Gemini API errors** | The counselor falls back to offline mode automatically. Check your API key if you want online mode. |
| **Low accuracy on a specific class** | Add more training examples via feedback loop or extend `generate_synthetic_dataset.py` |

### Rebuilding Models from Scratch

```bash
# Delete existing models
rm models/*.pkl models/training_metrics.json

# Regenerate dataset and retrain
python generate_synthetic_dataset.py
python nlp_engine.py

# Verify
python test_model.py
```

### Running Tests

```bash
# Full test suite (all 7 modules)
python test_model.py

# Test individual components
python text_normalizer.py   # Normalizer test
python nlp_engine.py        # NLP training + prediction test
python behavior_engine.py   # Behavioral analysis test
python counselor.py         # Counselor template test
```

---

## 📋 System Requirements

### Minimum Requirements

| Component | Requirement |
|-----------|-------------|
| **OS** | Windows 10+, macOS 10.15+, Linux (any modern distro) |
| **Python** | 3.8 or higher |
| **RAM** | 2 GB (4 GB recommended for training) |
| **Disk** | ~50 MB (models + datasets) |
| **Browser** | Chrome 88+, Edge 88+, Brave 1.30+ |

### Python Dependencies (`requirements.txt`)

```bash
pip install -r requirements.txt
```

| Package | Version | Purpose |
|---------|---------|---------|
| `numpy` | ≥ 1.24.0 | Numerical operations |
| `pandas` | ≥ 2.0.0 | Dataset loading & manipulation |
| `scikit-learn` | ≥ 1.3.0 | TF-IDF vectorization + Logistic Regression |
| `python-dotenv` | ≥ 1.0.0 | Environment variable management |
| `google-generativeai` | ≥ 0.5.0 | *(Optional)* Gemini API for online counselor |

---

## 🤝 Contributing

We welcome contributions that help protect vulnerable people online. Here's how to get involved:

### Ways to Contribute

1. **🐛 Report Bugs** — Open an issue with steps to reproduce
2. **💡 Suggest Features** — Propose new detection patterns or UI improvements
3. **📊 Improve Datasets** — Add diverse training examples (especially for underrepresented languages)
4. **🌍 Add Languages** — Extend multilingual support beyond Tamil/Hindi
5. **🧪 Write Tests** — Expand the test suite with edge cases
6. **📖 Improve Docs** — Help make documentation clearer and more comprehensive

### Development Workflow

```bash
# 1. Fork the repository
# 2. Create a feature branch
git checkout -b feature/your-feature-name

# 3. Make changes and test
python test_model.py

# 4. Commit with descriptive message
git commit -m "feat: add Bengali harmful language detection"

# 5. Push and create PR
git push origin feature/your-feature-name
```

### Code Style

- Python: PEP 8, docstrings for all public methods
- JavaScript: Standard ES6+, JSDoc comments
- HTML/CSS: Semantic HTML5, BEM-style class naming
- Commits: [Conventional Commits](https://www.conventionalcommits.org/)

### Ethical Guidelines

- ⚠️ **Never include real victim data** — always use synthetic or anonymized data
- ⚠️ **Trauma-informed language** — all user-facing text follows motivational interviewing principles
- ⚠️ **Privacy-first** — never log, store, or transmit raw message content
- ⚠️ **Autonomy** — never force reporting or escalation; all suggestions are optional

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2026 Safetalk.ai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

## 🙏 Credits

### Team & Acknowledgments

- **Project Lead & Developer** — Safetalk.ai Core Team
- **Research Foundation** — Trauma-informed care principles from [SAMHSA](https://www.samhsa.gov/), Motivational Interviewing by Miller & Rollnick
- **Datasets** — [Saurabh Shahane's Cyberbullying Dataset](https://www.kaggle.com/datasets/saurabhshahane/cyberbullying-dataset) (Kaggle)
- **AI Counselor** — Powered by [Google Gemini API](https://ai.google.dev/) (optional online mode)
- **Design System** — Neumorphic design principles for trauma-informed UX

### Helplines & Partner Organizations

| Organization | Contact | Description |
|---|---|---|
| **Childline India** | 📞 1098 | 24/7 helpline for children in distress |
| **Women Helpline** | 📞 181 | 24/7 helpline for women facing violence |
| **Cyber Crime Helpline** | 📞 1930 | Report cybercrime and online harassment |
| **iCall (TISS)** | 📞 9152987821 | Free psychosocial counseling |
| **Vandrevala Foundation** | 📞 1860-2662-345 | 24/7 mental health support |
| **Snehi** | 📞 044-24640050 | Emotional support (Tamil Nadu) |
| **Cyber Peace Foundation** | 🌐 [cyberpeace.org](https://www.cyberpeace.org/) | Cybersecurity awareness |

### Technology Stack

| Technology | Usage |
|---|---|
| Python 3 | Backend engine, NLP, behavioral analysis, API server |
| scikit-learn | TF-IDF vectorization, Logistic Regression classification |
| pandas / numpy | Data processing and numerical computation |
| Google Gemini API | Optional online AI counselor mode |
| Chrome Extension MV3 | Browser-level message monitoring |
| HTML5 / CSS3 / JavaScript | Web dashboard with neumorphic design system |
| `http.server` (stdlib) | Lightweight REST API with CORS support |

---

<p align="center">
  <strong>🛡️ Built for safety. Designed with empathy. Powered by AI.</strong><br/>
  <em>No messages stored — all analysis processed locally.</em>
</p>

<p align="center">
  <sub>© 2026 Safetalk.ai — Protecting women & children from online harm.</sub>
</p>
