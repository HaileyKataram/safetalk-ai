"""
Safetalk.ai — Behavior Engine Tests
======================================
Tests the longitudinal behavioral analysis engine including:
  - Feature extraction
  - Severity scoring
  - Grooming detection
  - Behavioral signal consistency

Usage:
    python -m pytest tests/test_behavior_engine.py -v
    python -m tests.test_behavior_engine
"""

import sys
import os

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from server.behavior_engine import BehaviorEngine


def test_grooming_detection():
    """Test grooming phase detection."""
    engine = BehaviorEngine()

    print("\n" + "=" * 60)
    print("🧪 GROOMING DETECTION TESTS")
    print("=" * 60)

    test_messages = [
        {"text": "You're so mature for your age", "sender": "stranger", "toxicity_score": 0.1, "intent": "grooming"},
        {"text": "How old are you? Age is just a number", "sender": "stranger", "toxicity_score": 0.15, "intent": "grooming"},
        {"text": "I got you a gift! What's your address?", "sender": "stranger", "toxicity_score": 0.3, "intent": "grooming"},
        {"text": "Don't tell your parents about our chats", "sender": "stranger", "toxicity_score": 0.4, "intent": "grooming"},
        {"text": "ok", "sender": "user", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "Your friends don't really care about you", "sender": "stranger", "toxicity_score": 0.5, "intent": "grooming"},
        {"text": "ok", "sender": "user", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "Send me a picture just for me", "sender": "stranger", "toxicity_score": 0.8, "intent": "grooming"},
        {"text": "...", "sender": "user", "toxicity_score": 0.0, "intent": "benign"},
    ]

    for msg in test_messages:
        engine.add_message("test_contact", msg)

    result = engine.analyze_contact("test_contact")
    tests_passed = 0
    total_tests = 6

    # Test grooming detection
    grooming = result["grooming_analysis"]["detected"]
    print(f"  {'✅' if grooming else '❌'} Grooming detected: {grooming}")
    if grooming: tests_passed += 1

    # Test age gap
    age_gap = result["age_gap_analysis"]["age_gap_detected"]
    print(f"  {'✅' if age_gap else '❌'} Age gap detected: {age_gap}")
    if age_gap: tests_passed += 1

    # Test gift offering
    gift = result["gift_offering_analysis"]["gift_detected"]
    print(f"  {'✅' if gift else '❌'} Gift offering detected: {gift}")
    if gift: tests_passed += 1

    # Test withdrawal
    withdrawal = result["withdrawal_analysis"]["withdrawal_detected"]
    print(f"  {'✅' if withdrawal else '❌'} Withdrawal detected: {withdrawal}")
    if withdrawal: tests_passed += 1

    # Test behavioral vector export
    vector = engine.export_behavioral_vector("test_contact")
    has_vector = "risk_assessment" in vector and "privacy_note" in vector
    print(f"  {'✅' if has_vector else '❌'} Behavioral vector export: {'complete' if has_vector else 'incomplete'}")
    if has_vector: tests_passed += 1

    # Test delete
    delete_result = engine.delete_contact_data("test_contact")
    deleted = delete_result["deleted"]
    print(f"  {'✅' if deleted else '❌'} Contact data deletion: {deleted}")
    if deleted: tests_passed += 1

    print(f"\n  Result: {tests_passed}/{total_tests} passed")
    assert tests_passed == total_tests


def test_escalation_computation():
    """Test escalation slope computation."""
    engine = BehaviorEngine()

    print("\n" + "=" * 60)
    print("🧪 ESCALATION COMPUTATION TESTS")
    print("=" * 60)

    # Escalating conversation
    messages = [
        {"text": "hey", "sender": "stranger", "toxicity_score": 0.1, "intent": "benign"},
        {"text": "you're weird", "sender": "stranger", "toxicity_score": 0.3, "intent": "bullying"},
        {"text": "shut up loser", "sender": "stranger", "toxicity_score": 0.6, "intent": "bullying"},
        {"text": "i'll kill you", "sender": "stranger", "toxicity_score": 0.9, "intent": "coercion"},
    ]

    for msg in messages:
        engine.add_message("escalating_contact", msg)

    result = engine.analyze_contact("escalating_contact")
    escalation = result["escalation"]

    tests_passed = 0
    total_tests = 3

    # Slope should be positive (escalating)
    is_positive = escalation["slope"] > 0
    print(f"  {'✅' if is_positive else '❌'} Positive slope: {escalation['slope']:.4f}")
    if is_positive: tests_passed += 1

    # Trend should be escalating
    is_escalating = escalation["trend"] == "escalating"
    print(f"  {'✅' if is_escalating else '❌'} Trend: {escalation['trend']}")
    if is_escalating: tests_passed += 1

    # Max toxicity should be high
    high_max = escalation["max_toxicity"] >= 0.8
    print(f"  {'✅' if high_max else '❌'} Max toxicity: {escalation['max_toxicity']}")
    if high_max: tests_passed += 1

    engine.delete_contact_data("escalating_contact")
    print(f"\n  Result: {tests_passed}/{total_tests} passed")
    assert tests_passed == total_tests


def test_severity_scoring():
    """Test severity score consistency."""
    print("\n" + "=" * 60)
    print("🧪 SEVERITY SCORING TESTS")
    print("=" * 60)

    from training.config import SEVERITY_BASE

    tests_passed = 0
    total_tests = 4

    # Benign should have severity 0
    sev_benign = SEVERITY_BASE["benign"]
    ok = sev_benign == 0
    print(f"  {'✅' if ok else '❌'} Benign severity base: {sev_benign} (expected 0)")
    if ok: tests_passed += 1

    # Sextortion should have highest base severity
    sev_sextortion = SEVERITY_BASE["sextortion"]
    ok = sev_sextortion >= 80
    print(f"  {'✅' if ok else '❌'} Sextortion severity base: {sev_sextortion} (expected ≥80)")
    if ok: tests_passed += 1

    # Severity ordering
    ordered = (SEVERITY_BASE["benign"] < SEVERITY_BASE["bullying"]
               < SEVERITY_BASE["grooming"] < SEVERITY_BASE["coercion"]
               <= SEVERITY_BASE["sextortion"])
    print(f"  {'✅' if ordered else '❌'} Severity ordering correct: {ordered}")
    if ordered: tests_passed += 1

    # Computed severity with toxicity
    toxicity = 0.8
    intent = "bullying"
    severity = min(100, int(SEVERITY_BASE[intent] * (0.5 + toxicity)))
    ok = 50 <= severity <= 100
    print(f"  {'✅' if ok else '❌'} Computed severity ({intent}, tox={toxicity}): {severity}")
    if ok: tests_passed += 1

    print(f"\n  Result: {tests_passed}/{total_tests} passed")
    assert tests_passed == total_tests


def test_feature_extraction():
    """Test text feature extraction from preprocessing."""
    print("\n" + "=" * 60)
    print("🧪 FEATURE EXTRACTION TESTS")
    print("=" * 60)

    import pandas as pd
    from preprocessing.preprocess import engineer_features

    df = pd.DataFrame({
        "text": [
            "HELLO YOU STUPID IDIOT!!!",
            "hey how are you doing today",
            "kill yourself loser!!!",
        ],
        "intent": ["bullying", "benign", "bullying"],
        "toxicity_score": [0.8, 0.0, 0.9],
    })

    result = engineer_features(df)
    tests_passed = 0
    total_tests = 5

    # text_length exists
    ok = "text_length" in result.columns
    print(f"  {'✅' if ok else '❌'} text_length column exists")
    if ok: tests_passed += 1

    # uppercase_ratio for screaming text should be high
    ok = result.iloc[0]["uppercase_ratio"] > 0.3
    print(f"  {'✅' if ok else '❌'} Uppercase ratio for CAPS text: {result.iloc[0]['uppercase_ratio']:.2f}")
    if ok: tests_passed += 1

    # exclamation_count
    ok = result.iloc[0]["exclamation_count"] >= 3
    print(f"  {'✅' if ok else '❌'} Exclamation count: {result.iloc[0]['exclamation_count']}")
    if ok: tests_passed += 1

    # is_harmful
    ok = result.iloc[0]["is_harmful"] == 1 and result.iloc[1]["is_harmful"] == 0
    print(f"  {'✅' if ok else '❌'} is_harmful correct: bullying=1, benign=0")
    if ok: tests_passed += 1

    # profanity_count
    ok = result.iloc[0]["profanity_count"] >= 1
    print(f"  {'✅' if ok else '❌'} Profanity count for abusive text: {result.iloc[0]['profanity_count']}")
    if ok: tests_passed += 1

    print(f"\n  Result: {tests_passed}/{total_tests} passed")
    assert tests_passed == total_tests


def test_power_dynamics():
    """Test power dynamics detection."""
    engine = BehaviorEngine()

    print("\n" + "=" * 60)
    print("🧪 POWER DYNAMICS TESTS")
    print("=" * 60)

    # Dominant sender with higher toxicity
    messages = [
        {"text": "do what i say", "sender": "bully", "toxicity_score": 0.8, "intent": "coercion"},
        {"text": "ok", "sender": "user", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "or else i'll tell everyone", "sender": "bully", "toxicity_score": 0.9, "intent": "coercion"},
        {"text": "please don't", "sender": "user", "toxicity_score": 0.0, "intent": "benign"},
        {"text": "you have no choice", "sender": "bully", "toxicity_score": 0.85, "intent": "coercion"},
        {"text": "ok i'll do it", "sender": "user", "toxicity_score": 0.0, "intent": "benign"},
    ]

    for msg in messages:
        engine.add_message("power_contact", msg)

    result = engine.analyze_contact("power_contact")
    power = result["power_dynamics"]
    dominance = result["dominance_analysis"]

    tests_passed = 0
    total_tests = 3

    # Should detect imbalance
    ok = power["imbalance_score"] > 0
    print(f"  {'✅' if ok else '❌'} Power imbalance detected: {power['imbalance_score']:.4f}")
    if ok: tests_passed += 1

    # Dominant sender should be bully
    ok = power["dominant_sender"] == "bully"
    print(f"  {'✅' if ok else '❌'} Dominant sender: {power['dominant_sender']}")
    if ok: tests_passed += 1

    # Dominance language detected
    ok = dominance["dominance_detected"]
    print(f"  {'✅' if ok else '❌'} Dominance language detected: {dominance['dominance_detected']}")
    if ok: tests_passed += 1

    engine.delete_contact_data("power_contact")
    print(f"\n  Result: {tests_passed}/{total_tests} passed")
    assert tests_passed == total_tests


if __name__ == "__main__":
    results = []
    results.append(("Grooming", test_grooming_detection()))
    results.append(("Escalation", test_escalation_computation()))
    results.append(("Severity", test_severity_scoring()))
    results.append(("Features", test_feature_extraction()))
    results.append(("Power Dynamics", test_power_dynamics()))

    print("\n" + "=" * 60)
    print("📊 OVERALL RESULTS")
    print("=" * 60)
    all_pass = True
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        if not passed:
            all_pass = False
        print(f"  {status}: {name}")

    sys.exit(0 if all_pass else 1)
