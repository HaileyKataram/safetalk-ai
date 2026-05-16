/**
 * Safetalk.ai — Background Service Worker (Master Prompt v2)
 * ============================================================
 * Handles API communication, risk state management, and
 * coordinates between content scripts and popup.
 *
 * Message Types:
 *   ANALYZE_MESSAGE        → Live single message analysis
 *   ANALYZE_CHAT_HISTORY   → Full chat history report
 *   GET_STATUS             → Get current state for popup
 *   GET_ALERTS             → Get persistent alert feed
 *   CLEAR_ALERTS           → Clear all alerts
 *   UPDATE_SETTINGS        → Update user preferences
 *   CLEAR_SESSION          → Reset session state
 *   BAD_WORD_COUNT         → Track bad word counts (Feature 3)
 *   COUNSELOR_CHAT         → Inline counselor messages (Feature 5)
 */

const API_BASE = 'http://localhost:5000';

// ─── Safe Fetch Wrapper ────────────────────────────────────────────────────
async function safeFetch(url, options, timeout = 5000) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeout);

  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });

    clearTimeout(id);

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    if (error.name === 'AbortError') {
      console.error('Safetalk API error: Request timed out');
    } else {
      console.error('Safetalk API error:', error);
    }
    throw error;
  }
}

// ─── State Management ──────────────────────────────────────────────────────
let sessionState = {
  currentContact: null,
  riskLevel: 'LOW',
  riskScore: 0,
  messageCount: 0,
  lastAnalysis: null,
  alertQueue: [],
  badWordCounts: {},     // Feature 3: per-contact bad word tracking
  flags: [],             // Feature 1: risk indicator flags
  explanation: '',       // Feature 1: analysis explanation
  suggestion: '',        // Feature 1: actionable suggestion
  settings: {
    sensitivityMode: 'standard', // standard | sensitive (child-safe)
    scanEnabled: true,
    badWordThreshold: 0,  // Feature 3: 0 = every bad word triggers
    platforms: {
      whatsapp: true,
      instagram: true,
      telegram: true,
      messenger: true,
    },
  },
};

// Load persisted settings
chrome.storage.local.get(['safetalk_settings'], (result) => {
  if (result.safetalk_settings) {
    sessionState.settings = { ...sessionState.settings, ...result.safetalk_settings };
  }
});

// Restore persisted session state + alerts on startup
chrome.storage.local.get(['safetalk_live_summary', 'safetalk_alerts', 'safetalk_badwords'], (result) => {
  if (result.safetalk_live_summary) {
    const s = result.safetalk_live_summary;
    sessionState.currentContact = s.currentContact || null;
    sessionState.riskLevel = s.riskLevel || 'LOW';
    sessionState.riskScore = s.riskScore || 0;
    sessionState.messageCount = s.messageCount || 0;
    sessionState.flags = s.flags || [];
    sessionState.explanation = s.explanation || '';
    sessionState.suggestion = s.suggestion || '';
  }
  if (result.safetalk_alerts) {
    sessionState.alertQueue = result.safetalk_alerts;
  }
  if (result.safetalk_badwords) {
    sessionState.badWordCounts = result.safetalk_badwords;
  }
});

// ─── Message Handlers ──────────────────────────────────────────────────────
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!sessionState.settings.scanEnabled &&
      message.type !== 'GET_STATUS' &&
      message.type !== 'GET_ALERTS' &&
      message.type !== 'UPDATE_SETTINGS' &&
      message.type !== 'COUNSELOR_CHAT') {
    sendResponse({ status: 'disabled' });
    return true;
  }

  switch (message.type) {
    case 'ANALYZE_MESSAGE':
      handleAnalyzeMessage(message.data, sendResponse, sender.tab);
      return true; // async response

    case 'ANALYZE_CHAT_HISTORY':
      handleAnalyzeChatHistory(message.data, sendResponse);
      return true;

    case 'GET_STATUS':
      // Async: merge in-memory state with persisted live summary
      chrome.storage.local.get(['safetalk_live_summary'], (result) => {
        const live = result.safetalk_live_summary || {};
        sendResponse({
          status: 'ok',
          state: {
            riskLevel: sessionState.riskLevel || live.riskLevel || 'LOW',
            riskScore: sessionState.riskScore || live.riskScore || 0,
            messageCount: sessionState.messageCount || live.messageCount || 0,
            currentContact: sessionState.currentContact || live.currentContact,
            lastAnalysis: sessionState.lastAnalysis,
            tone: live.tone || 'neutral',
            escalation: live.escalation || 0,
            manipulation: live.manipulation || 0,
            conversationHealth: live.conversationHealth || 100,
            // Feature 1: Extended fields
            flags: sessionState.flags || live.flags || [],
            explanation: sessionState.explanation || live.explanation || '',
            suggestion: sessionState.suggestion || live.suggestion || '',
            // Feature 3: Bad word count
            badWordCount: sessionState.badWordCounts[sessionState.currentContact] || 0,
          },
        });
      });
      return true; // async

    case 'GET_ALERTS':
      chrome.storage.local.get(['safetalk_alerts'], (result) => {
        sendResponse({ alerts: result.safetalk_alerts || [] });
      });
      return true; // async

    case 'CLEAR_ALERTS':
      chrome.storage.local.set({ safetalk_alerts: [] });
      sessionState.alertQueue = [];
      sendResponse({ status: 'cleared' });
      return false;

    case 'UPDATE_SETTINGS':
      sessionState.settings = { ...sessionState.settings, ...message.data };
      chrome.storage.local.set({ safetalk_settings: sessionState.settings });
      sendResponse({ status: 'ok' });
      return false;

    case 'CLEAR_SESSION':
      sessionState.currentContact = null;
      sessionState.riskLevel = 'LOW';
      sessionState.riskScore = 0;
      sessionState.messageCount = 0;
      sessionState.lastAnalysis = null;
      sessionState.flags = [];
      sessionState.explanation = '';
      sessionState.suggestion = '';
      chrome.storage.local.remove(['safetalk_live_summary']);
      sendResponse({ status: 'cleared' });
      return false;

    // ─── Feature 3: Bad Word Count Tracking ────────────────────────────
    case 'BAD_WORD_COUNT':
      handleBadWordCount(message.data, sendResponse);
      return false;

    // ─── Feature 5: Inline Counselor Chat ──────────────────────────────
    case 'COUNSELOR_CHAT':
      handleCounselorChat(message.data, sendResponse);
      return true; // async

    default:
      sendResponse({ error: 'Unknown message type' });
      return false;
  }
});

// ─── Persistent Alert Storage ──────────────────────────────────────────────

function persistAlert(alert) {
  chrome.storage.local.get(['safetalk_alerts'], (result) => {
    const alerts = result.safetalk_alerts || [];
    alerts.unshift(alert);
    chrome.storage.local.set({
      safetalk_alerts: alerts.slice(0, 50),
    });
  });
  sessionState.alertQueue.push(alert);
}

// ─── Persist Live Session Summary ──────────────────────────────────────────

function persistLiveSummary(result) {
  chrome.storage.local.set({
    safetalk_live_summary: {
      currentContact: sessionState.currentContact,
      riskLevel: sessionState.riskLevel,
      riskScore: sessionState.riskScore,
      messageCount: sessionState.messageCount,
      tone: result.tone || result.nlp?.intent || 'neutral',
      escalation: result.escalation || result.behavior?.escalation?.score || result.behavior?.escalation?.slope || 0,
      manipulation: result.manipulation || result.behavior?.grooming?.progression || result.behavior?.grooming?.score || 0,
      conversationHealth: result.conversation_health || Math.max(0, 100 - Math.round((sessionState.riskScore || 0) * 100)),
      // Feature 1: Extended fields
      flags: result.flags || sessionState.flags || [],
      explanation: result.explanation || result.risk?.explanation || sessionState.explanation || '',
      suggestion: result.suggestion || sessionState.suggestion || '',
      updatedAt: Date.now(),
    },
  });
}

// ─── Feature 3: Bad Word Count Handler ─────────────────────────────────────

function handleBadWordCount(data, sendResponse) {
  const { contactId, totalCount, newWords } = data;

  sessionState.badWordCounts[contactId] = totalCount;

  // Persist bad word counts
  chrome.storage.local.set({
    safetalk_badwords: sessionState.badWordCounts,
  });

  // Log and alert if significant
  if (totalCount > 0) {
    persistAlert({
      level: totalCount > 3 ? 'HIGH' : 'MODERATE',
      message: `Harmful language detected: "${newWords.join(', ')}" (total: ${totalCount} in this chat)`,
      timestamp: Date.now(),
      intent: 'bad_language',
    });
  }

  sendResponse({ status: 'ok', totalCount });
}

// ─── Feature 5: Inline Counselor Chat Handler ──────────────────────────────

async function handleCounselorChat(data, sendResponse) {
  try {
    const result = await safeFetch(`${API_BASE}/api/counselor`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: data.text,
        contact_id: data.contactId || 'counselor_inline',
        sender: 'user',
      }),
    });

    sendResponse({
      message: result.message || result.response || 'I\'m here for you. Could you tell me more?',
      coping_strategies: result.coping_strategies || [],
      helplines: result.helplines || [],
      risk_level: result.risk_level || 'LOW',
    });
  } catch (error) {
    console.error('Safetalk counselor API error:', error);
    // Offline fallback
    sendResponse({
      message: getCounselorFallback(data.text),
      coping_strategies: [
        'Take deep breaths — inhale 4 seconds, hold 4, exhale 4',
        'Remember: you are not alone, and asking for help is brave',
      ],
      helplines: [],
      risk_level: 'LOW',
    });
  }
}

// Simple offline counselor fallback
function getCounselorFallback(text) {
  const lower = (text || '').toLowerCase();

  if (['hi', 'hello', 'hey', 'hii'].some(g => lower.startsWith(g))) {
    return 'Hey there! 😊 Welcome to Safetalk. I\'m here to listen and help. How are you feeling today?';
  }

  if (['scared', 'afraid', 'worried', 'help', 'unsafe'].some(w => lower.includes(w))) {
    return 'I hear you, and I want you to know — your feelings are completely valid. 💙 ' +
      'Whatever you\'re going through, you don\'t have to face it alone. ' +
      'Would you like to tell me more about what\'s happening?';
  }

  if (['thank', 'thanks'].some(w => lower.includes(w))) {
    return 'You\'re very welcome! 😊 I\'m always here if you need to talk. ' +
      'Remember — reaching out is a sign of strength.';
  }

  return 'Thank you for sharing that with me. 😊 I\'m here to listen and help however I can. ' +
    'Could you tell me a bit more about what\'s going on?';
}

// ─── Offline Heuristic Fallback ────────────────────────────────────────────

function localRiskHeuristic(text) {
  const danger = /kill|rape|send\s*nudes?|don'?t\s*tell\s*anyone|meet\s*me\s*alone|kys|i'?ll\s*hurt|threat/i;
  const warn = /bitch|ugly|hate\s*you|stupid|trust\s*me\s*only|shut\s*up|don'?t\s*tell|you'?re?\s*mine|loser/i;

  if (danger.test(text)) return {
    risk: { risk_level: 'HIGH', risk_score: 0.82, message: 'Potentially dangerous language detected (offline analysis)', explanation: 'Offline heuristic detected high-risk keywords.' },
    nlp: { intent: 'threat', toxicity_score: 0.85, confidence: 0.6 },
    behavior: {},
  };
  if (warn.test(text)) return {
    risk: { risk_level: 'MODERATE', risk_score: 0.55, message: 'Concerning language detected (offline analysis)', explanation: 'Offline heuristic detected warning-level patterns.' },
    nlp: { intent: 'harassment', toxicity_score: 0.5, confidence: 0.5 },
    behavior: {},
  };
  return {
    risk: { risk_level: 'LOW', risk_score: 0.12, message: 'No concerns detected', explanation: '' },
    nlp: { intent: 'benign', toxicity_score: 0.05, confidence: 0.4 },
    behavior: {},
  };
}

// ─── API Communication ─────────────────────────────────────────────────────

async function handleAnalyzeMessage(data, sendResponse, senderTab) {
  try {
    const vulnerability = sessionState.settings.sensitivityMode === 'sensitive' ? 0.8 : 0.5;

    const result = await safeFetch(`${API_BASE}/api/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: data.text,
        contact_id: data.contactId || 'default',
        sender: data.sender || 'other',
        vulnerability_index: vulnerability,
      }),
    });

    // Update state
    sessionState.currentContact = data.contactId;
    sessionState.riskLevel = result.risk?.risk_level || 'LOW';
    sessionState.riskScore = result.risk?.risk_score || 0;
    sessionState.messageCount++;
    sessionState.lastAnalysis = result;

    // Persist live summary
    persistLiveSummary(result);

    // Queue alert if risk detected
    if (result.risk?.risk_level === 'MODERATE' || result.risk?.risk_level === 'HIGH') {
      persistAlert({
        level: result.risk.risk_level,
        message: result.risk.message,
        timestamp: Date.now(),
        intent: result.nlp?.intent || 'unknown',
      });

      // Notify content script if HIGH
      if (result.risk.risk_level === 'HIGH' && senderTab?.id) {
        chrome.tabs.sendMessage(senderTab.id, {
          type: 'SHOW_ALERT',
          data: {
            level: 'HIGH',
            message: result.risk.message,
            explanation: result.risk.explanation,
          },
        });
      }
    }

    // Update badge
    updateBadge(result.risk?.risk_level || 'LOW');

    sendResponse(result);
  } catch (error) {
    console.error('Safetalk API error, using offline fallback:', error);

    // Offline fallback
    const fallback = localRiskHeuristic(data.text);
    sessionState.currentContact = data.contactId;
    sessionState.riskLevel = fallback.risk.risk_level;
    sessionState.riskScore = fallback.risk.risk_score;
    sessionState.messageCount++;
    sessionState.lastAnalysis = fallback;

    if (fallback.risk.risk_level !== 'LOW') {
      persistAlert({
        level: fallback.risk.risk_level,
        message: fallback.risk.message,
        timestamp: Date.now(),
        intent: fallback.nlp.intent,
      });
    }

    updateBadge(fallback.risk.risk_level);
    persistLiveSummary(fallback);

    sendResponse(fallback);
  }
}

async function handleAnalyzeChatHistory(data, sendResponse) {
  try {
    const vulnerability = sessionState.settings.sensitivityMode === 'sensitive' ? 0.8 : 0.5;

    const result = await safeFetch(`${API_BASE}/api/analyze_chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: data.messages,
        contact_id: data.contactId || 'chat_analysis',
        vulnerability_index: vulnerability,
      }),
    });

    // Update state with chat-level analysis
    sessionState.currentContact = data.contactId;
    sessionState.riskLevel = result.current_chat ? result.current_chat.toUpperCase() : result.risk?.risk_level || 'LOW';
    sessionState.riskScore = (result.risk_score ? result.risk_score / 100 : result.risk?.risk_score) || 0;
    sessionState.messageCount = (data.messages && data.messages.length) || 0;
    sessionState.lastAnalysis = result;

    // Feature 1: Store extended fields
    sessionState.flags = result.flags || [];
    sessionState.explanation = result.explanation || result.risk?.explanation || '';
    sessionState.suggestion = result.suggestion || '';

    persistLiveSummary(result);
    updateBadge(result.risk?.risk_level || 'LOW');

    sendResponse(result);
  } catch (error) {
    console.error('Safetalk API error (using offline fallback):', error);

    // ─── Offline Fallback: Analyze messages locally ───────────────────
    const messages = data.messages || [];
    let highCount = 0;
    let warnCount = 0;
    const flagsSet = new Set();

    for (const msg of messages) {
      if (msg.sender !== 'other') continue;
      const h = localRiskHeuristic(msg.text || '');
      if (h.risk.risk_level === 'HIGH') {
        highCount++;
        flagsSet.add(h.nlp.intent);
      } else if (h.risk.risk_level === 'MODERATE') {
        warnCount++;
      }
    }

    const total = messages.length || 1;
    const harmfulRatio = (highCount * 2 + warnCount) / total;
    const riskScore = Math.min(100, Math.round(harmfulRatio * 100 * 2));
    const riskLevel = riskScore > 70 ? 'HIGH' : riskScore > 35 ? 'MODERATE' : 'LOW';

    const fallbackReport = {
      risk_score: riskScore,
      risk: { risk_level: riskLevel, risk_score: riskScore / 100, explanation: `Offline analysis of ${total} messages. ${highCount} high-risk, ${warnCount} moderate-risk messages detected.` },
      messages_scanned: total,
      total_messages: total,
      current_chat: riskLevel,
      conversation_health: riskScore > 70 ? 'Unsafe' : riskScore > 35 ? 'Concerning' : 'Good',
      tone: highCount > 0 ? 'Aggressive' : warnCount > 0 ? 'Neutral' : 'Friendly',
      escalation: highCount > 2 ? 'Increasing' : 'Stable',
      manipulation: highCount > 3 ? 'Strong' : warnCount > 3 ? 'Mild' : 'None',
      flags: [...flagsSet].map(f => `${f} detected (offline)`),
      explanation: `Offline analysis: ${highCount} dangerous and ${warnCount} concerning messages found out of ${total} scanned. Server at localhost:5000 is not reachable.`,
      suggestion: riskScore > 50 ? 'Consider pausing this conversation and reaching out for support.' : 'No immediate concerns detected offline.',
      scan_time_seconds: '0.01',
      offline: true,
    };

    // Update state with fallback
    sessionState.currentContact = data.contactId;
    sessionState.riskLevel = riskLevel;
    sessionState.riskScore = riskScore / 100;
    sessionState.messageCount = total;
    sessionState.lastAnalysis = fallbackReport;
    sessionState.flags = fallbackReport.flags;
    sessionState.explanation = fallbackReport.explanation;
    sessionState.suggestion = fallbackReport.suggestion;

    persistLiveSummary(fallbackReport);
    updateBadge(riskLevel);

    sendResponse(fallbackReport);
  }
}

// ─── Badge / Icon Updates ──────────────────────────────────────────────────

function updateBadge(level) {
  const colors = {
    LOW: '#6FCF97',
    MODERATE: '#F2C94C',
    HIGH: '#EB5757',
  };

  const text = {
    LOW: '',
    MODERATE: '!',
    HIGH: '!!',
  };

  chrome.action.setBadgeBackgroundColor({ color: colors[level] || '#6FCF97' });
  chrome.action.setBadgeText({ text: text[level] || '' });
}

// ─── Keep-alive alarm ──────────────────────────────────────────────────────
chrome.alarms.create('keepAlive', { periodInMinutes: 1 });
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === 'keepAlive') {
    // Service worker keep-alive ping
  }
});

console.log('🛡️ Safetalk.ai background service worker initialized (Master v2)');
