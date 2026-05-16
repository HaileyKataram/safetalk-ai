/**
 * Safetalk.ai — Content Script (WhatsApp Web / Instagram)
 * ===================================================================
 * Master Prompt v2 — All 5 Features Implemented
 *
 * FEATURE 1: Chat Open → Full Analysis Dashboard
 * FEATURE 2: Live Monitoring → Tiered Warning Popups
 * FEATURE 3: Bad Word Detection → Threshold Tracking + Highlight
 * FEATURE 4: Threshold Cross → Suggestion Panel
 * FEATURE 5: AI Counselor → Inline Chat Bubble
 */

(() => {
  'use strict';

  // ─── Config ────────────────────────────────────────────────────────────
  const CONFIG = {
    POLL_INTERVAL: 2000,       // Check for new messages every 2s
    CHAT_OPEN_DELAY: 1500,     // Delay before analyzing opened chat
    MAX_HISTORY_MESSAGES: 500, // Max messages to analyze from history
    MIN_TEXT_LENGTH: 3,        // Minimum text length to analyze
    BAD_WORD_THRESHOLD: 0,     // 0 = every bad word triggers (user-configurable)
    RISK_THRESHOLD: 70,        // Risk score (0-100) that triggers suggestion panel
  };

  // ─── Platform Detection ────────────────────────────────────────────────
  const PLATFORM = detectPlatform();

  function detectPlatform() {
    const url = window.location.hostname;
    if (url.includes('whatsapp')) return 'whatsapp';
    if (url.includes('instagram')) return 'instagram';
    if (url.includes('localhost') || url.includes('127.0.0.1')) return 'whatsapp';
    return 'unknown';
  }

  // ─── DOM Selectors per platform ────────────────────────────────────────
  const SELECTORS = {
    whatsapp: {
      messageContainer: '#main, div[data-testid="conversation-panel-wrapper"], div[role="main"]',
      messageRow: 'div[role="row"], div.message-in, div.message-out',
      messageText: 'span.selectable-text span, span.selectable-text, span.copyable-text, span[dir="ltr"], div.copyable-text',
      incomingMsg: 'div.message-in, div[data-id^="false_"], div.focusable-list-item:not(:has(div.message-out))',
      outgoingMsg: 'div.message-out, div[data-id^="true_"]',
      contactName: 'header span[dir="auto"], header span[title], header .emoji-texttt',
      chatList: 'div[aria-label="Chat list"] > div, #pane-side div[role="listitem"]',
      chatInput: 'div[contenteditable="true"][data-tab="10"], footer div[contenteditable="true"], div[title="Type a message"], div[role="textbox"]',
    },
    instagram: {
      messageContainer: 'div[role="main"]',
      messageRow: 'div[class*="message"]',
      messageText: 'div[class*="message"] span',
      incomingMsg: 'div[class*="message"]',
      contactName: 'header a[role="link"]',
      chatInput: 'div[contenteditable="true"], textarea',
    },
  };

  const sel = SELECTORS[PLATFORM] || SELECTORS.whatsapp;

  // ─── Bad Word Pattern ──────────────────────────────────────────────────
  const BAD_WORD_REGEX = /(fuck|f\*\*\*|bitch|b\*\*\*\*|slut|whore|kill|rape|nudes?|die|kys|retard|fck|s3x|stupid|idiot|dumb|ugly|hate|loser|bastard|ass|dick|pussy|shit|cunt|damn|stfu|wtf|moron|p1c|s3nd)/gi;

  // ─── State ─────────────────────────────────────────────────────────────
  let lastMessageCount = 0;
  let currentContactId = null;
  let processedMessages = new Set();
  let isAnalyzing = false;
  let pollIntervalId = null;
  let chatObserver = null;
  let counselorChatOpen = false;
  let counselorMessages = [];
  let currentRiskScore = 0;
  let suggestionPanelShown = false;

  // ─── Bad Word Tracker (Feature 3) ──────────────────────────────────────
  const badWordTracker = {
    counts: {},  // per-contact bad word counts

    track(contactId, text) {
      const matches = text.match(BAD_WORD_REGEX);
      if (!matches) return { detected: false, count: 0, words: [] };

      if (!this.counts[contactId]) this.counts[contactId] = 0;
      this.counts[contactId] += matches.length;

      // Persist count to background
      safeSendMessage({
        type: 'BAD_WORD_COUNT',
        data: { contactId, totalCount: this.counts[contactId], newWords: matches },
      });

      return {
        detected: true,
        count: matches.length,
        totalCount: this.counts[contactId],
        words: [...new Set(matches.map(w => w.toLowerCase()))],
      };
    },

    getCount(contactId) {
      return this.counts[contactId] || 0;
    },

    shouldEscalate(contactId) {
      // Load threshold from settings or use default
      const threshold = CONFIG.BAD_WORD_THRESHOLD;
      return this.getCount(contactId) > threshold;
    },

    reset(contactId) {
      if (contactId) {
        delete this.counts[contactId];
      } else {
        this.counts = {};
      }
    },
  };

  // ─── Initialize ────────────────────────────────────────────────────────
  console.log(`🛡️ Safetalk.ai content script loaded on ${PLATFORM}`);
  init();

  function isExtensionValid() {
    try {
      if (typeof chrome === 'undefined' || !chrome.runtime || !chrome.runtime.id) {
        throw new Error("Invalidated Context");
      }
      return true;
    } catch (e) {
      cleanupExtensionContext();
      return false;
    }
  }

  let isContextInvalidated = false;

  function cleanupExtensionContext() {
    if (isContextInvalidated) return;
    isContextInvalidated = true;
    console.log('🛡️ Safetalk.ai: Extension context updated. Content script suspended until page reload.');
    if (pollIntervalId) {
      clearInterval(pollIntervalId);
      pollIntervalId = null;
    }
    if (chatObserver) {
      chatObserver.disconnect();
      chatObserver = null;
    }
    isAnalyzing = false;
  }

  function safeSendMessage(message, callback) {
    if (!isExtensionValid()) {
      if (callback) callback({ error: 'Extension context invalidated' });
      return;
    }
    try {
      chrome.runtime.sendMessage(message, (response) => {
        if (chrome.runtime.lastError) {
          const errMsg = chrome.runtime.lastError.message;
          if (errMsg.includes('Extension context invalidated')) {
            cleanupExtensionContext();
          } else {
            console.warn('🛡️ Safetalk.ai: sendMessage error:', errMsg);
          }
          if (callback) callback({ error: errMsg });
          return;
        }
        if (callback) callback(response);
      });
    } catch (err) {
      if (err.message && err.message.includes('Extension context invalidated')) {
        cleanupExtensionContext();
      } else {
        console.warn('🛡️ Safetalk.ai: safeSendMessage exception:', err);
      }
      if (callback) callback({ error: err.message });
    }
  }

  function init() {
    if (PLATFORM === 'unknown') {
      console.log('🛡️ Safetalk.ai: Unknown platform, content script idle.');
      return;
    }

    chrome.storage.local.get(['safetalk_settings'], (result) => {
      const settings = result.safetalk_settings || {};
      const platforms = settings.platforms || {};

      if (platforms[PLATFORM] === false) {
        console.log(`🛡️ Safetalk.ai: ${PLATFORM} monitoring disabled by settings`);
        return;
      }

      if (settings.scanEnabled === false) {
        console.log('🛡️ Safetalk.ai: Scanning disabled globally');
        return;
      }

      // Load user-configurable threshold
      if (typeof settings.badWordThreshold === 'number') {
        CONFIG.BAD_WORD_THRESHOLD = settings.badWordThreshold;
      }

      observeChatChanges();
      pollIntervalId = setInterval(scanForNewMessages, CONFIG.POLL_INTERVAL);

      // Feature 5: Show counselor bubble
      showCounselorBubble();

      // Feature 7: Live typing interceptor
      initTypingListener();
    });
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE 7: LIVE TYPING INTERCEPTOR
  // ═══════════════════════════════════════════════════════════════════════

  function initTypingListener() {
    let typingTimer = null;
    let attachedInput = null;

    setInterval(() => {
      if (!isExtensionValid()) return;
      const inputEl = document.querySelector(sel.chatInput);
      if (inputEl && inputEl !== attachedInput) {
        attachedInput = inputEl;
        inputEl.addEventListener('input', (e) => {
          clearTimeout(typingTimer);
          const text = e.target.innerText || e.target.value;
          if (!text || text.length < CONFIG.MIN_TEXT_LENGTH) return;
          
          typingTimer = setTimeout(() => {
            const h = localRiskHeuristic(text);
            if (h.risk.risk_level === 'HIGH' || h.risk.risk_level === 'MODERATE') {
              showTypingWarning();
            } else {
              hideTypingWarning();
            }
          }, 1000); // 1s debounce
        });
      }
    }, 2000);
  }

  function showTypingWarning() {
    if (document.getElementById('safetalk-typing-warning')) return;
    const warning = document.createElement('div');
    warning.id = 'safetalk-typing-warning';
    warning.innerHTML = `⚠️ This message may be unsafe to send.`;
    warning.style.cssText = `
      position: absolute;
      bottom: 60px;
      left: 50%;
      transform: translateX(-50%);
      background: #ffecb3;
      color: #b30000;
      padding: 10px 15px;
      border-radius: 8px;
      box-shadow: 0 4px 6px rgba(0,0,0,0.1);
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      z-index: 1000;
      border: 1px solid #ffe082;
      animation: popIn 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275) forwards;
    `;
    const inputEl = document.querySelector(sel.chatInput);
    if (inputEl && inputEl.parentElement) {
      inputEl.parentElement.style.position = 'relative';
      inputEl.parentElement.appendChild(warning);
    }
  }

  function hideTypingWarning() {
    const warning = document.getElementById('safetalk-typing-warning');
    if (warning) warning.remove();
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE 1: PAST CHAT ANALYSIS (when user opens a chat)
  // ═══════════════════════════════════════════════════════════════════════

  function observeChatChanges() {
    let chatChangeTimer = null;
    let urlSnapshot = window.location.href;

    chatObserver = new MutationObserver((mutations) => {
      if (!isExtensionValid()) return;

      if (window.location.href !== urlSnapshot) {
        urlSnapshot = window.location.href;
        currentContactId = null;
        processedMessages.clear();
        suggestionPanelShown = false;
      }

      for (const mutation of mutations) {
        if (mutation.type === 'childList' && mutation.addedNodes.length > 0) {
          const mainPanel = document.querySelector(sel.messageContainer);
          if (mainPanel) {
            clearTimeout(chatChangeTimer);
            chatChangeTimer = setTimeout(() => analyzeOpenedChat(), CONFIG.CHAT_OPEN_DELAY);
          }
        }
      }
    });

    const target = document.querySelector('#app') || document.querySelector('#main') || document.body;
    chatObserver.observe(target, { childList: true, subtree: true });
  }

  function analyzeOpenedChat() {
    if (isAnalyzing) return;
    isAnalyzing = true;

    if (!isExtensionValid()) {
      isAnalyzing = false;
      return;
    }

    try {
      const contactName = getContactName();
      const contactId = contactName ? contactName.replace(/\s+/g, '_').toLowerCase() : 'unknown';

      console.log(`🛡️ Safetalk.ai: Polling chat for "${contactName || 'unknown'}"`);

      const messages = scrapeMessages();

      if (messages.length === 0) {
        console.log(`🛡️ Safetalk.ai: 0 messages found for "${contactName}". Waiting for chat to render.`);
        isAnalyzing = false;
        return;
      }

      if (contactId === currentContactId) {
        isAnalyzing = false;
        return;
      }

      currentContactId = contactId;
      processedMessages.clear();
      badWordTracker.reset(contactId);
      suggestionPanelShown = false;
      lastMessageCount = document.querySelectorAll(sel.messageRow).length;

      console.log(`🛡️ Safetalk.ai: Analyzing ${messages.length} messages for "${contactName}"`);

      safeSendMessage(
        {
          type: 'ANALYZE_CHAT_HISTORY',
          data: {
            contactId: contactId,
            messages: messages,
          },
        },
        (response) => {
          if (response && response.risk) {
            handleChatReport(response, contactName);
          } else if (response && response.error) {
            console.warn('Safetalk.ai: API error, attempting offline analysis:', response.error);
            // Build minimal local report from scraped messages
            showOfflineDashboard(contactName, messages);
          } else {
            console.warn('Safetalk.ai: No response received from background');
          }
          isAnalyzing = false;
        }
      );
    } catch (err) {
      console.error('Safetalk.ai chat analysis error:', err);
      if (err.message && err.message.includes('Extension context invalidated')) {
        cleanupExtensionContext();
      }
      isAnalyzing = false;
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE 2: LIVE MESSAGE MONITORING
  // ═══════════════════════════════════════════════════════════════════════

  function scanForNewMessages() {
    if (!isExtensionValid()) return;
    try {
      const msgElements = document.querySelectorAll(sel.messageRow);
      if (msgElements.length === lastMessageCount) return;

      const newMsgs = Array.from(msgElements).slice(lastMessageCount);
      lastMessageCount = msgElements.length;

      for (const el of newMsgs) {
        const textEl = el.querySelector(sel.messageText || 'span');
        if (!textEl) continue;

        const text = textEl.textContent.trim();
        if (text.length < CONFIG.MIN_TEXT_LENGTH) continue;

        const msgId = generateMsgId(text, el);
        if (processedMessages.has(msgId)) continue;
        processedMessages.add(msgId);

        const isIncoming = el.matches(sel.incomingMsg);
        if (!isIncoming) continue;

        // Feature 3: Bad Word Detection (every match triggers)
        const badResult = badWordTracker.track(currentContactId || 'default', text);
        if (badResult.detected) {
          highlightMessage(el, 'moderate');
          showBadWordToast(badResult.words, badResult.totalCount);

          // Check threshold escalation
          if (badWordTracker.shouldEscalate(currentContactId || 'default')) {
            highlightMessage(el, 'high');
            // Feature 4: Check if we should show suggestion panel
            checkThresholdCross(badResult.totalCount);
          }
        }

        // Send for live analysis
        safeSendMessage(
          {
            type: 'ANALYZE_MESSAGE',
            data: {
              text: text,
              contactId: currentContactId || 'default',
              sender: 'other',
            },
          },
          (response) => {
            if (response && !response.error) {
              handleLiveResult(response, el, text);
            }
          }
        );
      }
    } catch (err) {
      if (err.message && err.message.includes('Extension context invalidated')) {
        cleanupExtensionContext();
      } else {
        console.warn('🛡️ Safetalk.ai: scanForNewMessages error:', err);
      }
    }
  }

  // ─── DOM Scraping ──────────────────────────────────────────────────────

  function scrapeMessages() {
    const messages = [];
    const elements = document.querySelectorAll(sel.messageRow);
    const limit = Math.min(elements.length, CONFIG.MAX_HISTORY_MESSAGES);
    const startIdx = Math.max(0, elements.length - limit);

    for (let i = startIdx; i < elements.length; i++) {
      const el = elements[i];
      const textEl = el.querySelector(sel.messageText || 'span');
      if (!textEl) continue;

      const text = textEl.textContent.trim();
      if (text.length < CONFIG.MIN_TEXT_LENGTH) continue;

      const isIncoming = el.matches(sel.incomingMsg);

      // Feature 3: Bad Word Detection on history load
      if (isIncoming) {
        const badResult = badWordTracker.track(currentContactId || 'default', text);
        if (badResult.detected) {
          highlightMessage(el, 'moderate');
        }
      }

      let timestamp = null;
      const preText = el.getAttribute('data-pre-plain-text');
      if (preText) {
        const match = preText.match(/\[(\d+:\d+,?\s*\d+\/\d+\/\d+)\]/);
        if (match) timestamp = match[1];
      }

      messages.push({
        text: text,
        sender: isIncoming ? 'other' : 'user',
        timestamp: timestamp || new Date().toISOString(),
      });
    }

    return messages;
  }

  function getContactName() {
    const el = document.querySelector(sel.contactName);
    return el ? el.textContent.trim() : null;
  }

  function generateMsgId(text, element) {
    return `${text.substring(0, 30)}_${element.getBoundingClientRect().top}`;
  }

  // ─── Result Handlers ───────────────────────────────────────────────────

  function handleChatReport(report, contactName) {
    const risk = report.risk;
    if (!risk) return;

    const riskScore = report.risk_score || Math.round((risk.risk_score || 0) * 100);
    currentRiskScore = riskScore;

    console.log(
      `🛡️ Safetalk.ai Chat Report: ${contactName}`,
      `| Risk: ${risk.risk_level} (${riskScore})`,
      `| Messages: ${report.total_messages || report.messages_scanned || 0}`,
      `| Harmful: ${report.summary?.harmful_message_count || 0}`
    );

    // Show the full dashboard for any report
    if (!isExtensionValid()) return;
    chrome.storage.local.get(['safetalk_muted'], (result) => {
      if (result.safetalk_muted) return;
      showChatReportDashboard(report, contactName);

      // Feature 4: Check threshold cross
      if (riskScore > CONFIG.RISK_THRESHOLD) {
        checkThresholdCross(riskScore);
      }
    });
  }

  function handleLiveResult(result, element, text) {
    const risk = result.risk;
    if (!risk) return;

    const riskScore = Math.round((risk.risk_score || 0) * 100);
    currentRiskScore = Math.max(currentRiskScore, riskScore);

    if (risk.risk_level === 'HIGH') {
      highlightMessage(element, 'high');
      if (!isExtensionValid()) return;
      chrome.storage.local.get(['safetalk_muted'], (result2) => {
        if (result2.safetalk_muted) return;
        showWarningNudge(risk, text);
        // Feature 4: Auto-show suggestion panel on HIGH
        checkThresholdCross(riskScore);
      });
    } else if (risk.risk_level === 'MODERATE') {
      highlightMessage(element, 'moderate');
      if (!isExtensionValid()) return;
      chrome.storage.local.get(['safetalk_muted'], (result2) => {
        if (result2.safetalk_muted) return;
        showWarningNudge(risk, text);
      });
    } else if (risk.risk_level === 'LOW' && result.nlp && result.nlp.intent !== 'benign' && result.nlp.toxicity_score > 0.3) {
      if (!isExtensionValid()) return;
      chrome.storage.local.get(['safetalk_muted'], (result2) => {
        if (result2.safetalk_muted) return;
        showWarningNudge(risk, text);
      });
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE 1 UI: CHAT REPORT DASHBOARD
  // ═══════════════════════════════════════════════════════════════════════

  function showChatReportDashboard(report, contactName) {
    const existing = document.getElementById('safetalk-dashboard');
    if (existing) existing.remove();

    const riskScore = report.risk_score || Math.round((report.risk?.risk_score || 0) * 100);
    const messagesScanned = report.messages_scanned || report.total_messages || 0;
    const currentChat = report.current_chat || report.risk?.risk_level || 'Low';
    const convHealth = report.conversation_health || 'Good';
    const tone = report.tone || 'Neutral';
    const escalation = report.escalation || 'Stable';
    const manipulation = report.manipulation || 'None';
    const flags = report.flags || [];
    const explanation = report.explanation || report.risk?.explanation || '';
    const suggestion = report.suggestion || '';
    const scanTime = report.scan_time_seconds || '—';

    // Map risk level to CSS class
    const riskClass = currentChat.toLowerCase().includes('high') ? 'danger'
      : currentChat.toLowerCase().includes('moderate') ? 'warn' : 'safe';
    const healthClass = convHealth.toLowerCase().includes('unsafe') ? 'danger'
      : convHealth.toLowerCase().includes('concerning') ? 'warn' : 'safe';

    // Gauge calculation (circle circumference = 2π×45 = 282.74)
    const gaugeOffset = 282.74 * (1 - Math.min(riskScore, 100) / 100);

    // Meter percentages
    const toneMap = { 'Friendly': 10, 'Neutral': 20, 'Aggressive': 75, 'Manipulative': 85 };
    const tonePct = toneMap[tone] || 15;
    const escMap = { 'Stable': 10, 'Increasing': 70, 'Rapid': 95 };
    const escPct = escMap[escalation] || 10;
    const manipMap = { 'None': 5, 'Mild': 45, 'Strong': 85 };
    const manipPct = manipMap[manipulation] || 5;

    const dashboard = document.createElement('div');
    dashboard.id = 'safetalk-dashboard';
    dashboard.className = 'safetalk-dashboard';

    dashboard.innerHTML = `
      <div class="st-dash-header" id="st-dash-toggle">
        <span class="st-dash-header-icon">🛡️</span>
        <div>
          <div class="st-dash-header-title">Safetalk.ai — Chat Analysis</div>
          <div class="st-dash-header-subtitle">${contactName || 'Unknown Contact'}</div>
        </div>
        <span class="st-dash-header-chevron">▼</span>
        <button class="st-dash-header-close" id="st-dash-close">×</button>
      </div>
      <div class="st-dash-body" id="st-dash-body">
        <!-- Risk Gauge + Quick Stats -->
        <div class="st-gauge-row">
          <div class="st-gauge-container">
            <svg class="st-gauge-svg" viewBox="0 0 100 100">
              <circle class="st-gauge-bg" cx="50" cy="50" r="45" />
              <circle class="st-gauge-fill ${riskClass}" cx="50" cy="50" r="45"
                style="stroke-dashoffset: ${gaugeOffset}" />
            </svg>
            <div class="st-gauge-center">
              <div class="st-gauge-score">${riskScore}</div>
              <div class="st-gauge-label">Risk Score</div>
            </div>
          </div>
          <div class="st-stats-grid">
            <div class="st-stat-row">
              <span class="st-stat-label">Messages Scanned</span>
              <span class="st-stat-value">${messagesScanned}</span>
            </div>
            <div class="st-stat-row">
              <span class="st-stat-label">Scan Speed</span>
              <span class="st-stat-value">${scanTime}s</span>
            </div>
            <div class="st-stat-row">
              <span class="st-stat-label">Current Chat</span>
              <span class="st-stat-value"><span class="st-risk-badge ${riskClass}">${currentChat}</span></span>
            </div>
            <div class="st-stat-row">
              <span class="st-stat-label">Health</span>
              <span class="st-stat-value ${healthClass}">${convHealth}</span>
            </div>
          </div>
        </div>

        <!-- Conversation Health Meters -->
        <div class="st-section">
          <div class="st-section-title"><span class="st-section-title-icon">📊</span> Conversation Health</div>
          <div class="st-meter-group">
            <div class="st-meter">
              <span class="st-meter-label">Tone</span>
              <div class="st-meter-track">
                <div class="st-meter-fill ${tonePct > 60 ? 'danger' : tonePct > 30 ? 'warn' : ''}" style="width: ${tonePct}%"></div>
              </div>
              <span class="st-meter-value">${tone}</span>
            </div>
            <div class="st-meter">
              <span class="st-meter-label">Escalation</span>
              <div class="st-meter-track">
                <div class="st-meter-fill ${escPct > 60 ? 'danger' : escPct > 30 ? 'warn' : ''}" style="width: ${escPct}%"></div>
              </div>
              <span class="st-meter-value">${escalation}</span>
            </div>
            <div class="st-meter">
              <span class="st-meter-label">Manipulation</span>
              <div class="st-meter-track">
                <div class="st-meter-fill ${manipPct > 60 ? 'danger' : manipPct > 30 ? 'warn' : ''}" style="width: ${manipPct}%"></div>
              </div>
              <span class="st-meter-value">${manipulation}</span>
            </div>
          </div>
        </div>

        <!-- Risk Flags -->
        <div class="st-section">
          <div class="st-section-title"><span class="st-section-title-icon">🚩</span> Risk Indicators</div>
          <div class="st-flags">
            ${flags.length > 0
              ? flags.map(f => `<span class="st-flag"><span class="st-flag-icon">⚠️</span>${escapeHtml(f)}</span>`).join('')
              : '<span class="st-no-flags">✅ No risk indicators detected</span>'
            }
          </div>
        </div>

        <!-- Explanation -->
        ${explanation ? `
        <div class="st-section">
          <div class="st-section-title"><span class="st-section-title-icon">💡</span> Analysis</div>
          <div class="st-explanation">${escapeHtml(explanation)}</div>
        </div>
        ` : ''}

        <!-- Suggestion -->
        ${suggestion && suggestion !== 'No action' ? `
        <div class="st-section">
          <div class="st-suggestion">
            <span class="st-suggestion-icon">💬</span>
            <span class="st-suggestion-text">${escapeHtml(suggestion)}</span>
          </div>
        </div>
        ` : ''}
      </div>
    `;

    document.body.appendChild(dashboard);

    // Toggle collapse/expand
    document.getElementById('st-dash-toggle').addEventListener('click', (e) => {
      if (e.target.id === 'st-dash-close' || e.target.closest('#st-dash-close')) return;
      dashboard.classList.toggle('collapsed');
    });

    // Close button
    document.getElementById('st-dash-close').addEventListener('click', () => dashboard.remove());
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE 2 UI: TIERED WARNING NUDGES
  // ═══════════════════════════════════════════════════════════════════════

  function showWarningNudge(risk, text) {
    const existing = document.getElementById('safetalk-nudge');
    if (existing) existing.remove();

    const nudge = document.createElement('div');
    nudge.id = 'safetalk-nudge';

    const level = (risk.risk_level || 'LOW').toUpperCase();

    // Exact copy from Master Prompt spec
    const tierConfig = {
      LOW: {
        cls: 'safetalk-nudge-low',
        icon: '🟢',
        title: 'Stay Aware',
        message: 'That message may be a bit harsh. Stay aware.',
      },
      MODERATE: {
        cls: 'safetalk-nudge-moderate',
        icon: '🟡',
        title: 'Boundary Check',
        message: 'This message may be crossing a boundary. You deserve respectful communication.',
      },
      HIGH: {
        cls: 'safetalk-nudge-high',
        icon: '🔴',
        title: 'Safety Alert',
        message: 'This message may be unsafe or manipulative. Consider pausing or seeking support.',
      },
    };

    const tier = tierConfig[level] || tierConfig.LOW;

    nudge.className = `safetalk-nudge ${tier.cls}`;

    nudge.innerHTML = `
      <div class="safetalk-nudge-header">
        <span class="safetalk-nudge-icon">${tier.icon}</span>
        <span class="safetalk-nudge-title">${tier.title}</span>
        <button class="safetalk-nudge-close" onclick="this.closest('#safetalk-nudge').remove()">×</button>
      </div>
      <p class="safetalk-nudge-message">${tier.message}</p>
      <div class="safetalk-nudge-actions">
        <button class="safetalk-btn safetalk-btn-primary" onclick="document.getElementById('safetalk-nudge').remove()">
          I'm okay
        </button>
        <button class="safetalk-btn safetalk-btn-secondary" id="st-nudge-support">
          Get Support
        </button>
      </div>
    `;

    document.body.appendChild(nudge);

    // Get Support opens counselor inline
    nudge.querySelector('#st-nudge-support').addEventListener('click', () => {
      nudge.remove();
      toggleCounselorChat(true);
    });

    // Auto-dismiss for LOW/MODERATE after 10s
    if (level !== 'HIGH') {
      setTimeout(() => { if (nudge.parentElement) nudge.remove(); }, 10000);
    }
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE 3 UI: BAD WORD TOAST
  // ═══════════════════════════════════════════════════════════════════════

  function showBadWordToast(words, totalCount) {
    if (!isExtensionValid()) return;
    chrome.storage.local.get(['safetalk_muted'], (result) => {
      if (result.safetalk_muted) return;

      // Remove existing toast
      const existing = document.getElementById('safetalk-badword-toast');
      if (existing) existing.remove();

      const toast = document.createElement('div');
      toast.id = 'safetalk-badword-toast';
      toast.className = 'safetalk-badword-toast';

      toast.innerHTML = `
        <span class="safetalk-badword-toast-icon">⚠️</span>
        <span class="safetalk-badword-toast-text">
          <strong>Harmful language detected.</strong> This message contains language that may be hurtful.
          ${totalCount > 1 ? `<br>Total detected: <strong>${totalCount}</strong> instances in this chat.` : ''}
        </span>
        <button class="safetalk-badword-toast-close" onclick="this.closest('#safetalk-badword-toast').remove()">×</button>
      `;

      document.body.appendChild(toast);

      // Auto-dismiss after 5s
      setTimeout(() => { if (toast.parentElement) toast.remove(); }, 5000);
    });
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE 4 UI: THRESHOLD CROSS SUGGESTION PANEL
  // ═══════════════════════════════════════════════════════════════════════

  function checkThresholdCross(score) {
    if (suggestionPanelShown) return;

    const shouldShow = score > CONFIG.RISK_THRESHOLD
      || badWordTracker.getCount(currentContactId || 'default') > 3;

    if (!shouldShow) return;

    suggestionPanelShown = true;

    if (!isExtensionValid()) return;
    chrome.storage.local.get(['safetalk_muted'], (result) => {
      if (result.safetalk_muted) return;
      showSuggestionPanel();
    });
  }

  function showSuggestionPanel() {
    // Remove existing
    const existingOverlay = document.getElementById('safetalk-suggestion-overlay');
    const existingPanel = document.getElementById('safetalk-suggestion-panel');
    if (existingOverlay) existingOverlay.remove();
    if (existingPanel) existingPanel.remove();

    // Create overlay
    const overlay = document.createElement('div');
    overlay.id = 'safetalk-suggestion-overlay';
    overlay.className = 'safetalk-suggestion-overlay';
    overlay.addEventListener('click', () => dismissSuggestionPanel());

    // Create panel
    const panel = document.createElement('div');
    panel.id = 'safetalk-suggestion-panel';
    panel.className = 'safetalk-suggestion-panel';

    panel.innerHTML = `
      <div class="st-panel-header">
        <span class="st-panel-header-icon">🚨</span>
        <div class="st-panel-header-text">
          <div class="st-panel-header-title">Safety Checkpoint</div>
          <div class="st-panel-header-subtitle">Risk threshold has been crossed. Here are your options.</div>
        </div>
        <button class="st-panel-close" id="st-panel-close">×</button>
      </div>
      <div class="st-panel-body">
        <p class="st-panel-message">
          We've detected patterns that may indicate this conversation is becoming unsafe.
          You're in control — here are some options to consider. No pressure, no judgment.
        </p>
        <div class="st-panel-actions">
          <button class="st-panel-action" id="st-action-boundaries">
            <span class="st-panel-action-icon">🛡️</span>
            <span class="st-panel-action-label">Set Boundaries</span>
            <span class="st-panel-action-desc">Learn how to establish healthy limits</span>
          </button>
          <button class="st-panel-action" id="st-action-pause">
            <span class="st-panel-action-icon">⏸️</span>
            <span class="st-panel-action-label">Pause Conversation</span>
            <span class="st-panel-action-desc">Take a break — your peace matters</span>
          </button>
          <button class="st-panel-action" id="st-action-block">
            <span class="st-panel-action-icon">🚫</span>
            <span class="st-panel-action-label">Block This Person</span>
            <span class="st-panel-action-desc">You don't owe anyone your time</span>
          </button>
          <button class="st-panel-action counselor-action" id="st-action-counselor">
            <span class="st-panel-action-icon">🤖</span>
            <span class="st-panel-action-label">Talk to AI Counselor</span>
            <span class="st-panel-action-desc">Get trauma-informed support now</span>
          </button>
        </div>
      </div>
      <div class="st-panel-footer">
        <span class="st-panel-footer-text">🔒 Your choices are private. Safetalk.ai never forces action.</span>
      </div>
    `;

    document.body.appendChild(overlay);
    document.body.appendChild(panel);

    // Action handlers
    document.getElementById('st-panel-close').addEventListener('click', dismissSuggestionPanel);

    document.getElementById('st-action-boundaries').addEventListener('click', () => {
      dismissSuggestionPanel();
      showWarningNudge({
        risk_level: 'MODERATE',
        message: 'Setting boundaries is healthy. Try saying: "I\'m not comfortable with that" or "I need some space." You have every right to do so.'
      }, '');
    });

    document.getElementById('st-action-pause').addEventListener('click', () => {
      dismissSuggestionPanel();
      showWarningNudge({
        risk_level: 'LOW',
        message: 'Taking a break is a sign of strength, not weakness. Step away, breathe, and come back when you feel ready.'
      }, '');
    });

    document.getElementById('st-action-block').addEventListener('click', () => {
      dismissSuggestionPanel();
      const blockMsg = PLATFORM === 'whatsapp'
        ? 'To block on WhatsApp: Open chat → tap the contact name → scroll down → Block. You don\'t owe anyone your time.'
        : 'To block on Instagram: Go to their profile → tap ⋯ → Block. You don\'t owe anyone your time.';
      showWarningNudge({ risk_level: 'LOW', message: blockMsg }, '');
    });

    document.getElementById('st-action-counselor').addEventListener('click', () => {
      dismissSuggestionPanel();
      toggleCounselorChat(true);
    });
  }

  function dismissSuggestionPanel() {
    const overlay = document.getElementById('safetalk-suggestion-overlay');
    const panel = document.getElementById('safetalk-suggestion-panel');
    if (overlay) overlay.remove();
    if (panel) panel.remove();
  }

  // ═══════════════════════════════════════════════════════════════════════
  // FEATURE 5 UI: AI COUNSELOR INLINE CHAT
  // ═══════════════════════════════════════════════════════════════════════

  function showCounselorBubble() {
    if (document.getElementById('safetalk-counselor-bubble')) return;

    const bubble = document.createElement('div');
    bubble.id = 'safetalk-counselor-bubble';
    bubble.className = 'safetalk-counselor-bubble';
    bubble.innerHTML = '🤖';
    bubble.title = 'Talk to AI Counselor';

    bubble.addEventListener('click', () => toggleCounselorChat());

    document.body.appendChild(bubble);
  }

  function toggleCounselorChat(forceOpen = false) {
    const existing = document.getElementById('safetalk-counselor-chat');

    if (existing && !forceOpen) {
      existing.remove();
      counselorChatOpen = false;
      return;
    }

    if (existing) existing.remove();
    counselorChatOpen = true;

    const chat = document.createElement('div');
    chat.id = 'safetalk-counselor-chat';
    chat.className = 'safetalk-counselor-chat';

    chat.innerHTML = `
      <div class="st-chat-header">
        <span class="st-chat-header-icon">🤖</span>
        <div class="st-chat-header-text">
          <div class="st-chat-header-title">AI Counselor</div>
          <div class="st-chat-header-status">Trauma-informed • Confidential</div>
        </div>
        <button class="st-chat-close" id="st-chat-close">×</button>
      </div>
      <div class="st-chat-messages" id="st-chat-messages">
        <div class="st-chat-msg system">🔒 This conversation is private and not stored</div>
      </div>
      <div class="st-chat-input-area">
        <input type="text" class="st-chat-input" id="st-chat-input"
          placeholder="Type your message..." autocomplete="off" />
        <button class="st-chat-send" id="st-chat-send">➤</button>
      </div>
    `;

    document.body.appendChild(chat);

    const msgArea = document.getElementById('st-chat-messages');
    const input = document.getElementById('st-chat-input');
    const sendBtn = document.getElementById('st-chat-send');

    // Close handler
    document.getElementById('st-chat-close').addEventListener('click', () => {
      chat.remove();
      counselorChatOpen = false;
    });

    // Auto-greeting from counselor
    setTimeout(() => {
      addCounselorMessage(msgArea, 'counselor',
        'Hey there! 😊 Welcome to Safetalk. I\'m here to listen and help. ' +
        'How are you feeling? Is there something on your mind you\'d like to talk about?'
      );
    }, 600);

    // If there's elevated risk, include context message
    if (currentRiskScore > 50) {
      setTimeout(() => {
        addCounselorMessage(msgArea, 'system',
          `⚠️ Context: Current chat risk level is ${currentRiskScore > 70 ? 'HIGH' : 'MODERATE'}`
        );
      }, 1200);
    }

    // Send message handler
    function sendMessage() {
      const text = input.value.trim();
      if (!text) return;

      addCounselorMessage(msgArea, 'user', text);
      input.value = '';
      sendBtn.disabled = true;

      // Show typing indicator
      const typing = document.createElement('div');
      typing.className = 'st-typing';
      typing.id = 'st-typing';
      typing.innerHTML = '<div class="st-typing-dot"></div><div class="st-typing-dot"></div><div class="st-typing-dot"></div>';
      msgArea.appendChild(typing);
      msgArea.scrollTop = msgArea.scrollHeight;

      // Send to counselor API via background
      safeSendMessage({
        type: 'COUNSELOR_CHAT',
        data: {
          text: text,
          contactId: currentContactId || 'counselor_inline',
        },
      }, (response) => {
        // Remove typing indicator
        const typingEl = document.getElementById('st-typing');
        if (typingEl) typingEl.remove();
        sendBtn.disabled = false;

        if (response && response.message) {
          addCounselorMessage(msgArea, 'counselor', response.message);

          // Show helplines if provided
          if (response.helplines && response.helplines.length > 0) {
            const helplineText = '📞 Helplines: ' + response.helplines.map(h =>
              `${h.name}: ${h.number}`
            ).join(' | ');
            addCounselorMessage(msgArea, 'system', helplineText);
          }
        } else {
          addCounselorMessage(msgArea, 'counselor',
            'I\'m having trouble connecting right now. Please try again, ' +
            'or visit the full counselor at the Safetalk.ai website for deeper support.'
          );
        }
      });
    }

    sendBtn.addEventListener('click', sendMessage);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') sendMessage();
    });

    // Focus input
    setTimeout(() => input.focus(), 500);
  }

  function addCounselorMessage(container, role, text) {
    const msg = document.createElement('div');
    msg.className = `st-chat-msg ${role}`;
    msg.textContent = text;
    container.appendChild(msg);
    container.scrollTop = container.scrollHeight;

    counselorMessages.push({ role, text });
  }

  // ─── UI Helpers ────────────────────────────────────────────────────────

  function highlightMessage(element, level) {
    // Remove existing highlight classes
    element.classList.remove('safetalk-highlight-moderate', 'safetalk-highlight-high');

    if (level === 'high') {
      element.classList.add('safetalk-highlight-high');
    } else {
      element.classList.add('safetalk-highlight-moderate');
    }
  }

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text || '';
    return div.innerHTML;
  }

  // ─── Offline Dashboard Fallback ──────────────────────────────────────
  function showOfflineDashboard(contactName, messages) {
    let highCount = 0;
    let warnCount = 0;
    const dangerRe = /kill|rape|send\s*nudes?|don'?t\s*tell\s*anyone|meet\s*me\s*alone|kys|i'?ll\s*hurt|threat/i;
    const warnRe = /bitch|ugly|hate\s*you|stupid|trust\s*me\s*only|shut\s*up|don'?t\s*tell|you'?re?\s*mine|loser/i;

    for (const msg of messages) {
      if (msg.sender !== 'other') continue;
      if (dangerRe.test(msg.text)) highCount++;
      else if (warnRe.test(msg.text)) warnCount++;
    }

    const total = messages.length || 1;
    const ratio = (highCount * 2 + warnCount) / total;
    const riskScore = Math.min(100, Math.round(ratio * 100 * 2));
    const riskLevel = riskScore > 70 ? 'HIGH' : riskScore > 35 ? 'MODERATE' : 'LOW';

    const fallbackReport = {
      risk_score: riskScore,
      risk: { risk_level: riskLevel, risk_score: riskScore / 100 },
      messages_scanned: total,
      current_chat: riskLevel,
      conversation_health: riskScore > 70 ? 'Unsafe' : riskScore > 35 ? 'Concerning' : 'Good',
      tone: highCount > 0 ? 'Aggressive' : 'Neutral',
      escalation: highCount > 2 ? 'Increasing' : 'Stable',
      manipulation: 'None',
      flags: highCount > 0 ? ['Harmful language (offline)'] : [],
      explanation: `Offline mode: ${highCount} dangerous and ${warnCount} concerning messages found. Start the server for full AI analysis.`,
      suggestion: riskScore > 50 ? 'Start the Safetalk server for detailed analysis.' : 'No concerns detected offline.',
      scan_time_seconds: '0.01',
    };

    handleChatReport(fallbackReport, contactName + ' (offline)');
  }
})();

