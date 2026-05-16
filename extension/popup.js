/**
 * Safetalk.ai — Extension Popup Logic (Master Prompt v2)
 * ========================================================
 * Manages popup state, communicates with background worker,
 * updates neumorphic UI in real-time.
 *
 * Features:
 *   - Risk score gauge + status display
 *   - Conversation health meters (Tone/Escalation/Manipulation)
 *   - Risk flags chips
 *   - Analysis explanation (collapsible)
 *   - Suggestion banner with action
 *   - Bad word count display + threshold control
 *   - Alert feed with persistence
 */

document.addEventListener('DOMContentLoaded', () => {
  // ─── Elements ────────────────────────────────────────────────────────
  const statusEmoji = document.getElementById('statusEmoji');
  const statusLabel = document.getElementById('statusLabel');
  const riskScoreEl = document.getElementById('riskScore');
  const messageCountEl = document.getElementById('messageCount');
  const currentContactEl = document.getElementById('currentContact');
  const ringFill = document.getElementById('ringFill');
  const alertList = document.getElementById('alertList');
  const healthSection = document.getElementById('healthSection');
  const toneBar = document.getElementById('toneBar');
  const escalationBar = document.getElementById('escalationBar');
  const manipBar = document.getElementById('manipBar');
  const scanToggle = document.getElementById('scanToggle');
  const toggleTrack = scanToggle.querySelector('.toggle-track');

  // Feature 1: Extended elements
  const flagsSection = document.getElementById('flagsSection');
  const flagsContainer = document.getElementById('flagsContainer');
  const explanationSection = document.getElementById('explanationSection');
  const explanationContent = document.getElementById('explanationContent');
  const explanationToggle = document.getElementById('explanationToggle');
  const suggestionBanner = document.getElementById('suggestionBanner');
  const suggestionText = document.getElementById('suggestionText');

  // Feature 3: Bad word elements
  const badWordCountEl = document.getElementById('badWordCount');
  const thresholdValue = document.getElementById('thresholdValue');

  // ─── Init ────────────────────────────────────────────────────────────
  let scanEnabled = true;
  let explanationExpanded = false;
  let currentThreshold = 0;

  // Load settings
  chrome.storage.local.get(['safetalk_settings'], (result) => {
    if (result.safetalk_settings) {
      scanEnabled = result.safetalk_settings.scanEnabled !== false;
      currentThreshold = result.safetalk_settings.badWordThreshold || 0;
      thresholdValue.textContent = currentThreshold;
      updateToggle();
    }
  });

  // Load mute state
  chrome.storage.local.get(['safetalk_muted'], (result) => {
    const btn = document.getElementById('btnMute');
    if (result.safetalk_muted) {
      btn.dataset.muted = 'true';
      btn.querySelector('span:last-child').textContent = 'Unmute Warnings';
      btn.querySelector('.action-icon').textContent = '🔔';
    }
  });

  // ─── Toggle Handler ──────────────────────────────────────────────────
  scanToggle.addEventListener('click', () => {
    scanEnabled = !scanEnabled;
    updateToggle();
    chrome.runtime.sendMessage({
      type: 'UPDATE_SETTINGS',
      data: { scanEnabled },
    });
  });

  function updateToggle() {
    if (scanEnabled) {
      toggleTrack.classList.add('active');
    } else {
      toggleTrack.classList.remove('active');
    }
  }
  updateToggle();

  // ─── Explanation Toggle ──────────────────────────────────────────────
  explanationToggle.addEventListener('click', () => {
    explanationExpanded = !explanationExpanded;
    explanationContent.style.maxHeight = explanationExpanded ? '200px' : '0';
    explanationContent.style.padding = explanationExpanded ? '10px 12px' : '0 12px';
    explanationContent.style.opacity = explanationExpanded ? '1' : '0';
    explanationToggle.textContent = explanationExpanded ? '▲' : '▼';
  });

  // ─── Threshold Controls ──────────────────────────────────────────────
  document.getElementById('thresholdDown').addEventListener('click', () => {
    if (currentThreshold > 0) {
      currentThreshold--;
      thresholdValue.textContent = currentThreshold;
      chrome.runtime.sendMessage({
        type: 'UPDATE_SETTINGS',
        data: { badWordThreshold: currentThreshold },
      });
    }
  });

  document.getElementById('thresholdUp').addEventListener('click', () => {
    currentThreshold++;
    thresholdValue.textContent = currentThreshold;
    chrome.runtime.sendMessage({
      type: 'UPDATE_SETTINGS',
      data: { badWordThreshold: currentThreshold },
    });
  });

  // ─── Fetch Status ────────────────────────────────────────────────────
  function refreshStatus() {
    chrome.runtime.sendMessage({ type: 'GET_STATUS' }, (response) => {
      if (!response || response.error) return;

      const state = response.state || {};

      // Update risk display
      const level = state.riskLevel || 'LOW';
      const score = state.riskScore || 0;

      updateRiskDisplay(level, score);
      messageCountEl.textContent = state.messageCount ? `${state.messageCount} (100%)` : '0';

      const scanSpeedEl = document.getElementById('scanSpeed');
      if (scanSpeedEl && state.lastAnalysis && state.lastAnalysis.scan_time_seconds) {
        scanSpeedEl.textContent = state.lastAnalysis.scan_time_seconds + 's';
      } else if (scanSpeedEl) {
        scanSpeedEl.textContent = state.messageCount ? '0.1s' : '—';
      }

      currentContactEl.textContent = state.currentContact
        ? state.currentContact.replace(/_/g, ' ')
        : '—';

      // Feature 3: Bad word count
      if (badWordCountEl) {
        const bwCount = state.badWordCount || 0;
        badWordCountEl.textContent = bwCount;
        badWordCountEl.className = 'detail-value' + (bwCount > 3 ? ' detail-danger' : bwCount > 0 ? ' detail-warn' : '');
      }

      // Feature 1: Flags
      if (state.flags && state.flags.length > 0) {
        flagsSection.style.display = 'block';
        flagsContainer.innerHTML = state.flags.map(f =>
          `<span class="flag-chip"><span class="flag-chip-icon">⚠️</span>${escapeHtml(f)}</span>`
        ).join('');
      } else {
        flagsSection.style.display = 'none';
      }

      // Feature 1: Explanation
      if (state.explanation) {
        explanationSection.style.display = 'block';
        explanationContent.textContent = state.explanation;
      } else {
        explanationSection.style.display = 'none';
      }

      // Feature 4: Suggestion banner
      if (state.suggestion && state.suggestion !== 'No action') {
        suggestionBanner.style.display = 'flex';
        suggestionText.textContent = state.suggestion;
      } else {
        suggestionBanner.style.display = 'none';
      }

      // Update health meters from enriched state data or lastAnalysis
      if (state.tone || state.escalation || state.manipulation) {
        healthSection.style.display = 'block';

        // Tone: map intent string to a toxicity proxy for bar width
        const toneIntents = { threat: 0.9, grooming: 0.7, coercion: 0.75, harassment: 0.6, sexting: 0.65, neutral: 0.1, benign: 0.05, Aggressive: 0.8, Manipulative: 0.7, Friendly: 0.1 };
        const toxProxy = toneIntents[state.tone] || 0.1;
        toneBar.style.width = `${Math.max(5, toxProxy * 100)}%`;
        toneBar.className = 'meter-fill' + (toxProxy > 0.5 ? ' meter-danger' : toxProxy > 0.3 ? ' meter-warn' : '');

        // Escalation
        let escPct = 10;
        if (typeof state.escalation === 'string') {
          escPct = state.escalation === 'Increasing' ? 80 : 10;
        } else if (typeof state.escalation === 'number') {
          escPct = Math.min(100, Math.abs(state.escalation) * 500);
        }
        escalationBar.style.width = `${Math.max(5, escPct)}%`;
        escalationBar.className = 'meter-fill' + (escPct > 60 ? ' meter-danger' : escPct > 30 ? ' meter-warn' : '');

        // Manipulation
        let manipPct = 5;
        if (typeof state.manipulation === 'string') {
          manipPct = state.manipulation === 'Strong' ? 85 : state.manipulation === 'Mild' ? 45 : 5;
        } else if (typeof state.manipulation === 'number') {
          manipPct = Math.min(100, state.manipulation * 100);
        }
        manipBar.style.width = `${Math.max(5, manipPct)}%`;
        manipBar.className = 'meter-fill' + (manipPct > 60 ? ' meter-danger' : manipPct > 30 ? ' meter-warn' : '');
      } else if (state.lastAnalysis) {
        updateHealthMeters(state.lastAnalysis);
      }
    });

    // Fetch persistent alerts
    chrome.runtime.sendMessage({ type: 'GET_ALERTS' }, (response) => {
      if (response && response.alerts && response.alerts.length > 0) {
        renderAlerts(response.alerts);
      }
    });
  }

  // ─── Risk Display ────────────────────────────────────────────────────
  function updateRiskDisplay(level, score) {
    const config = {
      LOW: {
        emoji: '🟢',
        label: 'SAFE',
        color: 'var(--safe)',
        cls: '',
      },
      MODERATE: {
        emoji: '🟡',
        label: 'CAUTION',
        color: 'var(--warn)',
        cls: 'warn',
      },
      HIGH: {
        emoji: '🔴',
        label: 'ALERT',
        color: 'var(--danger)',
        cls: 'danger',
      },
    };

    const c = config[level] || config.LOW;

    statusEmoji.textContent = c.emoji;
    statusLabel.textContent = c.label;
    riskScoreEl.textContent = score.toFixed(2);

    // Animate ring
    const circumference = 2 * Math.PI * 52;
    const offset = circumference * (1 - Math.min(score, 1));
    ringFill.style.strokeDashoffset = offset;
    ringFill.className = 'ring-fill' + (c.cls ? ' ' + c.cls : '');

    // Pulse animation on card
    const statusCard = document.getElementById('statusCard');
    statusCard.style.animation = '';
    if (level === 'HIGH') {
      statusCard.style.animation = 'pulse-danger 2s infinite';
    } else if (level === 'MODERATE') {
      statusCard.style.animation = 'pulse-warn 2s infinite';
    }
  }

  // ─── Health Meters (fallback from raw analysis) ─────────────────────
  function updateHealthMeters(analysis) {
    healthSection.style.display = 'block';

    const behavior = analysis.behavior || analysis;

    // Tone (toxicity proportion)
    const toxicity = behavior.escalation?.avg_toxicity
      || behavior.behavioral_score?.components?.toxicity_avg
      || 0;
    toneBar.style.width = `${Math.max(5, toxicity * 100)}%`;
    toneBar.className = 'meter-fill' + (toxicity > 0.5 ? ' meter-danger' : toxicity > 0.3 ? ' meter-warn' : '');

    // Escalation
    const slope = Math.abs(behavior.escalation?.slope || 0);
    const escalationPct = Math.min(100, slope * 500);
    escalationBar.style.width = `${Math.max(5, escalationPct)}%`;

    // Manipulation (grooming progression)
    const grooming = behavior.grooming?.progression
      || behavior.grooming_analysis?.progression
      || 0;
    manipBar.style.width = `${Math.max(5, grooming * 100)}%`;
  }

  // ─── Alert Feed ──────────────────────────────────────────────────────
  function renderAlerts(alerts) {
    const existing = alertList.querySelector('.empty-state');
    if (existing) existing.remove();

    alertList.innerHTML = '';

    alerts.forEach((alert) => {
      const item = document.createElement('div');
      item.className = `alert-item ${alert.level === 'HIGH' ? 'alert-high' : ''}`;

      const time = new Date(alert.timestamp).toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
      });

      const badgeCls = alert.level === 'HIGH' ? 'alert-badge-high' : 'alert-badge-moderate';

      item.innerHTML = `
        <div class="alert-item-header">
          <span class="alert-badge ${badgeCls}">${alert.level}</span>
          <span class="alert-time">${time}</span>
        </div>
        <div class="alert-text">${escapeHtml(alert.message)}</div>
        <div class="alert-intent">Pattern: ${alert.intent}</div>
      `;

      alertList.appendChild(item);
    });

    while (alertList.children.length > 10) {
      alertList.removeChild(alertList.lastChild);
    }
  }

  // ─── Action Buttons ──────────────────────────────────────────────────
  document.getElementById('btnClearAlerts').addEventListener('click', () => {
    chrome.runtime.sendMessage({ type: 'CLEAR_ALERTS' }, () => {
      alertList.innerHTML = `
        <div class="empty-state">
          <span class="empty-icon">✨</span>
          <p>No alerts — conversations look safe</p>
        </div>
      `;
    });
  });

  document.getElementById('btnExplain').addEventListener('click', () => {
    chrome.runtime.sendMessage({ type: 'GET_STATUS' }, (response) => {
      const state = response?.state || {};
      if (state.explanation) {
        alert(`Safetalk.ai Analysis:\n\n${state.explanation}`);
      } else if (state.lastAnalysis?.risk?.explanation) {
        alert(`Safetalk.ai Analysis:\n\n${state.lastAnalysis.risk.explanation}`);
      } else {
        alert('Safetalk.ai:\n\nNo analysis data available yet. Open a chat to begin monitoring.');
      }
    });
  });

  document.getElementById('btnSupport').addEventListener('click', () => {
    chrome.tabs.create({
      url: 'http://localhost:5000/counselor.html',
    });
  });

  // Suggestion banner action
  document.getElementById('btnSuggestionAction').addEventListener('click', () => {
    chrome.tabs.create({
      url: 'http://localhost:5000/counselor.html',
    });
  });

  document.getElementById('btnMute').addEventListener('click', () => {
    const btn = document.getElementById('btnMute');
    const isMuted = btn.dataset.muted === 'true';
    const newMuted = !isMuted;
    btn.dataset.muted = newMuted ? 'true' : 'false';
    btn.querySelector('span:last-child').textContent = newMuted ? 'Unmute Warnings' : 'Mute Warnings';
    btn.querySelector('.action-icon').textContent = newMuted ? '🔔' : '🔇';
    chrome.storage.local.set({ safetalk_muted: newMuted });
  });

  // ─── Helpers ─────────────────────────────────────────────────────────
  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }

  // ─── Poll ────────────────────────────────────────────────────────────
  refreshStatus();
  setInterval(refreshStatus, 3000);
});
