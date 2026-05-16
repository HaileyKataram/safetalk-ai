/**
 * Safetalk.ai — Dashboard JavaScript
 * ====================================
 * Handles: navbar scroll, live demo API calls, stat counter animation,
 * and smooth scroll navigation.
 */

const API_BASE = 'http://localhost:5000';

// ─── Navbar scroll effect ──────────────────────────────────────────────
const navbar = document.getElementById('navbar');
window.addEventListener('scroll', () => {
  if (navbar) {
    navbar.classList.toggle('scrolled', window.scrollY > 50);
  }
});

// ─── Mobile menu ───────────────────────────────────────────────────────
const menuBtn = document.getElementById('menuBtn');
if (menuBtn) {
  menuBtn.addEventListener('click', () => {
    const links = document.querySelector('.nav-links');
    if (links) {
      links.style.display = links.style.display === 'flex' ? 'none' : 'flex';
      links.style.flexDirection = 'column';
      links.style.position = 'absolute';
      links.style.top = '64px';
      links.style.right = '24px';
      links.style.background = 'rgba(11,15,25,0.95)';
      links.style.backdropFilter = 'blur(20px)';
      links.style.padding = '20px';
      links.style.borderRadius = '16px';
      links.style.border = '1px solid rgba(255,255,255,0.08)';
      links.style.gap = '16px';
    }
  });
}

// ─── Live Demo ─────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const demoInput = document.getElementById('demoInput');
  const demoBtn = document.getElementById('demoBtn');
  const demoResults = document.getElementById('demoResults');

  // Example buttons
  document.querySelectorAll('.example-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      if (demoInput) {
        demoInput.value = btn.dataset.text;
        analyzeMessage();
      }
    });
  });

  if (demoBtn && demoInput) {
    demoBtn.addEventListener('click', analyzeMessage);

    demoInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        analyzeMessage();
      }
    });
  }

  async function analyzeMessage() {
    const text = demoInput.value.trim();
  if (!text) return;

  // Show loading
  demoBtn.innerHTML = '<span class="loading-spinner"></span> Analyzing...';
  demoBtn.disabled = true;

  try {
    const response = await fetch(`${API_BASE}/api/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: text,
        contact_id: 'demo_user',
        sender: 'other',
        vulnerability_index: 0.5,
      }),
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const data = await response.json();
    displayResults(data);
  } catch (err) {
    console.error('API Error:', err);
    // Show offline fallback
    displayOfflineResults(text);
  } finally {
    demoBtn.innerHTML = '<span>Analyze</span><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 12h14M12 5l7 7-7 7"/></svg>';
    demoBtn.disabled = false;
  }
}

function displayResults(data) {
  demoResults.style.display = 'block';

  const risk = data.risk || {};
  const nlp = data.nlp || {};
  const behavior = data.behavior || {};

  // Risk badge
  const badge = document.getElementById('resultBadge');
  const level = (risk.risk_level || 'LOW').toUpperCase();
  badge.textContent = level;
  badge.className = `risk-badge risk-${level.toLowerCase()}`;

  // Score
  document.getElementById('resultScore').textContent = (risk.risk_score || 0).toFixed(2);

  // Intent
  const intent = nlp.intent || 'unknown';
  document.getElementById('resultIntent').textContent = intent.charAt(0).toUpperCase() + intent.slice(1);

  // Toxicity
  const toxicity = nlp.toxicity_score || 0;
  document.getElementById('resultToxicity').textContent = `${(toxicity * 100).toFixed(0)}%`;
  const toxMeter = document.getElementById('resultToxMeter');
  toxMeter.style.width = `${toxicity * 100}%`;
  if (toxicity > 0.7) toxMeter.style.background = 'var(--accent-red)';
  else if (toxicity > 0.4) toxMeter.style.background = 'var(--accent-yellow)';
  else toxMeter.style.background = 'var(--accent-green)';

  // Confidence
  document.getElementById('resultConfidence').textContent =
    `${((nlp.confidence || 0) * 100).toFixed(0)}%`;

  // Obfuscation
  const obf = nlp.obfuscation || {};
  document.getElementById('resultObfuscation').textContent =
    obf.detected ? obf.types.join(', ') : 'None';

  // Explanation
  document.getElementById('resultExplanation').textContent =
    risk.explanation || 'Analysis complete.';

  // Normalized text
  const normDiv = document.getElementById('resultNormalized');
  if (nlp.normalized_text && nlp.normalized_text !== nlp.original_text) {
    normDiv.style.display = 'block';
    document.getElementById('normText').textContent = nlp.normalized_text;
  } else {
    normDiv.style.display = 'none';
  }

  // Save for Risk Insight
  localStorage.setItem('safetalk_last_risk', JSON.stringify({risk, nlp, behavior}));

  // Scroll to results
  demoResults.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function displayOfflineResults(text) {
  demoResults.style.display = 'block';

  // Simple client-side heuristic when server is offline
  const danger = /kill|die|kys|threat|hurt|rape|nude|send.*pic/i;
  const moderate = /ugly|loser|stupid|hate|shut up|bitch|fuck|trust me.*don't tell/i;

  let level = 'LOW', score = 0.1;

  if (danger.test(text)) {
    level = 'HIGH';
    score = 0.82;
  } else if (moderate.test(text)) {
    level = 'MODERATE';
    score = 0.55;
  }

  const badge = document.getElementById('resultBadge');
  badge.textContent = level;
  badge.className = `risk-badge risk-${level.toLowerCase()}`;
  document.getElementById('resultScore').textContent = score.toFixed(2);
  document.getElementById('resultIntent').textContent = level === 'LOW' ? 'Benign' : 'Flagged';
  document.getElementById('resultToxicity').textContent = `${(score * 100).toFixed(0)}%`;
  const toxMeter = document.getElementById('resultToxMeter');
  toxMeter.style.width = `${score * 100}%`;
  toxMeter.style.background = score > 0.7 ? 'var(--accent-red)' : score > 0.4 ? 'var(--accent-yellow)' : 'var(--accent-green)';
  document.getElementById('resultConfidence').textContent = 'Offline';
  document.getElementById('resultObfuscation').textContent = 'N/A';
  document.getElementById('resultExplanation').textContent =
    '⚠️ Server offline — showing basic client-side analysis. Start the Python server for full AI analysis.';
  document.getElementById('resultNormalized').style.display = 'none';
}

});

// ─── Stat Counter Animation ────────────────────────────────────────────
const statObserver = new IntersectionObserver((entries) => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      animateStats();
      statObserver.unobserve(entry.target);
    }
  });
}, { threshold: 0.3 });

const statsSection = document.getElementById('stats');
if (statsSection) statObserver.observe(statsSection);

function animateStats() {
  document.querySelectorAll('.stat-number').forEach(el => {
    const target = parseInt(el.dataset.target);
    const duration = 1500;
    const start = performance.now();

    function update(now) {
      const elapsed = now - start;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
      el.textContent = Math.round(target * eased);
      if (progress < 1) requestAnimationFrame(update);
    }

    requestAnimationFrame(update);
  });
}

// ─── Smooth scroll for anchor links ────────────────────────────────────
document.querySelectorAll('a[href^="#"]').forEach(link => {
  link.addEventListener('click', (e) => {
    const href = link.getAttribute('href');
    if (href === '#') return;
    e.preventDefault();
    const target = document.querySelector(href);
    if (target) {
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      // Close mobile menu
      const links = document.querySelector('.nav-links');
      if (window.innerWidth <= 768 && links) {
        links.style.display = 'none';
      }
    }
  });
});

// ─── Card hover parallax ──────────────────────────────────────────────
document.querySelectorAll('.feature-card').forEach(card => {
  card.addEventListener('mousemove', (e) => {
    const rect = card.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width - 0.5;
    const y = (e.clientY - rect.top) / rect.height - 0.5;
    card.style.transform = `translateY(-4px) perspective(600px) rotateX(${y * -3}deg) rotateY(${x * 3}deg)`;
  });

  card.addEventListener('mouseleave', () => {
    card.style.transform = 'translateY(0)';
  });
});

console.log('🛡️ Safetalk.ai Dashboard loaded');
