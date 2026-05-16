(() => {
  const bells = document.querySelectorAll('.nav-bell');
  if (bells.length === 0) return;

  const STORAGE_KEY = 'safetalk_notifs_cleared';
  const isCleared = localStorage.getItem(STORAGE_KEY) === 'true';

  // Create the dropdown container
  const dropdown = document.createElement('div');
  dropdown.className = 'neu-card';
  dropdown.id = 'globalNotifDropdown';
  dropdown.style.display = 'none';
  dropdown.style.position = 'absolute';
  dropdown.style.top = '60px'; // Align under the nav
  dropdown.style.right = '24px';
  dropdown.style.width = '340px';
  dropdown.style.zIndex = '9999';
  dropdown.style.padding = '20px';
  dropdown.style.cursor = 'default';
  
  const notifHTML = isCleared 
    ? '<div style="text-align:center; padding: 20px; color: var(--text-secondary);">No new notifications</div>'
    : `
      <!-- Alerts will be loaded here -->
      <div style="font-size: 14px; padding: 12px; background: var(--bg-secondary); border-radius: 8px; margin-bottom: 12px;">
        <strong style="color: var(--danger);">🔴 HIGH RISK</strong> - Escalation pattern detected
        <div style="color: var(--text-secondary); font-size: 12px; margin-top: 4px;">Just now</div>
      </div>
      <div style="font-size: 14px; padding: 12px; background: var(--bg-secondary); border-radius: 8px; margin-bottom: 12px;">
        <strong style="color: var(--warn);">🟡 MODERATE</strong> - Boundary language flagged
        <div style="color: var(--text-secondary); font-size: 12px; margin-top: 4px;">15 mins ago</div>
      </div>
    `;

  dropdown.innerHTML = `
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; border-bottom: 1px solid var(--surface-dark); padding-bottom: 12px;">
      <h3 style="margin: 0; font-size: 20px; color: var(--text-primary);">Notifications</h3>
      <span id="closeNotif" style="cursor: pointer; font-size: 18px; color: var(--text-secondary); font-weight: bold; transition: color 0.2s;">✕</span>
    </div>
    <div id="notifList" style="max-height: 300px; overflow-y: auto;">
      ${notifHTML}
    </div>
    <div id="notifFooter" style="text-align: center; margin-top: 16px;">
      ${isCleared ? '' : '<span id="markReadBtn" style="font-size: 14px; color: var(--brand-dark); cursor: pointer; font-weight: 700;">Mark all as read</span>'}
    </div>
  `;
  document.body.appendChild(dropdown);

  // Set initial dot visibility
  bells.forEach(bell => {
    const dot = bell.querySelector('.bell-dot');
    if (dot) dot.style.display = isCleared ? 'none' : 'block';
    
    // Add click listeners to all bells
    bell.style.cursor = 'pointer';
    bell.addEventListener('click', (e) => {
      e.stopPropagation();
      dropdown.style.display = dropdown.style.display === 'none' ? 'block' : 'none';
      
      // Async fetch actual alerts if API is reachable
      fetch('http://localhost:5000/api/status').catch(() => {});
    });
  });

  // Close dropdown on outside click
  document.addEventListener('click', (e) => {
    if (!dropdown.contains(e.target) && !e.target.closest('.nav-bell')) {
      dropdown.style.display = 'none';
    }
  });

  document.getElementById('closeNotif').addEventListener('click', () => {
    dropdown.style.display = 'none';
  });

  const markBtn = document.getElementById('markReadBtn');
  if (markBtn) {
    markBtn.addEventListener('click', () => {
      document.getElementById('notifList').innerHTML = '<div style="text-align:center; padding: 20px; color: var(--text-secondary);">No new notifications</div>';
      
      // Hide red dots
      document.querySelectorAll('.bell-dot').forEach(d => d.style.display = 'none');
      
      // Hide the Mark all as read button itself
      markBtn.style.display = 'none';
      
      // Synchronize across pages
      localStorage.setItem(STORAGE_KEY, 'true');
    });
  }

  // Cross-tab synchronization
  window.addEventListener('storage', (e) => {
    if (e.key === STORAGE_KEY && e.newValue === 'true') {
      document.querySelectorAll('.bell-dot').forEach(d => d.style.display = 'none');
      document.getElementById('notifList').innerHTML = '<div style="text-align:center; padding: 20px; color: var(--text-secondary);">No new notifications</div>';
      const mBtn = document.getElementById('markReadBtn');
      if (mBtn) mBtn.style.display = 'none';
    }
  });

})();
