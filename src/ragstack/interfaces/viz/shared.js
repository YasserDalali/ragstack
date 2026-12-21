/* Shared by every page: tiny helpers and the Settings sheet. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (t) => String(t ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const q = new URLSearchParams(location.search);
  const project = q.get('project') || '';
  const withProject = (path, extra = {}) => {
    const u = new URL(path, location.origin);
    if (project) u.searchParams.set('project', project);
    for (const [k, v] of Object.entries(extra)) if (v !== undefined && v !== null) u.searchParams.set(k, v);
    return u.pathname + u.search;
  };
  const json = async (url, opts) => {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  };
  let toastTimer;
  function toast(msg) {
    let t = $('#rs-toast');
    if (!t) { t = document.createElement('div'); t.id = 'rs-toast'; t.setAttribute('role', 'status'); document.body.appendChild(t); }
    t.textContent = msg; t.classList.add('on'); clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove('on'), 2600);
  }

const CSS = `
.rs-scrim{position:fixed;inset:0;background:#0000004d;opacity:0;pointer-events:none;transition:opacity .2s;z-index:1000}
.rs-scrim.on{opacity:1;pointer-events:auto}
.rs-sheet{position:fixed;top:0;right:0;bottom:0;width:min(420px,100vw);background:#F2F2F7;color:#1C1C1E;z-index:1001;transform:translateX(102%);transition:transform .25s cubic-bezier(.2,.8,.2,1);display:flex;flex-direction:column;box-shadow:-10px 0 40px #0003;font:15px/1.4 -apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,system-ui,sans-serif}
.rs-sheet.on{transform:none}.rs-sheet *{box-sizing:border-box}
.rs-sheet header{display:flex;align-items:center;justify-content:space-between;padding:16px 20px;font-weight:600;font-size:17px}
.rs-body{padding:4px 20px 24px;overflow:auto}
.rs-card{background:#fff;border-radius:12px;box-shadow:0 1px 2px #0000000d,0 4px 14px #0000000a;padding:16px;display:grid;gap:14px}
.rs-foot{padding:14px 20px;border-top:1px solid #3C3C432E;display:flex;gap:10px;justify-content:flex-end}
.rs-muted{color:#6C6C70;font-size:13px;margin:0}
.rs-btn{min-height:40px;padding:0 16px;border:0;border-radius:10px;background:#007AFF;color:#fff;font:inherit;font-weight:600;cursor:pointer}
.rs-btn:hover{filter:brightness(1.06)}.rs-btn.sec{background:#E9E9EE;color:#1C1C1E}.rs-btn.ghost{background:none;color:#007AFF;min-height:32px;padding:0 10px}
.rs-seg{display:flex;padding:2px;border-radius:9px;background:#7676801f;gap:2px}
.rs-seg button{flex:1;min-height:32px;border:0;border-radius:7px;background:none;font:inherit;font-size:13px;font-weight:500;cursor:pointer;color:inherit}
.rs-seg button[aria-selected=true]{background:#fff;box-shadow:0 1px 3px #0002;font-weight:600}
.rs-field{display:grid;gap:6px;font-size:13px;font-weight:500}
.rs-input{width:100%;min-height:40px;padding:9px 12px;border:1px solid transparent;border-radius:10px;background:#E5E5EA;font:inherit;color:inherit;outline:none}
.rs-input:focus{box-shadow:0 0 0 3px #007AFF55;background:#fff;border-color:#007AFF}
.rs-badge{display:inline-flex;align-items:center;min-height:22px;padding:2px 9px;border-radius:99px;font-size:12px;font-weight:500}
.rs-badge.ok{background:#34C75920;color:#1E7A3A}.rs-badge.warn{background:#FF950022;color:#A35C00}
.rs-spin{display:inline-block;width:14px;height:14px;border-radius:50%;border:2px solid #0003;border-top-color:currentColor;animation:rsp .8s linear infinite;vertical-align:-2px}
@keyframes rsp{to{transform:rotate(360deg)}}
#rs-toast{position:fixed;left:50%;bottom:26px;transform:translate(-50%,20px);background:#1C1C1EEB;color:#fff;padding:10px 16px;border-radius:12px;opacity:0;transition:.2s;z-index:1100;pointer-events:none;font:14px -apple-system,system-ui,sans-serif}
#rs-toast.on{opacity:1;transform:translate(-50%,0)}`;
  const style = document.createElement('style'); style.textContent = CSS; document.head.appendChild(style);
  const HINT = {
    'claude-code': 'Uses the Claude Code you are already signed in to on this machine. No key to paste.',
    anthropic: 'Calls the Anthropic API directly. The key stays in this server\'s memory and is gone when it stops.',
    offline: 'A scripted stand-in with no network. Retrieval works, answers are canned.',
  };
  let sheet, scrim, state;
  function build() {
    scrim = document.createElement('div'); scrim.className = 'rs-scrim';
    sheet = document.createElement('aside'); sheet.className = 'rs-sheet'; sheet.setAttribute('role', 'dialog'); sheet.setAttribute('aria-label', 'Settings');
    sheet.innerHTML = `<header><span>Settings</span><button class="rs-btn ghost" id="set-close">Done</button></header>
    <div class="rs-body"><div class="rs-card">
        <div><div style="font-weight:600">Language model</div><p class="rs-muted">Used to read documents, filter facts and write answers.</p></div>
        <div class="rs-seg" id="set-provider" role="tablist">
          <button data-v="claude-code" role="tab">Claude Code</button><button data-v="anthropic" role="tab">API key</button><button data-v="offline" role="tab">Offline</button>
        </div>
        <p class="rs-muted" id="set-hint"></p>
        <label class="rs-field">Model<select class="rs-input" id="set-model"></select></label>
        <label class="rs-field" id="set-keyrow">Anthropic API key<input class="rs-input" id="set-key" type="password" autocomplete="off" placeholder="sk-ant-..." spellcheck="false"></label>
        <div id="set-status" aria-live="polite" style="font-size:13px"></div>
    </div></div>
    <div class="rs-foot"><button class="rs-btn sec" id="set-test">Test</button><button class="rs-btn" id="set-save">Save and test</button></div>`;
    document.body.append(scrim, sheet);
    scrim.onclick = $('#set-close', sheet).onclick = closeSettings;
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeSettings(); });
    $('#set-provider', sheet).onclick = (e) => { const b = e.target.closest('button'); if (b) pick(b.dataset.v); };
    $('#set-save', sheet).onclick = () => save(true);
    $('#set-test', sheet).onclick = test;
  }
  function pick(v) {
    state.provider = v;
    sheet.querySelectorAll('#set-provider button').forEach((b) => b.setAttribute('aria-selected', b.dataset.v === v));
    $('#set-hint', sheet).textContent = HINT[v];
    $('#set-keyrow', sheet).style.display = v === 'anthropic' ? '' : 'none';
    $('#set-model', sheet).disabled = v === 'offline';
    const s = $('#set-status', sheet);
    if (v === 'claude-code') s.innerHTML = state.claude_code_found ? '<span class="rs-badge ok">Claude Code found</span>' : '<span class="rs-badge warn">The claude command was not found</span>';
    else if (v === 'anthropic') s.innerHTML = state.has_key ? '<span class="rs-badge ok">A key is set</span>' : '<span class="rs-badge warn">No key yet</span>';
    else s.innerHTML = '';
  }
  async function openSettings() {
    if (!sheet) build();
    state = await json('/api/settings');
    $('#set-model', sheet).innerHTML = state.models.map((m) => `<option ${m === state.model ? 'selected' : ''}>${esc(m)}</option>`).join('');
    $('#set-key', sheet).value = '';
    pick(state.provider);
    scrim.classList.add('on'); sheet.classList.add('on'); $('#set-close', sheet).focus();
  }
  function closeSettings() { if (sheet) { sheet.classList.remove('on'); scrim.classList.remove('on'); } }
  async function save(thenTest) {
    const s = $('#set-status', sheet);
    try {
      state = await json('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider: state.provider, model: $('#set-model', sheet).value, api_key: $('#set-key', sheet).value || null }) });
      $('#set-key', sheet).value = '';
      pick(state.provider);
      if (thenTest) await test();
    } catch (e) { s.innerHTML = `<span class="rs-badge warn">${esc(e.message)}</span>`; }
  }
  async function test() {
    const s = $('#set-status', sheet);
    s.innerHTML = '<span class="rs-spin"></span> Testing...';
    const r = await json('/api/settings/test', { method: 'POST' });
    s.innerHTML = r.ok ? `<span class="rs-badge ok">Connected in ${(r.ms / 1000).toFixed(1)} s</span>` : `<span class="rs-badge warn">${esc(r.error)}</span>`;
    document.dispatchEvent(new CustomEvent('rs:llm'));
  }
  document.addEventListener('click', (e) => { if (e.target.closest('[data-settings]')) openSettings(); });
  window.RS = { $, esc, project, withProject, json, toast, openSettings };
})();
