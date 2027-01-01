// Added to Open WebUI's page. Shows what the "Hey Dysk" listener is doing, opens its chat, and reads replies to dictated messages aloud.
(() => {
  const EVENTS = window.GEMMA_WAKE_URL || (location.protocol === 'https:' ? '/wake/events' : 'http://127.0.0.1:8011/events');
  const label = { listening: 'Listening…', thinking: 'Thinking…', speaking: 'Speaking…' };
  const real = window.fetch;
  let box, hide, last = '', dictated = '';
  const show = (text, heard, chat) => {
    if (!box) { box = document.createElement('div'); box.id = 'wake-status'; box.setAttribute('role', 'status'); box.style.cssText = 'position:fixed;left:50%;bottom:96px;transform:translateX(-50%);z-index:9999;max-width:min(560px,90vw);padding:10px 18px;border-radius:22px;background:#1f2937;color:#fff;font:15px system-ui;box-shadow:0 6px 24px #0006;cursor:pointer'; document.body.append(box); }
    box.textContent = '🎙 ' + text + (heard ? '  “' + heard + '”' : ''); box.onclick = () => chat && open(chat); box.style.display = 'block'; clearTimeout(hide);
  };
  const open = (chat) => { if (location.pathname === '/c/' + chat) return; const a = document.createElement('a'); a.href = '/c/' + chat; document.body.append(a); a.click(); a.remove(); };
  const typing = () => { const e = document.getElementById('chat-input'); return e && (e.value || e.innerText || '').trim().length > 0; };
  const es = new EventSource(EVENTS);
  es.onmessage = (m) => {
    const s = JSON.parse(m.data);
    if (label[s.state]) { show(label[s.state] + (s.state === 'speaking' ? '  ■ Stop' : ''), s.state === 'speaking' ? '' : s.heard, s.chat); if (s.state === 'speaking') box.onclick = () => real(EVENTS.replace(/events$/, 'stop'), { method: 'POST' }); }
    else if (box) { if (s.message) show(s.message); hide = setTimeout(() => (box.style.display = 'none'), s.message ? 4000 : 800); }
    if (s.chat && s.chat !== last && s.state !== 'idle') { last = s.chat; if (!typing()) open(s.chat); }   // never leave a half-written message
  };
  // Dictation button: a message that contains the dictated words was spoken, so its reply is read aloud. Typed messages stay silent.
  const norm = (t) => (t || '').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
  window.fetch = async function (input, init) {
    const url = String(input?.url || input), r = await real.apply(this, arguments);
    try {
      if (r.ok && url.includes('/audio/transcriptions')) r.clone().json().then((j) => (dictated = norm(j.text)));
      else if (r.ok && /\/api\/chat\/completions/.test(url) && typeof init?.body === 'string') {
        const b = JSON.parse(init.body), said = norm(b.user_message?.content ?? b.messages?.at(-1)?.content), spoken = dictated && said.includes(dictated); dictated = '';
        if (spoken && !b.features?.voice)   // voice mode already speaks
          readAloud(b.id);
      }
    } catch (e) { console.warn('voice.js', e); }
    return r;
  };
  const buttons = () => [...document.querySelectorAll('button[aria-label="Read Aloud"]')];
  function readAloud(id) {
    const t0 = Date.now(); const t = setInterval(() => {
      if (Date.now() - t0 > 180000) return clearInterval(t);
      const m = id && document.getElementById('message-' + id), b = m ? m.querySelector('button[aria-label="Read Aloud"]') : null;
      if (b) { clearInterval(t); b.click(); }
    }, 300);
  }
})();
