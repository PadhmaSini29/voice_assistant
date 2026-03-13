/* ══════════════════════════════════════════════════════════════════════
   VoiceAI — app.js
   WebSocket client with:
     • Real-time state management
     • Word-sync subtitle rendering
     • Conversation history display
     • Particle background canvas
     • Wake word mode (server-side, toggled via checkbox)
     • Interruptible TTS (Stop button)
   ══════════════════════════════════════════════════════════════════════ */

// ── Elements ────────────────────────────────────────────────────────
const wsDot        = document.getElementById('ws-dot');
const wsLabel      = document.getElementById('ws-label');
const btnSpeak     = document.getElementById('btn-speak');
const btnInterrupt = document.getElementById('btn-interrupt');
const btnClear     = document.getElementById('btn-clear');
const wakeCheckbox = document.getElementById('wake-checkbox');
const mainOrb      = document.getElementById('main-orb');
const stateLabel   = document.getElementById('state-label');
const subtitleText = document.getElementById('subtitle-text');
const conversation = document.getElementById('conversation');
const liveResponse = document.getElementById('live-response');
const canvas       = document.getElementById('particles');
const ctx          = canvas.getContext('2d');

// ── State ────────────────────────────────────────────────────────────
let ws               = null;
let currentState     = 'idle';
let currentUser      = '';
let currentAsst      = '';
let subtitleTimeout  = null;
let subtitleQueue    = [];
let wakeActive       = false;

// ── WebSocket ────────────────────────────────────────────────────────
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws`);

  ws.onopen = () => {
    wsDot.classList.add('connected');
    wsDot.classList.remove('error');
    wsLabel.textContent = 'Connected';
  };

  ws.onclose = () => {
    wsDot.classList.remove('connected');
    wsLabel.textContent = 'Disconnected — retrying…';
    setTimeout(connect, 3000);
  };

  ws.onerror = () => {
    wsDot.classList.add('error');
    wsLabel.textContent = 'Error';
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    handleMessage(msg);
  };
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

// ── Message Handler ──────────────────────────────────────────────────
function handleMessage({ type, data }) {
  switch (type) {
    case 'state':
      applyState(data);
      break;

    case 'transcript':
      currentUser = data;
      flashSubtitle(`🎤 ${data}`, 'user');
      break;

    case 'response':
      currentAsst += data + ' ';
      liveResponse.textContent = currentAsst;
      liveResponse.classList.add('streaming');
      liveResponse.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      break;

    case 'word':
      showWord(data.word);
      break;

    case 'error':
      console.error('[VoiceAI]', data);
      break;
  }
}

// ── State Machine ────────────────────────────────────────────────────
function applyState(state) {
  currentState = state;

  // Orb class
  mainOrb.className = `orb ${state}`;

  // State label
  stateLabel.textContent = state.charAt(0).toUpperCase() + state.slice(1);
  stateLabel.className   = `state-label ${state}`;

  // Buttons
  btnSpeak.disabled     = (state !== 'idle');
  btnInterrupt.disabled = (state === 'idle');

  // When speaking ends → commit convo bubble and clear live area
  if (state === 'idle' && currentUser && currentAsst) {
    commitBubble('user', currentUser);
    commitBubble('asst', currentAsst.trim());
    currentUser = ''; currentAsst = '';
    liveResponse.textContent = '';
    liveResponse.classList.remove('streaming');
    subtitleText.textContent = '';
  }
}

// ── Subtitles ────────────────────────────────────────────────────────
function showWord(word) {
  subtitleText.style.opacity = '1';
  subtitleText.textContent   = word;
  clearTimeout(subtitleTimeout);
  subtitleTimeout = setTimeout(() => {
    subtitleText.style.opacity = '0.3';
  }, 1200);
}

function flashSubtitle(text) {
  subtitleText.style.opacity = '1';
  subtitleText.textContent   = text;
  clearTimeout(subtitleTimeout);
  subtitleTimeout = setTimeout(() => { subtitleText.textContent = ''; }, 3000);
}

// ── Conversation Bubbles ─────────────────────────────────────────────
function commitBubble(role, text) {
  // Remove placeholder
  const placeholder = conversation.querySelector('.convo-placeholder');
  if (placeholder) placeholder.remove();

  const bubble = document.createElement('div');
  bubble.className = `bubble ${role}`;

  const label = document.createElement('div');
  label.className = 'label';
  label.textContent = role === 'user' ? 'You' : 'Assistant';

  const textEl = document.createElement('div');
  textEl.className = 'text';
  textEl.textContent = text;

  bubble.appendChild(label);
  bubble.appendChild(textEl);
  conversation.appendChild(bubble);
  conversation.scrollTop = conversation.scrollHeight;
}

// ── Button Events ────────────────────────────────────────────────────
btnSpeak.addEventListener('click', () => {
  currentAsst = '';
  currentUser = '';
  liveResponse.textContent = '';
  liveResponse.classList.remove('streaming');
  send({ type: 'start' });
});

btnInterrupt.addEventListener('click', () => {
  send({ type: 'interrupt' });
  applyState('idle');
});

btnClear.addEventListener('click', () => {
  send({ type: 'clear' });
  conversation.innerHTML = `
    <div class="convo-placeholder">
      <span class="placeholder-icon">💬</span>
      <p>Your conversation will appear here.</p>
    </div>`;
  liveResponse.textContent = '';
  liveResponse.classList.remove('streaming');
  subtitleText.textContent = '';
  currentUser = ''; currentAsst = '';
});

wakeCheckbox.addEventListener('change', () => {
  wakeActive = wakeCheckbox.checked;
  // Visual hint
  if (wakeActive) {
    wsLabel.textContent = 'Wake word active…';
  } else {
    wsLabel.textContent = 'Connected';
  }
});

// ── Particle Canvas ──────────────────────────────────────────────────
const PARTICLE_COUNT = 80;
const particles = [];

function resizeCanvas() {
  canvas.width  = window.innerWidth;
  canvas.height = window.innerHeight;
}
resizeCanvas();
window.addEventListener('resize', resizeCanvas);

class Particle {
  constructor() { this.reset(); }
  reset() {
    this.x     = Math.random() * canvas.width;
    this.y     = Math.random() * canvas.height;
    this.r     = Math.random() * 1.5 + 0.3;
    this.speed = Math.random() * 0.3 + 0.05;
    this.angle = Math.random() * Math.PI * 2;
    this.alpha = Math.random() * 0.4 + 0.05;
    this.color = Math.random() > 0.5 ? '139,92,246' : '6,182,212';
  }
  update() {
    this.y -= this.speed;
    this.x += Math.sin(this.angle + Date.now() * 0.0005) * 0.3;
    if (this.y < -4) this.reset();
  }
  draw() {
    ctx.beginPath();
    ctx.arc(this.x, this.y, this.r, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(${this.color},${this.alpha})`;
    ctx.fill();
  }
}

for (let i = 0; i < PARTICLE_COUNT; i++) particles.push(new Particle());

function animateParticles() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  particles.forEach(p => { p.update(); p.draw(); });
  requestAnimationFrame(animateParticles);
}
animateParticles();

// ── Orb Wave Visualizer ──────────────────────────────────────────────
// Draws a soft sine wave inside the orb that reacts to state
const wavePath = document.getElementById('wave-path');
let waveOffset = 0;

function buildWave(amp, freq, yCenter) {
  const w = 200, h = 200;
  let d = `M 0 ${h} `;
  for (let x = 0; x <= w; x += 4) {
    const y = yCenter + Math.sin((x * freq + waveOffset) * (Math.PI / 180)) * amp;
    d += `L ${x} ${y} `;
  }
  d += `L ${w} ${h} Z`;
  return d;
}

function animateWave() {
  const stateAmps = { idle: 6, listening: 18, thinking: 10, speaking: 22 };
  const stateFreq = { idle: 1.5, listening: 2.5, thinking: 3, speaking: 4 };
  const amp  = stateAmps[currentState] ?? 6;
  const freq = stateFreq[currentState] ?? 1.5;
  waveOffset += currentState === 'idle' ? 0.8 : 2.5;
  wavePath.setAttribute('d', buildWave(amp, freq, 130));
  requestAnimationFrame(animateWave);
}
animateWave();

// ── Init ─────────────────────────────────────────────────────────────
connect();
