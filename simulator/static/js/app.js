/**
 * AMTEAD EVCI Security Console - client controller.
 * Receives live inference telemetry over WebSocket; all controls go through POST /api/control.
 */

const CATEGORY_ORDER = [
  'Basic Statistics', 'Distribution Shape', 'Information Theory', 'Robust Statistics',
  'Frequency Domain', 'Time Series', 'Rate of Change',
];
const TIER_LABEL = {
  ALLOW: 'ALLOW', MONITOR: 'MONITOR', THROTTLE_25: 'THROTTLE 25%', THROTTLE_75: 'THROTTLE 75%', BLOCK: 'BLOCK',
};
const TIER_COLOR_VAR = {
  ALLOW: '--allow', MONITOR: '--monitor', THROTTLE_25: '--throttle25', THROTTLE_75: '--throttle75', BLOCK: '--block',
};
const MAX_LOG_ROWS = 300;

const $ = id => document.getElementById(id);

const ui = {
  config: null,
  control: { is_running: false, speed: 1, filter: 'ALL' },
  sparks: {},
  trend: null,
  stats: null,
};

document.addEventListener('DOMContentLoaded', async () => {
  ui.sparks.cycles = new HpcSparkline($('sparkCycles'), '#4fb3b0');
  ui.sparks.instructions = new HpcSparkline($('sparkInstr'), '#8a7fd1');
  ui.sparks.branches = new HpcSparkline($('sparkBranch'), '#c9a227');
  ui.trend = new ScoreTrend($('trendChart'));

  bindControls();
  tickClock();
  setInterval(tickClock, 1000);

  await loadConfig();
  loadSequenceList();
  connect();
});

/* ---------------- Setup ---------------- */

async function loadConfig() {
  const cfg = await (await fetch('/api/config')).json();
  ui.config = cfg;
  const b = cfg.bounds;

  $('sysFusion').textContent = `${b.w_svdd.toFixed(1)}·SVDD + ${b.w_cae.toFixed(1)}·CAE`;
  $('sysTau').textContent = b.threshold.toFixed(6);
  $('fusionEq').textContent = `${b.w_svdd.toFixed(1)}·s̃SVDD + ${b.w_cae.toFixed(1)}·s̃CAE`;
  $('confFormula').textContent =
    `${cfg.confidence_formula}  ·  τ = ${b.threshold.toFixed(6)}  ·  conf(τ) = 0.20 ⇒ ALLOW ⇔ s_ens ≤ τ`;
  ui.trend.configure(b.threshold, cfg.tier_score_multiples);

  // Speed segmented control
  $('speedGroup').innerHTML = cfg.speeds
    .map(s => `<button class="seg" role="radio" data-speed="${s}">${s}×</button>`).join('');
  $('speedGroup').querySelectorAll('.seg').forEach(btn =>
    btn.addEventListener('click', () => send('speed', btn.dataset.speed)));

  // Station filters
  const sel = $('filterSelect');
  cfg.stations.forEach(s => {
    const o = document.createElement('option');
    o.value = s.id;
    o.textContent = `Node ${s.id} (${s.role})`;
    sel.appendChild(o);
  });

  renderNodes(cfg.stations);
  renderTierLadder(cfg);
  renderFeatureGrid(cfg);
  renderMetricTable(cfg.benchmark);
  renderDistLegend();
  renderDistribution(null);

  const bm = cfg.benchmark;
  $('sbModel').textContent = `models_best/amtead_ensemble.pkl · Deep SVDD 48→64→32→16 · CAE 48→128→64→16`;
  $('sbSplit').textContent = `Split ${bm.split.total} = train ${bm.split.train} (${bm.split.train_normal} normal used) / val ${bm.split.val} / test ${bm.split.test}`;
  $('sbNorm').textContent = `Score normalisation: ${b.normalisation}`;
}

async function loadSequenceList() {
  try {
    const list = await (await fetch('/api/sequences')).json();
    $('seqList').innerHTML = list
      .map(r => `<option value="${r.seq_id}">${r.true_label ? 'attack' : 'normal'} · ${r.mitigation}</option>`).join('');
  } catch (e) { console.error(e); }
}

function renderNodes(stations) {
  $('nodeList').innerHTML = stations.map(s => `
    <div class="node" id="node-${cssId(s.id)}">
      <div class="node-bar"></div>
      <div>
        <div class="node-name">${s.id}</div>
        <div class="node-role">${s.role}</div>
        <div class="node-stats" data-k="stats">0 windows · 0 alarms</div>
      </div>
      <div class="node-right">
        <div class="node-tier" data-k="tier">STANDBY</div>
        <div class="node-score" data-k="score">--</div>
      </div>
    </div>`).join('');
}

function renderTierLadder(cfg) {
  const edges = [0, ...cfg.tier_edges, 1];
  $('tierLadder').innerHTML = cfg.tiers.map((t, i) => {
    const rng = i === 0 ? `< ${edges[1].toFixed(2)}` : i === cfg.tiers.length - 1 ? `> ${edges[i].toFixed(2)}` : `${edges[i].toFixed(2)}–${edges[i + 1].toFixed(2)}`;
    return `<li data-tier="${t.id}"><i style="background:var(${TIER_COLOR_VAR[t.id]})"></i><b>${TIER_LABEL[t.id]}</b><span class="rng">${rng}</span><span>${t.description}</span></li>`;
  }).join('');
}

function renderFeatureGrid(cfg) {
  const groups = {};
  cfg.feature_names.forEach((name, i) => {
    const cat = cfg.feature_categories[i];
    (groups[cat] = groups[cat] || []).push({ name, i });
  });
  $('featureGrid').innerHTML = CATEGORY_ORDER.filter(c => groups[c]).map(cat => `
    <div class="fcat">
      <h3>${cat}<span>${groups[cat].length}</span></h3>
      ${groups[cat].map(f => `
        <div class="frow">
          <span class="fi">${String(f.i + 1).padStart(2, '0')}</span>
          <span class="fn" title="${f.name}">${f.name}</span>
          <span class="fv" id="fv${f.i}">--</span>
          <span class="fz" id="fz${f.i}">--</span>
          <span class="zbar"><i id="zb${f.i}"></i></span>
        </div>`).join('')}
    </div>`).join('');
}

const METRIC_ROWS = [
  ['Accuracy', 'accuracy', 'accuracy'],
  ['Attack detection (TPR)', 'attack_recall', 'attack_recall'],
  ['Normal preserved (TNR)', 'normal_recall', 'normal_recall'],
  ['Precision', 'precision', 'precision'],
  ['F1-score', 'f1', 'f1'],
  ['False positive rate', 'false_positive_rate', 'false_positive_rate'],
];

function renderMetricTable(bm) {
  const rows = METRIC_ROWS.map(([label, sk, bk]) =>
    `<tr><td>${label}</td><td id="ms-${sk}">--</td><td class="ref">${(bm[bk] * 100).toFixed(2)}%</td></tr>`);
  rows.push(`<tr><td>ROC-AUC (ensemble)</td><td>--</td><td class="ref">${bm.roc_auc.toFixed(4)}</td></tr>`);
  rows.push(`<tr><td>Test windows (normal / attack)</td><td id="ms-n">--</td><td class="ref">${bm.normal_samples} / ${bm.attack_samples}</td></tr>`);
  $('metricBody').innerHTML = rows.join('');
}

function renderDistLegend() {
  $('distLegend').innerHTML = Object.keys(TIER_LABEL)
    .map(t => `<span><i style="background:var(${TIER_COLOR_VAR[t]})"></i>${TIER_LABEL[t]}</span>`).join('');
}

function renderDistribution(session) {
  const bm = ui.config.benchmark.tiers_by_class;
  const tiers = Object.keys(TIER_LABEL);
  const stack = counts => {
    const tot = tiers.reduce((a, t) => a + (counts[t] || 0), 0);
    return tiers.map(t => {
      const c = counts[t] || 0;
      const pct = tot ? (100 * c) / tot : 0;
      return `<div class="${t}" style="flex-grow:${c}" title="${TIER_LABEL[t]}: ${c} (${pct.toFixed(1)}%)">${pct >= 9 ? pct.toFixed(0) + '%' : ''}</div>`;
    }).join('');
  };
  const block = (cls, title) => {
    const s = session ? session[cls] : {};
    const sTot = tiers.reduce((a, t) => a + (s[t] || 0), 0);
    const bTot = tiers.reduce((a, t) => a + bm[cls][t], 0);
    return `
      <div class="dist-class">
        <h3>${title}<span>session ${sTot} · full ${bTot}</span></h3>
        <div class="dist-row"><span>Session</span><div class="stack">${stack(s)}</div></div>
        <div class="dist-row"><span>Full test set</span><div class="stack">${stack(bm[cls])}</div></div>
        <table class="dist-table">
          <tr><th></th>${tiers.map(t => `<th>${TIER_LABEL[t].replace('THROTTLE ', 'THR ')}</th>`).join('')}</tr>
          <tr><td>Session</td>${tiers.map(t => `<td>${s[t] || 0}</td>`).join('')}</tr>
          <tr><td>Full</td>${tiers.map(t => `<td>${bm[cls][t]}</td>`).join('')}</tr>
        </table>
      </div>`;
  };
  $('distBlock').innerHTML = block('normal', 'Normal traffic') + block('attack', 'Attack traffic');
}

/* ---------------- Transport ---------------- */

function connect() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
  ws.onopen = () => setLink(true);
  ws.onclose = () => { setLink(false); setTimeout(connect, 1500); };
  ws.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if (msg.control) applyControl(msg.control);
    if (msg.type === 'step') renderStep(msg);
    if (msg.type === 'evaluated') {
      renderStats(msg.stats);
      logSystem(`Full split evaluated: ${msg.stats.evaluated} windows · accuracy ${msg.stats.accuracy?.toFixed(2)}%`);
    }
  };
}

async function send(action, value = '') {
  try {
    const res = await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, value: String(value) }),
    });
    return await res.json();
  } catch (e) {
    console.error('control failed', e);
    return null;
  }
}

function bindControls() {
  $('btnPlay').addEventListener('click', () => send('play'));
  $('btnPause').addEventListener('click', () => send('pause'));
  $('btnStep').addEventListener('click', () => send('step'));
  $('filterSelect').addEventListener('change', e => send('filter', e.target.value));
  $('btnJump').addEventListener('click', jump);
  $('jumpInput').addEventListener('keydown', e => { if (e.key === 'Enter') jump(); });
  $('btnReset').addEventListener('click', async () => {
    $('logBody').innerHTML = '';
    ui.trend.clear();
    await send('reset');
  });
  $('btnEvaluate').addEventListener('click', async () => {
    const btn = $('btnEvaluate');
    btn.disabled = true;
    btn.textContent = 'Evaluating…';
    await send('evaluate_all');
    btn.disabled = false;
    btn.textContent = 'Evaluate full split';
  });
  $('alarmsOnly').addEventListener('change', applyLogFilter);

  document.addEventListener('keydown', e => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
    if (e.code === 'Space') { e.preventDefault(); send(ui.control.is_running ? 'pause' : 'play'); }
    if (e.code === 'ArrowRight') { e.preventDefault(); send('step'); }
  });
}

function jump() {
  const v = $('jumpInput').value.trim();
  if (v) send('jump', v);
}

function applyControl(c) {
  ui.control = c;
  $('btnPlay').classList.toggle('active', c.is_running);
  $('btnPause').classList.toggle('active', !c.is_running);
  $('speedGroup').querySelectorAll('.seg').forEach(b => {
    const on = Number(b.dataset.speed) === Number(c.speed);
    b.classList.toggle('active', on);
    b.setAttribute('aria-checked', on);
  });
  if ($('filterSelect').value !== c.filter) $('filterSelect').value = c.filter;
  if (c.progress) $('progressText').textContent = `Window ${Math.max(c.progress.position, 0)} / ${c.progress.total}`;
}

function setLink(up) {
  const el = $('linkState');
  el.className = `link-state ${up ? 'up' : 'down'}`;
  el.querySelector('b').textContent = up ? 'ONLINE' : 'RECONNECTING';
}

/* ---------------- Rendering ---------------- */

function renderStep(msg) {
  const r = msg.record;
  const tier = r.mitigation_action;

  // Plant state chip
  const chip = $('plantState');
  chip.className = `state-chip ${tier}`;
  chip.textContent = TIER_LABEL[tier];

  // Active window
  $('winSeq').textContent = r.seq_id;
  $('winNode').textContent = `${r.station_id}`;
  $('winRange').textContent = `${r.window_idx - 25}–${r.window_idx - 1}`;
  setKv('winTruth', r.true_label ? 'Attack (DDoS)' : 'Normal', r.true_label ? 'is-attack' : 'is-normal');
  setKv('winPred', r.pred_label ? 'Attack (DDoS)' : 'Normal', r.pred_label ? 'is-attack' : 'is-normal');
  setKv('winOutcome', outcomeLabel(r), r.is_correct ? 'is-good' : 'is-bad');

  const sig = r.raw_signal;
  ui.sparks.cycles.setData(sig.cycles);
  ui.sparks.instructions.setData(sig.instructions);
  ui.sparks.branches.setData(sig.branches);
  $('hpcCyc').textContent = `μ ${fmt(mean(sig.cycles.slice(-20)))}`;
  $('hpcIns').textContent = `μ ${fmt(mean(sig.instructions.slice(-20)))}`;
  $('hpcBr').textContent = `μ ${fmt(mean(sig.branches.slice(-20)))}`;

  // Mitigation
  $('tierDisplay').dataset.tier = tier;
  $('tierName').textContent = TIER_LABEL[tier];
  $('tierDesc').textContent = r.mitigation_reason;
  $('capacityVal').textContent = `${r.capacity_pct}%`;
  $('confVal').textContent = r.confidence.toFixed(4);
  $('confMarker').style.left = `${Math.min(100, Math.max(0, r.confidence * 100))}%`;
  const tierIdx = Object.keys(TIER_LABEL).indexOf(tier);
  document.querySelectorAll('#confScale .conf-band').forEach((b, i) => b.classList.toggle('on', i === tierIdx));
  document.querySelectorAll('#tierLadder li').forEach(li => li.classList.toggle('on', li.dataset.tier === tier));

  // Pipeline
  const L = r.stage_latency_ms;
  $('pvFeat').textContent = `${r.features_48.length} values`;
  $('pvScale').textContent = `max |z| ${Math.max(...r.features_scaled.map(Math.abs)).toFixed(2)}`;
  $('pvSvdd').textContent = r.svdd_raw.toExponential(3);
  $('pvCae').textContent = r.cae_raw.toExponential(3);
  $('pvFuse').textContent = `${r.ensemble_score.toFixed(6)} ${r.ensemble_score > r.threshold ? '>' : '≤'} τ`;
  $('plFeat').textContent = ms(L.features);
  $('plScale').textContent = ms(L.scaler);
  $('plSvdd').textContent = ms(L.svdd);
  $('plCae').textContent = ms(L.cae);
  $('plFuse').textContent = ms(L.fusion);
  setMeter('mSvdd', 'mSvddFill', r.svdd_norm);
  setMeter('mCae', 'mCaeFill', r.cae_norm);
  $('latVal').textContent = `${r.latency_ms.toFixed(1)} ms`;
  $('latFill').style.width = `${Math.min(100, r.latency_ms)}%`;
  $('latFill').classList.toggle('warn', r.latency_ms > 100);

  // Trend
  ui.trend.push({ s: r.ensemble_score, y: r.true_label, p: r.pred_label });

  // Features
  r.features_48.forEach((v, i) => {
    const z = r.features_scaled[i];
    const cls = Math.abs(z) >= 5 ? 'xhi' : Math.abs(z) >= 3 ? 'hi' : '';
    $(`fv${i}`).textContent = fmt(v);
    const fz = $(`fz${i}`);
    fz.textContent = (z >= 0 ? '+' : '') + (Math.abs(z) >= 100 ? z.toExponential(1) : z.toFixed(2));
    fz.className = `fz ${cls}`;
    const bar = $(`zb${i}`);
    const half = Math.min(Math.abs(z), 5) / 5 * 50;
    bar.style.left = z >= 0 ? '50%' : `${50 - half}%`;
    bar.style.width = `${half}%`;
    bar.className = cls;
  });

  // Nodes: highlight active
  document.querySelectorAll('.node').forEach(n => n.classList.remove('active'));
  const node = $(`node-${cssId(r.station_id)}`);
  if (node) node.classList.add('active');

  renderStats(msg.stats);
  logStep(msg.timestamp, r);
}

function renderStats(s) {
  ui.stats = s;
  $('cmTN').textContent = s.tn;
  $('cmFP').textContent = s.fp;
  $('cmFN').textContent = s.fn;
  $('cmTP').textContent = s.tp;
  $('evalCount').textContent = `${s.evaluated} windows evaluated`;
  METRIC_ROWS.forEach(([, sk]) => { $(`ms-${sk}`).textContent = s[sk] == null ? '--' : `${s[sk].toFixed(2)}%`; });
  $('ms-n').textContent = `${s.tn + s.fp} / ${s.fn + s.tp}`;

  const v = $('verifyLine');
  v.className = `verify mono ${s.mismatch ? 'err' : 'ok'}`;
  v.innerHTML = s.mismatch
    ? `<b>${s.mismatch} live decisions differ from offline evaluation</b>`
    : `<b>✓</b> ${s.verified} live decisions identical to offline paper evaluation`;

  if (s.latency_mean != null) $('latStats').textContent = `session mean ${s.latency_mean} ms · p99 ${s.latency_p99} ms`;
  $('sbUptime').textContent = `Session ${fmtDuration(s.uptime_s)}`;

  renderDistribution(s.tiers);

  Object.entries(s.stations).forEach(([id, st]) => {
    const n = $(`node-${cssId(id)}`);
    if (!n) return;
    n.dataset.tier = st.last_tier || '';
    n.querySelector('[data-k="tier"]').textContent = st.last_tier ? TIER_LABEL[st.last_tier] : 'STANDBY';
    n.querySelector('[data-k="score"]').textContent = st.last_score == null ? '--' : `s = ${st.last_score.toFixed(5)}`;
    n.querySelector('[data-k="stats"]').textContent = `${st.evaluated} windows · ${st.alarms} alarms`;
  });
}

/* ---------------- Event log ---------------- */

function logStep(time, r) {
  const tr = document.createElement('tr');
  const actionable = r.mitigation_action !== 'ALLOW' || !r.is_correct;
  tr.dataset.actionable = actionable ? '1' : '0';
  if (!r.is_correct) tr.className = 'err';
  tr.innerHTML = `
    <td class="t">${time}</td>
    <td>${r.station_id}</td>
    <td>W${r.window_idx}</td>
    <td>${r.ensemble_score.toFixed(5)}</td>
    <td>${r.confidence.toFixed(3)}</td>
    <td><span class="tag ${r.mitigation_action}">${TIER_LABEL[r.mitigation_action]}</span></td>
    <td class="${r.true_label ? 'truth-a' : 'truth-n'}">${r.true_label ? 'ATTACK' : 'NORMAL'}</td>
    <td class="${r.is_correct ? 'res-ok' : 'res-err'}">${outcomeLabel(r)}</td>`;
  pushLogRow(tr);
}

function logSystem(text) {
  const tr = document.createElement('tr');
  tr.dataset.actionable = '1';
  tr.innerHTML = `<td class="t">${new Date().toTimeString().slice(0, 8)}</td><td colspan="7">SYSTEM · ${text}</td>`;
  pushLogRow(tr);
}

function pushLogRow(tr) {
  const body = $('logBody');
  if ($('alarmsOnly').checked && tr.dataset.actionable !== '1') tr.hidden = true;
  body.insertBefore(tr, body.firstChild);
  while (body.children.length > MAX_LOG_ROWS) body.removeChild(body.lastChild);
}

function applyLogFilter() {
  const only = $('alarmsOnly').checked;
  $('logBody').querySelectorAll('tr').forEach(tr => { tr.hidden = only && tr.dataset.actionable !== '1'; });
}

/* ---------------- Helpers ---------------- */

function outcomeLabel(r) {
  if (r.true_label && r.pred_label) return 'TP · detected';
  if (!r.true_label && !r.pred_label) return 'TN · passed';
  if (r.pred_label) return 'FP · false alarm';
  return 'FN · missed';
}

function setKv(id, text, cls) {
  const el = $(id);
  el.textContent = text;
  el.className = cls;
}

function setMeter(valId, fillId, v) {
  $(valId).textContent = v.toFixed(4);
  $(fillId).style.width = `${Math.min(100, Math.max(0, v * 100))}%`;
}

function tickClock() { $('clock').textContent = new Date().toTimeString().slice(0, 8); }
function mean(a) { return a.reduce((x, y) => x + y, 0) / a.length; }
function ms(v) { return `${v.toFixed(1)} ms`; }
function cssId(s) { return s.replace(/[^a-zA-Z0-9_-]/g, '_'); }

function fmt(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e4 || a < 1e-3) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  return v.toFixed(4);
}

function fmtDuration(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`;
}
