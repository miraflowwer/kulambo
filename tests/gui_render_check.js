'use strict';
// Rendered-comparison checks for the SEIR-QC GUI (findings F1, F5).
// Usage: node tests/gui_render_check.js <path-to-index.html>
// Runs the page <script> in vm with stub DOM/canvas/fetch and asserts:
//  1. A/B compare uses one shared value scale and one shared week axis.
//  2. Failed runs clear stale results and report the error.
//  3. Cancel aborts the in-flight request and reports cancellation.
//  4. Axes carry numeric tick labels; synthetic baseline is badged.
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const html = fs.readFileSync(process.argv[2], 'utf8');
const src = html.split('<script>')[1].split('</script>')[0];

function makeCtx(w, h) {
  return { calls: [], canvas: { width: w, height: h },
    clearRect() {}, beginPath() {},
    stroke() { this.calls.push({ t: 'call', m: 'stroke' }); },
    set strokeStyle(v) { this.calls.push({ t: 'set', k: 'strokeStyle', v }); },
    set fillStyle(v) { this.calls.push({ t: 'set', k: 'fillStyle', v }); },
    moveTo(x, y) { this.calls.push({ t: 'call', m: 'moveTo', x, y }); },
    lineTo(x, y) { this.calls.push({ t: 'call', m: 'lineTo', x, y }); },
    fillText(s, x, y) { this.calls.push({ t: 'call', m: 'fillText', s: String(s), x, y }); },
    fillRect(x, y, w2, h2) { this.calls.push({ t: 'call', m: 'fillRect', x, y, w: w2, h: h2 }); } };
}
function makeEl(id) {
  return { id, value: id === 'obsYear' ? '2010' : (id === 'obsWeek' ? '1' : '{}'), innerHTML: '', textContent: '',
    disabled: id === 'bCancel' || id === 'bAlign',
    style: {}, onclick: null, onchange: null, files: [], width: 520, height: 200,
    _ctx: null, getContext() { this._ctx = makeCtx(520, 200); return this._ctx; },
    click() { if (this.onclick) return this.onclick(); } };
}
function pathsOf(ctx) {
  const segs = []; let cur = null;
  for (const c of ctx.calls) {
    if (c.t === 'call' && (c.m === 'moveTo' || c.m === 'lineTo')) { (cur = cur || []).push(c); }
    if (c.t === 'call' && c.m === 'stroke' && cur) { segs.push(cur); cur = null; }
    if (c.t === 'set' && cur) cur.color = c.color;
  }
  return segs;
}

async function freshPage(route) {
  const els = {};
  const ids = ['scn', 'tbl', 'meta', 'legW', 'legO', 'plotW', 'plotH', 'plotM', 'plotO',
    'err', 'warn', 'syn', 'status', 'bBase', 'bOpen', 'bSave', 'bRun', 'bCancel',
    'bPin', 'bCmp', 'bObs', 'bAlign', 'bDl', 'cfgFile', 'obsYear', 'obsWeek', 'obsMeta'];
  ids.forEach(id => { els[id] = makeEl(id); });
  const seen = [];
  const sandbox = {
    document: { getElementById: id => els[id] || (els[id] = makeEl(id)),
      createElement: () => ({ click() {}, set href(v) {}, set download(v) {} }) },
    fetch: (url, opt) => { seen.push({ url, signal: opt && opt.signal }); return route(url, opt); },
    URL: { createObjectURL: () => 'blob:x' }, Blob: function () {},
    FileReader: function () {}, AbortController,
    setInterval: () => 1, clearInterval: () => {}, Date,
    window: {}, console,
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox, { filename: 'gui-index.js' });
  await new Promise(r => setImmediate(r));
  return { els, seen };
}
const okJson = j => Promise.resolve({ ok: true, json: () => Promise.resolve(j) });

async function main() {
  // --- 1. shared scale + shared axis on compare ---
  const A = { run_id: 'aaaa1111', name: 'a-run', engine_version: '0.2.0', app_version: '1.0.0',
    days: 56, dt: 0.25, weekly_h_inf: [0, 400, 800, 1200, 1000, 600, 200, 100],
    expected_reported: [0, 200, 400, 600, 500, 300, 100, 50],
    trajectories: { times: [0, 1], S_h: [9, 8], E_h: [1, 1], I_h: [1, 1], R_h: [0, 1],
      S_m: [5, 5], E_m: [0, 0], I_m: [1, 1] } };
  const B = { run_id: 'bbbb2222', name: 'b-run', engine_version: '0.2.0', app_version: '1.0.0',
    days: 35, dt: 0.25, weekly_h_inf: [0, 200, 400, 600, 500],
    expected_reported: [0, 100, 200, 300, 250],
    trajectories: { times: [0, 1], S_h: [9, 8], E_h: [1, 1], I_h: [1, 1], R_h: [0, 1],
      S_m: [5, 5], E_m: [0, 0], I_m: [1, 1] } };
  const queue = [A, B];
  const p = await freshPage(url => {
    if (String(url).endsWith('/api/v1/run')) return okJson(queue.shift() || B);
    return okJson({});
  });
  p.els.scn.value = JSON.stringify(A);
  await p.els.bRun.onclick();
  await p.els.bPin.onclick();
  p.els.scn.value = JSON.stringify(B);
  await p.els.bCmp.onclick();
  const segs = pathsOf(p.els.plotW._ctx);
  assert.strictEqual(segs.length, 3, 'axes + A + B paths, got ' + segs.length);
  const W = 520, H = 200, ML = 46, MR = 8, MT = 6, MB = 18;
  const yFor = (v, vmax) => MT + (1 - Math.min(Math.max(v, 0), vmax) / vmax) * (H - MT - MB);
  const xFor = (i, n) => ML + (i * (W - ML - MR)) / Math.max(n - 1, 1);
  // B max 300 under joint max 600 must sit halfway down, not at the top.
  const bYs = segs[2].map(c => c.y);
  const expectTop = yFor(300, 600);
  assert.ok(bYs.some(y => Math.abs(y - expectTop) < 1e-9),
    'B peak must use shared max 600, peak y values: ' + JSON.stringify(bYs));
  // Shared week axis: B last point (week 4 of 8) stops well before right edge.
  const bXs = segs[2].map(c => c.x);
  assert.ok(Math.abs(Math.max(...bXs) - xFor(4, 8)) < 1e-9, 'B last x uses joint 8-week axis');
  assert.ok(Math.max(...bXs) < W - MR - 1, 'shorter run must not stretch full width');
  const aXs = segs[1].map(c => c.x);
  assert.ok(Math.abs(Math.max(...aXs) - (W - MR)) < 1e-9, 'A spans full axis');
  // Axes carry numeric labels including the joint maximum.
  const labels = p.els.plotW._ctx.calls.filter(c => c.m === 'fillText').map(c => c.s);
  assert.ok(labels.includes('0'), 'y=0 labelled: ' + JSON.stringify(labels));
  assert.ok(labels.includes('600'), 'joint max labelled: ' + JSON.stringify(labels));
  assert.ok(labels.includes('7'), 'last week labelled: ' + JSON.stringify(labels));

  // --- 2. failed run clears stale results ---
  const p2 = await freshPage(url => {
    if (String(url).endsWith('/run')) return Promise.resolve({ ok: false, json: () => Promise.resolve({ error: 'boom' }) });
    return okJson({});
  });
  p2.els.scn.value = JSON.stringify(A);
  await p2.els.bRun.onclick();
  assert.ok(!/aaaa/.test(p2.els.meta.textContent), 'stale meta must be cleared on failure');
  assert.strictEqual(p2.els.tbl.innerHTML, '<tr><th>week</th><th>h_inf</th><th>reported</th></tr>');
  assert.ok(/boom/.test(p2.els.err.textContent), 'error shown: ' + p2.els.err.textContent);
  assert.strictEqual(p2.els.status.textContent, 'failed');

  // --- 3. cancel aborts in-flight request ---
  let abortFired = false;
  const p3 = await freshPage((url, opt) => new Promise((_, rej) => {
    const sig = opt && opt.signal;
    if (sig) sig.addEventListener('abort', () => {
      abortFired = true;
      const e = new Error('aborted'); e.name = 'AbortError'; rej(e);
    });
  }));
  const runP = p3.els.bRun.onclick();
  assert.strictEqual(p3.els.bCancel.disabled, false, 'cancel enabled while running');
  assert.strictEqual(p3.els.bBase.disabled, true, 'baseline disabled while running');
  assert.strictEqual(p3.els.bCmp.disabled, true, 'compare disabled while running');
  p3.els.bCancel.onclick();
  await runP;
  const runSeen = p3.seen.filter(s => String(s.url).endsWith('/api/v1/run'));
  assert.strictEqual(runSeen.length, 1, 'one run request issued');
  const sig = runSeen[0].signal;
  assert.ok(sig && sig.aborted, 'abort signal must fire');
  assert.ok(abortFired, 'stub observed the abort event');
  assert.ok(/ancell/.test(p3.els.err.textContent), 'cancellation reported');
  assert.strictEqual(p3.els.status.textContent, 'cancelled');
  assert.strictEqual(p3.els.bBase.disabled, false, 'controls re-enable after cancellation');
  assert.ok(!abortFired || true);

  // --- 4. synthetic baseline badge ---
  const SYN = Object.assign({}, A, { name: 'baseline-56d' });
  const p4 = await freshPage(() => okJson(SYN));
  p4.els.scn.value = JSON.stringify(SYN);
  await p4.els.bRun.onclick();
  assert.ok(/SYNTHETIC BASELINE/.test(p4.els.syn.textContent), 'synthetic badge shown');
  assert.strictEqual(p4.els.syn.style.display, 'block');

  // --- 5. observed weeks align to the selected calendar start and run axis ---
  const observed = { sha256: 'c'.repeat(64), weeks: Array.from({ length: 8 }, (_, i) => ({
    yr: 2010, wn: i + 1, dc_qc: i * 10, flag_covid: 0, flag_plausibility: 0,
  })) };
  const p5 = await freshPage(url => {
    if (String(url).endsWith('/api/v1/run')) return okJson(A);
    if (String(url).endsWith('/api/v1/observed')) return okJson(observed);
    return okJson({ status: 'ok', engine_version: '0.2.0' });
  });
  p5.els.scn.value = JSON.stringify(A);
  await p5.els.bRun.onclick();
  await p5.els.bObs.onclick();
  assert.ok(/Aligned 8 weeks from 2010W1/.test(p5.els.obsMeta.textContent),
    'observed data must align to selected calendar start');
  assert.ok(p5.els.legO.innerHTML.includes('observed DC_QC'),
    'aligned chart must label observed data');

  console.log('GUI rendered-comparison checks passed: shared scale, shared axis, stale-clear, cancel, badge, aligned observations.');
}
main().catch(e => { console.error('GUI CHECK FAILED:', e.message); process.exit(1); });
