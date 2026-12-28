// Tiny Chessformer browser worker: ORT-Web inference, Python-identical features, greedy/sample/MCTS.
import * as ort from '../assets/ort/ort.wasm.bundle.min.mjs';
import { Chess } from './chess.js';

let session = null;
let meta = null;

const PROMO_CODE = { n: 1, b: 2, r: 3, q: 4 };
const sqToIdx = (s) => (s.charCodeAt(0) - 97) + 8 * (Number(s[1]) - 1);

function fenFeatures(fen) {
  const parts = fen.split(' ');
  const rows = parts[0].split('/');
  const piece = new Array(64).fill(0);
  for (let r = 0; r < 8; r++) {
    let c = 0;
    for (const ch of rows[r]) {
      if (ch >= '1' && ch <= '9') { c += Number(ch); continue; }
      const lower = ch.toLowerCase();
      const t = 'pnbrqk'.indexOf(lower) + 1; // 1..6
      piece[(7 - r) * 8 + c] = ch === lower ? 6 + t : t; // black 7..12, white 1..6
      c++;
    }
  }
  const stm = parts[1] === 'w' ? 0 : 1;
  const cs = parts[2];
  let cas = 0;
  if (cs.includes('K')) cas |= 1;
  if (cs.includes('Q')) cas |= 2;
  if (cs.includes('k')) cas |= 4;
  if (cs.includes('q')) cas |= 8;
  const ep = new Float32Array(64);
  if (parts[3] !== '-') ep[sqToIdx(parts[3])] = 1.0;
  const hm = Math.min(Math.floor((Number(parts[4]) || 0) / 10), 7);
  const slots = [0, 0];
  for (let h = 0; h < 2; h++) {
    const zp = meta.zobrist.piece[h];
    let x = 0n;
    for (let s = 0; s < 64; s++) x ^= BigInt(zp[piece[s] * 64 + s]);
    x ^= BigInt(meta.zobrist.stm[h][stm]);
    x ^= BigInt(meta.zobrist.cas[h][cas]);
    slots[h] = Number(x & 8191n);
  }
  return { piece, ep, stm, cas, hm, slots };
}

async function evalBatch(fens) {
  const B = fens.length;
  const piece = new BigInt64Array(B * 64);
  const ep = new Float32Array(B * 64);
  const stm = new BigInt64Array(B);
  const castling = new BigInt64Array(B);
  const halfmove = new BigInt64Array(B);
  const rep = new BigInt64Array(B);
  const slots = new BigInt64Array(B * 2);
  for (let i = 0; i < B; i++) {
    const f = fenFeatures(fens[i]);
    for (let s = 0; s < 64; s++) { piece[i * 64 + s] = BigInt(f.piece[s]); ep[i * 64 + s] = f.ep[s]; }
    stm[i] = BigInt(f.stm); castling[i] = BigInt(f.cas); halfmove[i] = BigInt(f.hm);
    slots[i * 2] = BigInt(f.slots[0]); slots[i * 2 + 1] = BigInt(f.slots[1]);
  }
  const out = await session.run({
    piece: new ort.Tensor('int64', piece, [B, 64]),
    ep: new ort.Tensor('float32', ep, [B, 64]),
    stm: new ort.Tensor('int64', stm, [B]),
    castling: new ort.Tensor('int64', castling, [B]),
    halfmove: new ort.Tensor('int64', halfmove, [B]),
    rep: new ort.Tensor('int64', rep, [B]),
    slots: new ort.Tensor('int64', slots, [B, 2]),
  });
  return { plane: out.plane.data, promo: out.promo.data, value: out.value.data };
}

function softmax(logits, temp) {
  const t = temp > 0 ? temp : 1;
  let mx = -Infinity;
  for (const l of logits) if (l / t > mx) mx = l / t;
  const ex = logits.map((l) => Math.exp(l / t - mx));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / s);
}

function scoreMoves(chess, plane, promo, bIdx) {
  const pbase = bIdx * 4096, prbase = bIdx * 64 * 4;
  const lms = chess.moves({ verbose: true }).map((m) => {
    const frm = sqToIdx(m.from), to = sqToIdx(m.to);
    const pr = m.promotion ? PROMO_CODE[m.promotion] : 0;
    const lg = plane[pbase + frm * 64 + to] + (pr ? promo[prbase + frm * 4 + (pr - 1)] : 0);
    return { m, lg };
  });
  return { lms, logits: lms.map((x) => x.lg) };
}

function newNode() { return { expanded: false, V: 0, P: null, moves: null, children: null, N: null, W: null }; }

function expandNode(node, chess, out, bIdx) {
  const { lms, logits } = scoreMoves(chess, out.plane, out.promo, bIdx);
  const p = softmax(logits, 1);
  node.expanded = true;
  node.V = out.value[bIdx];
  node.moves = lms.map((l) => ({ from: l.m.from, to: l.m.to, promotion: l.m.promotion }));
  node.P = p;
  node.N = new Array(p.length).fill(0);
  node.W = new Array(p.length).fill(0);
  node.children = p.map(() => newNode());
  return node.V;
}

async function runMcts(fen, sims, batch, c, fpu, discount) {
  const root = newNode();
  const rootBoard = new Chess(fen);
  expandNode(root, rootBoard, await evalBatch([fen]), 0);
  let remaining = Math.max(0, Math.floor(sims));
  const kMax = Math.max(1, Math.floor(batch));
  while (remaining > 0) {
    const k = Math.min(kMax, remaining);
    remaining -= k;
    const leaves = [];
    for (let i = 0; i < k; i++) {
      let node = root, b = new Chess(fen), path = [];
      while (node.expanded && !b.isGameOver()) {
        const total = node.N.reduce((a, x) => a + x, 0);
        let bi = 0, bv = -Infinity;
        for (let j = 0; j < node.P.length; j++) {
          const q = node.N[j] > 0 ? node.W[j] / node.N[j] : (fpu ? node.V : 0);
          const u = c * node.P[j] * Math.sqrt(total + 1e-8) / (1 + node.N[j]);
          const s = q + u;
          if (s > bv) { bv = s; bi = j; }
        }
        node.N[bi] += 1; node.W[bi] -= 1; // virtual loss
        b.move(node.moves[bi]);
        path.push([node, bi]);
        node = node.children[bi];
      }
      if (b.isGameOver()) {
        leaves.push({ path, node, chess: b, fen: b.fen(), terminal: true, val: b.isCheckmate() ? -1 : 0 });
      } else {
        leaves.push({ path, node, chess: b, fen: b.fen(), terminal: false, val: null });
      }
    }
    const pend = leaves.filter((l) => !l.terminal);
    if (pend.length) {
      const ev = await evalBatch(pend.map((l) => l.fen));
      pend.forEach((l, j) => { l.val = expandNode(l.node, l.chess, ev, j); });
    }
    for (const l of leaves) {
      for (const [parent, idx] of l.path) { parent.N[idx] -= 1; parent.W[idx] += 1; }
      let v = l.val;
      for (let i = l.path.length - 1; i >= 0; i--) {
        const [parent, idx] = l.path[i];
        v = -v * discount;
        parent.N[idx] += 1; parent.W[idx] += v;
      }
    }
  }
  let bi = 0, bN = -Infinity, bQ = -Infinity;
  for (let j = 0; j < root.N.length; j++) {
    const n = root.N[j], q = n > 0 ? root.W[j] / n : -Infinity;
    if (n > bN || (n === bN && q > bQ)) { bN = n; bQ = q; bi = j; }
  }
  if (root.N.reduce((a, x) => a + x, 0) <= 0) {
    bi = 0;
    for (let j = 1; j < root.P.length; j++) if (root.P[j] > root.P[bi]) bi = j;
  }
  return {
    move: root.moves[bi], bestIdx: bi, visits: root.N.slice(),
    bestQ: root.N[bi] > 0 ? root.W[bi] / root.N[bi] : null,
    rootValue: root.V, rootP: Array.from(root.P),
  };
}

async function selfTest() {
  const cases = meta.parity_cases;
  const out = await evalBatch(cases.map((c) => c.fen));
  let maxV = 0, maxL = 0, ok = true;
  const per = [];
  for (let i = 0; i < cases.length; i++) {
    const pc = cases[i];
    const chess = new Chess(pc.fen);
    const { lms, logits } = scoreMoves(chess, out.plane, out.promo, i);
    let bi = 0;
    for (let j = 1; j < logits.length; j++) if (logits[j] > logits[bi]) bi = j;
    const uci = lms[bi].m.from + lms[bi].m.to + (lms[bi].m.promotion || '');
    const val = out.value[i];
    const dV = Math.abs(val - pc.value);
    const dL = Math.abs(logits[bi] - pc.top_logit);
    maxV = Math.max(maxV, dV); maxL = Math.max(maxL, dL);
    const okCase = uci === pc.best_uci && lms.length === pc.n_legal && dV < 1e-2 && dL < 1e-1;
    if (!okCase) ok = false;
    per.push({ fen: pc.fen, uci, want: pc.best_uci, value: val, wantValue: pc.value, dV, dL, nLegal: lms.length, ok: okCase });
  }
  return { ok, cases: cases.length, maxValueDiff: maxV, maxLogitDiff: maxL, per };
}

async function init(msg) {
  const t0 = performance.now();
  ort.env.wasm.wasmPaths = msg.ortDir;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const [mr, fr] = await Promise.all([fetch(msg.metaUrl), fetch(msg.modelUrl)]);
  if (!mr.ok) throw new Error('meta.json fetch failed: ' + mr.status);
  if (!fr.ok) throw new Error('model fetch failed: ' + fr.status);
  meta = await mr.json();
  const total = Number(fr.headers.get('content-length')) || 0;
  const reader = fr.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    self.postMessage({ type: 'progress', loaded: got, total });
  }
  const bytes = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { bytes.set(c, off); off += c.length; }
  session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  const st = await selfTest();
  self.postMessage({
    type: 'ready', loadMs: Math.round(performance.now() - t0), modelBytes: got, selfTest: st,
    meta: { model: meta.model, checkpoint: meta.checkpoint, kind: meta.kind, inputs: session.inputNames, outputs: session.outputNames },
  });
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      await init(msg);
    } else if (msg.type === 'move') {
      const chess = new Chess(msg.fen);
      const mode = msg.mode || 'greedy';
      const t0 = performance.now();
      const metaOut = { mode };
      let chosen, value = null, topProb = null, nLegal = null;
      if (mode === 'mcts' && Number(msg.sims) > 0) {
        const c = Number(msg.c_puct) || 1.5;
        const r = await runMcts(msg.fen, Number(msg.sims), 8, c, true, 1.0);
        chosen = r.move;
        value = r.rootValue; topProb = r.rootP[r.bestIdx]; nLegal = r.rootP.length;
        metaOut.sims = Number(msg.sims); metaOut.c_puct = c;
        metaOut.bestVisits = r.visits[r.bestIdx]; metaOut.bestQ = r.bestQ;
        metaOut.visits = r.visits; metaOut.nLegal = nLegal; metaOut.temperature = null;
      } else {
        const out = await evalBatch([msg.fen]);
        const { lms, logits } = scoreMoves(chess, out.plane, out.promo, 0);
        const temp = mode === 'sample' ? Math.max(0.05, Number(msg.temperature) || 1) : 1;
        const probs = softmax(logits, temp);
        let idx = 0;
        if (mode === 'sample') {
          const r = Math.random();
          let acc = 0; idx = probs.length - 1;
          for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (r <= acc) { idx = i; break; } }
        } else {
          for (let i = 1; i < logits.length; i++) if (logits[i] > logits[idx]) idx = i;
        }
        const m = lms[idx].m;
        chosen = { from: m.from, to: m.to, promotion: m.promotion };
        value = out.value[0]; topProb = probs[idx]; nLegal = lms.length;
        metaOut.temperature = mode === 'sample' ? temp : null;
        metaOut.nLegal = nLegal;
      }
      const mvList = chess.moves({ verbose: true });
      const pm = chosen.promotion;
      const sm = mvList.find((m) => m.from === chosen.from && m.to === chosen.to && (m.promotion || null) === (pm || null));
      const uci = chosen.from + chosen.to + (pm || '');
      self.postMessage({
        type: 'move', id: msg.id, uci, san: sm ? sm.san : '', captured: sm ? sm.captured || null : null,
        value, topProb, nLegal, meta: Object.assign(metaOut, { timeMs: Math.round(performance.now() - t0) }),
      });
    }
  } catch (err) {
    self.postMessage({ type: msg.type === 'move' ? 'moveError' : 'initError', id: msg.id, error: String((err && err.stack) || err) });
  }
};
