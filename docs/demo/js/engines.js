// Engine adapters: uniform getMove(fen, knobs) -> { uci, meta }.
export const ENGINE_LABELS = {
  random: 'Random Sampler',
  stockfish: 'Stockfish 19 (WASM)',
  model: 'Tiny Chessformer (9.2M)',
  human: 'You',
  opening: 'Random opening',
};

export const KNOB_SPECS = {
  random: [],
  stockfish: [
    { key: 'nodes', label: 'Nodes per move', type: 'number', min: 0, max: 100000, step: 1, def: 200, hint: 'Search node budget; 0 = ignore' },
    { key: 'depth', label: 'Depth cap', type: 'number', min: 0, max: 30, step: 1, def: 0, hint: '0 = no explicit depth cap' },
    { key: 'skill', label: 'Skill level', type: 'number', min: 0, max: 20, step: 1, def: 20, hint: 'Strength 0–20 (20 = full)' },
    { key: 'movetime', label: 'Time cap (ms)', type: 'number', min: 0, max: 10000, step: 50, def: 0, hint: '0 = off' },
  ],
  model: [
    { key: 'mode', label: 'Decision rule', type: 'select', def: 'greedy', options: [['greedy', 'Greedy (top move)'], ['sample', 'Sample (temperature)'], ['mcts', 'MCTS search']] },
    { key: 'sims', label: 'MCTS simulations', type: 'number', min: 8, max: 128, step: 8, def: 16, hint: 'Used by MCTS search' },
    { key: 'c_puct', label: 'MCTS c_puct', type: 'number', min: 0.5, max: 3, step: 0.1, def: 1.5, hint: 'Exploration constant' },
    { key: 'temperature', label: 'Sample temperature', type: 'number', min: 0.05, max: 3, step: 0.05, def: 0.7, hint: 'Used by Sample rule' },
  ],
};

export function defaultKnobs(engineId) {
  const out = {};
  for (const s of KNOB_SPECS[engineId] || []) out[s.key] = s.def;
  return out;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export class RandomEngine {
  constructor() { this.id = 'random'; this.ready = true; }
  readyPromise = Promise.resolve();
  async getMove(fen, _knobs, chess) {
    const t0 = performance.now();
    const ms = chess.moves({ verbose: true });
    const m = ms[Math.floor(Math.random() * ms.length)];
    const uci = m.from + m.to + (m.promotion || '');
    return { uci, meta: { nLegal: ms.length, topProb: 1 / ms.length, timeMs: Math.round(performance.now() - t0) } };
  }
}

export class StockfishEngine {
  constructor() {
    this.id = 'stockfish';
    this.ready = false;
    this._pending = null;
    this.worker = new Worker(new URL('../assets/stockfish/stockfish-19-lite-single.js', import.meta.url));
    this.readyPromise = new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Stockfish init timeout (30s)')), 30000);
      this.worker.onerror = (e) => { clearTimeout(timer); reject(new Error('Stockfish worker failed: ' + (e.message || 'script/wasm load error'))); };
      this.worker.onmessage = (ev) => {
        const line = typeof ev.data === 'string' ? ev.data : (ev.data && ev.data.message) || '';
        if (!this.ready) {
          if (line === 'uciok') {
            this.worker.postMessage('setoption name Hash value 16');
            this.worker.postMessage('setoption name Threads value 1');
            this.worker.postMessage('isready');
          } else if (line === 'readyok') {
            clearTimeout(timer); this.ready = true; resolve();
          }
          return;
        }
        if (this._pending) this._pending(line);
      };
      this.worker.postMessage('uci');
    });
    this.readyPromise.catch(() => {});
  }

  async getMove(fen, knobs) {
    await this.readyPromise;
    const k = Object.assign({}, knobs);
    const clamp = (x, a, b) => Math.max(a, Math.min(b, Number(x) || 0));
    this.worker.postMessage(`setoption name Skill Level value ${clamp(k.skill, 0, 20)}`);
    this.worker.postMessage(`position fen ${fen}`);
    let go = 'go';
    if (Number(k.nodes) > 0) go += ` nodes ${Math.floor(k.nodes)}`;
    if (Number(k.depth) > 0) go += ` depth ${Math.floor(k.depth)}`;
    if (Number(k.movetime) > 0) go += ` movetime ${Math.floor(k.movetime)}`;
    if (go === 'go') go = 'go nodes 100';
    return new Promise((resolve, reject) => {
      const info = { depth: 0, seldepth: 0, nodes: 0, nps: 0, scoreCp: null, scoreMate: null, pv: null };
      const t0 = performance.now();
      let finished = false;
      const timer = setTimeout(() => {
        if (!finished) { try { this.worker.postMessage('stop'); } catch (_) { /* ignore */ } }
      }, 30000);
      const hardTimer = setTimeout(() => {
        if (!finished) { finished = true; this._pending = null; clearTimeout(timer); reject(new Error('Stockfish timed out (no bestmove in 40s)')); }
      }, 40000);
      const parseInfo = (line) => {
        const dm = line.match(/ depth (\d+)/); if (dm) info.depth = Number(dm[1]);
        const sm = line.match(/ seldepth (\d+)/); if (sm) info.seldepth = Number(sm[1]);
        const nm = line.match(/ nodes (\d+)/); if (nm) info.nodes = Number(nm[1]);
        const pm = line.match(/ nps (\d+)/); if (pm) info.nps = Number(pm[1]);
        const cm = line.match(/ score (cp|mate) (-?\d+)/);
        if (cm) { if (cm[1] === 'cp') { info.scoreCp = Number(cm[2]); info.scoreMate = null; } else { info.scoreMate = Number(cm[2]); info.scoreCp = null; } }
        const vm = line.match(/ pv (\S+)/); if (vm) info.pv = vm[1];
        const tm = line.match(/ time (\d+)/); if (tm) info.tMs = Number(tm[1]);
      };
      this._pending = (line) => {
        if (line.startsWith('info') && line.includes(' pv ')) { parseInfo(line); return; }
        if (line.startsWith('bestmove')) {
          if (finished) return;
          finished = true; clearTimeout(timer); clearTimeout(hardTimer);
          this._pending = null;
          const bm = line.split(/\s+/)[1];
          if (!bm || bm === '(none)' || bm === '0000') { reject(new Error('Stockfish returned no move')); return; }
          resolve({ uci: bm, meta: Object.assign({}, info, { timeMs: Math.round(performance.now() - t0) }) });
        }
      };
      this.worker.postMessage(go);
    });
  }
}

export class ModelEngine {
  constructor() {
    this.id = 'model';
    this.ready = false;
    this.progress = { loaded: 0, total: 0 };
    this.nextId = 1;
    this.pending = new Map();
    this.onProgress = null;
    this.worker = new Worker(new URL('./model-worker.js', import.meta.url), { type: 'module' });
    this.worker.onerror = (e) => { this.initError = 'model worker error: ' + (e.message || 'failed to load worker'); this._rejectReady(new Error(this.initError)); };
    this.worker.onmessage = (ev) => {
      const m = ev.data;
      if (m.type === 'progress') { this.progress = m; if (this.onProgress) this.onProgress(m); return; }
      if (m.type === 'ready') { this.ready = true; this.info = m; this._resolveReady(m); return; }
      if (m.type === 'initError') { this.initError = m.error; this._rejectReady(new Error(m.error)); return; }
      if (m.type === 'move' || m.type === 'moveError') {
        const p = this.pending.get(m.id);
        if (!p) return;
        this.pending.delete(m.id);
        if (m.type === 'move') p.resolve({ uci: m.uci, san: m.san, meta: m.meta });
        else p.reject(new Error(m.error));
      }
    };
    this.readyPromise = new Promise((resolve, reject) => { this._resolveReady = resolve; this._rejectReady = reject; });
    this.readyPromise.catch(() => {});
    this.worker.postMessage({
      type: 'init',
      modelUrl: new URL('../assets/model/chess_model.onnx', import.meta.url).href,
      metaUrl: new URL('../assets/model/meta.json', import.meta.url).href,
      ortDir: new URL('../assets/ort/', import.meta.url).href,
    });
  }

  async getMove(fen, knobs) {
    await this.readyPromise;
    const id = this.nextId++;
    const payload = Object.assign({ type: 'move', id, fen }, knobs);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage(payload);
    });
  }
}

export function createEngines() {
  return { random: new RandomEngine(), stockfish: new StockfishEngine(), model: new ModelEngine() };
}
