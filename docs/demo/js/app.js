import { Chess } from './chess.js';
import { createEngines, ENGINE_LABELS, KNOB_SPECS, defaultKnobs } from './engines.js';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const START_FEN = new Chess().fen();
const ENGINES = createEngines();
const PIECE_SETS = {
  solid: {
    wp: '♟', wn: '♞', wb: '♝', wr: '♜', wq: '♛', wk: '♚',
    bp: '♟', bn: '♞', bb: '♝', br: '♜', bq: '♛', bk: '♚',
  },
  classic: {
    wp: '♙', wn: '♘', wb: '♗', wr: '♖', wq: '♕', wk: '♔',
    bp: '♟', bn: '♞', bb: '♝', br: '♜', bq: '♛', bk: '♚',
  },
  letters: {
    wp: 'P', wn: 'N', wb: 'B', wr: 'R', wq: 'Q', wk: 'K',
    bp: 'p', bn: 'n', bb: 'b', br: 'r', bq: 'q', bk: 'k',
  },
};
function glyphFor(color, type) {
  const set = PIECE_SETS[S.pieceSet] || PIECE_SETS.solid;
  return set[color + type] || '';
}
const ENGINE_OPTIONS = [
  ['random', 'Random Sampler'],
  ['stockfish', 'Stockfish 19 (WASM)'],
  ['model', 'Tiny Chessformer (9.2M)'],
];

const S = {
  mode: 'play',
  playGame: null,
  playCfg: { side: 'w', opponent: 'stockfish' },
  playKnobs: { random: {}, stockfish: defaultKnobs('stockfish'), model: defaultKnobs('model') },
  arenaCfg: { a: 'model', b: 'stockfish', games: 1, opening: true },
  arenaKnobs: {
    A: { model: defaultKnobs('model'), stockfish: defaultKnobs('stockfish'), random: {} },
    B: { model: defaultKnobs('model'), stockfish: defaultKnobs('stockfish'), random: {} },
  },
  match: null,
  matchView: 0,
  pieceSet: 'solid',
  viewPly: 0,
  followLive: true,
  selected: null,
  promo: null,
  autoPlay: true,
  speedMs: 350,
  generation: 0,
  pendingNext: null,
  notice: null,
  noticeError: false,
};

// ---------------------------------------------------------------- helpers
function h(tag, attrs = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(e.dataset, v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of [].concat(children)) {
    if (c == null) continue;
    e.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return e;
}
const field = (labelText, inputEl, hint) => h('div', { class: 'field' }, [
  h('label', { class: 'flabel', text: labelText }), inputEl,
  hint ? h('div', { class: 'fhint', text: hint }) : null,
]);
function clampInt(v, lo, hi, def) {
  const n = Math.floor(Number(v));
  if (!isFinite(n)) return def;
  return Math.max(lo, Math.min(hi, n));
}

function knobsNode(prefix, engineId, values) {
  const box = h('div', { class: 'knobs' });
  const specs = KNOB_SPECS[engineId] || [];
  if (!specs.length) {
    box.append(h('div', { class: 'knobs-empty', text: 'Uniform random over all legal moves — no knobs.' }));
    return box;
  }
  for (const spec of specs) {
    const id = `${prefix}-knob-${spec.key}`;
    const val = values[spec.key] ?? spec.def;
    let input;
    if (spec.type === 'select') {
      input = h('select', { id, dataset: { key: spec.key } }, spec.options.map(([v, l]) => h('option', { value: v, selected: v === val }, l)));
    } else {
      input = h('input', { id, type: 'number', min: spec.min, max: spec.max, step: spec.step, value: val, dataset: { key: spec.key } });
    }
    box.append(h('label', { class: 'knob', for: id }, [
      h('span', { class: 'klabel', text: spec.label }), input,
      spec.hint ? h('span', { class: 'khint', text: spec.hint }) : null,
    ]));
  }
  return box;
}
function readKnobs(prefix, engineId) {
  const out = {};
  for (const spec of KNOB_SPECS[engineId] || []) {
    const e = $(`${prefix}-knob-${spec.key}`);
    if (!e) { out[spec.key] = spec.def; continue; }
    if (spec.type === 'select') out[spec.key] = e.value;
    else {
      let v = Number(e.value);
      if (!isFinite(v)) v = spec.def;
      out[spec.key] = Math.max(spec.min, Math.min(spec.max, v));
    }
  }
  return out;
}
function engineSelect(id, current) {
  return h('select', { id }, ENGINE_OPTIONS.map(([v, l]) => h('option', { value: v, selected: v === current }, l)));
}

// ---------------------------------------------------------------- setup panel
function renderSetup() {
  const root = $('setup');
  root.innerHTML = '';
  if (S.mode === 'play') {
    root.append(h('h2', { text: 'Play a game' }));
    const sideSel = h('select', { id: 'play-side' }, [['w', 'White'], ['b', 'Black'], ['random', 'Random side']].map(([v, l]) => h('option', { value: v, selected: S.playCfg.side === v }, l)));
    const oppSel = engineSelect('play-opp', S.playCfg.opponent);
    const knobsHost = h('div', { id: 'play-knobs' }, [knobsNode('play', S.playCfg.opponent, S.playKnobs[S.playCfg.opponent])]);
    oppSel.addEventListener('change', () => {
      S.playCfg.opponent = oppSel.value;
      knobsHost.innerHTML = '';
      knobsHost.append(knobsNode('play', oppSel.value, S.playKnobs[oppSel.value]));
    });
    root.append(field('Play as', sideSel, 'Pick White, Black, or let it be random.'));
    root.append(field('Opponent', oppSel, 'Random Sampler, Stockfish WASM, or Tiny Chessformer (ONNX).'));
    root.append(knobsHost);
    root.append(h('button', { id: 'start-play', class: 'primary big', onclick: () => startPlayGame() }, S.playGame && S.playGame.status === 'playing' ? 'Restart game' : 'Start game'));
    root.append(h('p', { class: 'muted small', text: 'Click a piece then a highlighted square to move. The engine replies automatically. Use ← / → / Home / End or the transport buttons to step through every ply.' }));
  } else {
    root.append(h('h2', { text: 'Arena — Side A vs Side B' }));
    const aSel = engineSelect('arena-a', S.arenaCfg.a);
    const bSel = engineSelect('arena-b', S.arenaCfg.b);
    const ka = h('div', { id: 'arena-knobsA' }, [knobsNode('arenaA', S.arenaCfg.a, S.arenaKnobs.A[S.arenaCfg.a])]);
    const kb = h('div', { id: 'arena-knobsB' }, [knobsNode('arenaB', S.arenaCfg.b, S.arenaKnobs.B[S.arenaCfg.b])]);
    aSel.addEventListener('change', () => { S.arenaCfg.a = aSel.value; ka.innerHTML = ''; ka.append(knobsNode('arenaA', aSel.value, S.arenaKnobs.A[aSel.value])); });
    bSel.addEventListener('change', () => { S.arenaCfg.b = bSel.value; kb.innerHTML = ''; kb.append(knobsNode('arenaB', bSel.value, S.arenaKnobs.B[bSel.value])); });
    root.append(h('div', { class: 'side-block' }, [h('div', { class: 'side-label', text: 'Side A' }), field('Engine', aSel), ka]));
    root.append(h('div', { class: 'side-block' }, [h('div', { class: 'side-label', text: 'Side B' }), field('Engine', bSel), kb]));
    const gamesIn = h('input', { id: 'arena-games', type: 'number', min: 1, max: 20, step: 1, value: S.arenaCfg.games });
    const openIn = h('input', { id: 'arena-opening', type: 'checkbox' });
    openIn.checked = !!S.arenaCfg.opening;
    root.append(field('Games in match', gamesIn, 'Sides swap colours every game.'));
    root.append(field('Random opening', openIn, 'Two random legal plies to diversify games.'));
    const auto = h('input', { id: 'arena-autoplay', type: 'checkbox' });
    auto.checked = S.autoPlay;
    auto.addEventListener('change', () => {
      S.autoPlay = auto.checked;
      if (auto.checked && S.pendingNext != null && S.match && !S.match.finished) startArenaGame(S.pendingNext);
      else render();
    });
    const speeds = [[120, 'Fast (0.12 s per move)'], [350, 'Normal (0.35 s)'], [700, 'Slow (0.7 s)'], [1400, 'Very slow (1.4 s)']];
    const speedSel = h('select', { id: 'arena-speed' }, speeds.map(([v, l]) => h('option', { value: v, selected: S.speedMs === v }, l)));
    speedSel.addEventListener('change', () => { S.speedMs = Number(speedSel.value); });
    root.append(h('div', { class: 'row2' }, [
      h('label', { class: 'knob inline', for: 'arena-autoplay' }, [h('span', { class: 'klabel', text: 'Auto-play moves' }), auto]),
      field('Move delay', speedSel),
    ]));
    root.append(h('button', { id: 'start-match', class: 'primary big', onclick: () => startArenaMatch() }, 'Start match'));
    root.append(h('p', { class: 'muted small', text: 'Knobs (search budget, decision rule, sampling) apply to whichever engine is selected on that side. Games run move by move and can be paused/replayed.' }));
  }
  const styleSel = h('select', { id: 'piece-style' }, [
    ['solid', 'Solid figurines (♟♞♝♜♛♚)'],
    ['classic', 'Classic — outline white, solid black'],
    ['letters', 'Letter tiles (K Q R B N P)'],
  ].map(([v, l]) => h('option', { value: v, selected: S.pieceSet === v }, l)));
  styleSel.addEventListener('change', () => { S.pieceSet = styleSel.value; render(); });
  root.append(h('hr', { class: 'rule' }));
  root.append(field('Piece style', styleSel, 'Switches the piece shapes drawn on the board.'));
}

// ---------------------------------------------------------------- games
function currentGame() {
  if (S.mode === 'play') return S.playGame;
  if (!S.match || !S.match.games.length) return null;
  const i = Math.max(0, Math.min(S.matchView, S.match.games.length - 1));
  return S.match.games[i];
}

function detectEnd(g) {
  const c = g.chess;
  let r = null;
  if (c.isCheckmate()) r = { text: c.turn() === 'w' ? '0-1' : '1-0', reason: 'checkmate' };
  else if (c.isStalemate()) r = { text: '½-½', reason: 'stalemate' };
  else if (c.isInsufficientMaterial()) r = { text: '½-½', reason: 'insufficient material' };
  else if (c.isThreefoldRepetition()) r = { text: '½-½', reason: 'threefold repetition' };
  else if (c.isDraw()) r = { text: '½-½', reason: 'fifty-move rule' };
  else if (g.moves.length >= 300) r = { text: '½-½', reason: 'move limit (150 moves)' };
  if (r) { g.result = r; g.status = 'over'; return true; }
  return false;
}

function applyRecord(g, mv) {
  let res = null;
  try {
    res = g.chess.move({ from: mv.uci.slice(0, 2), to: mv.uci.slice(2, 4), promotion: mv.uci.length > 4 ? mv.uci[4] : undefined });
  } catch (_) { res = null; }
  if (!res) return null;
  const rec = {
    ply: g.moves.length + 1, uci: mv.uci, san: res.san, color: res.color, piece: res.piece,
    captured: res.captured || null, promotion: res.promotion || null,
    engineId: mv.engineId, label: mv.label,
    meta: Object.assign({ timeMs: mv.timeMs ?? null }, mv.meta || {}),
    fenAfter: g.chess.fen(), check: g.chess.isCheck(), mate: g.chess.isCheckmate(),
  };
  g.moves.push(rec);
  if (S.followLive && currentGame() === g) S.viewPly = g.moves.length;
  detectEnd(g);
  return rec;
}

function makeGame(opts) {
  const g = {
    mode: opts.mode, label: opts.label || '', chess: new Chess(), moves: [], startFen: START_FEN,
    white: opts.white, black: opts.black, humanColor: opts.humanColor || null, aColor: opts.aColor || null,
    status: 'playing', result: null, matchIndex: opts.matchIndex ?? null, resultRecorded: false, _driving: false,
  };
  if (opts.opening) {
    for (let i = 0; i < 2; i++) {
      const ms = g.chess.moves({ verbose: true });
      const m = ms[Math.floor(Math.random() * ms.length)];
      applyRecord(g, {
        uci: m.from + m.to + (m.promotion || ''), engineId: 'opening', label: ENGINE_LABELS.opening,
        meta: { nLegal: ms.length, topProb: 1 / ms.length, timeMs: 0 }, timeMs: 0,
      });
    }
  }
  return g;
}

function setNotice(text, isError = false) {
  S.notice = text;
  S.noticeError = !!isError;
  renderStatus(currentGame());
}

function startPlayGame() {
  S.playCfg.side = $('play-side').value;
  S.playCfg.opponent = $('play-opp').value;
  S.playKnobs[S.playCfg.opponent] = readKnobs('play', S.playCfg.opponent);
  S.generation++;
  const opp = S.playCfg.opponent;
  const humanColor = S.playCfg.side === 'random' ? (Math.random() < 0.5 ? 'w' : 'b') : S.playCfg.side;
  const oppSide = { engineId: opp, label: ENGINE_LABELS[opp], knobs: Object.assign({}, S.playKnobs[opp]) };
  const humanSide = { engineId: 'human', label: 'You', knobs: {} };
  const g = makeGame({
    mode: 'play', humanColor,
    white: humanColor === 'w' ? humanSide : oppSide,
    black: humanColor === 'w' ? oppSide : humanSide,
    label: 'Play vs ' + ENGINE_LABELS[opp],
  });
  S.playGame = g;
  S.viewPly = 0; S.followLive = true; S.selected = null; S.promo = null;
  S.notice = null; S.noticeError = false;
  renderSetup();
  render();
  kick(g);
}

function startArenaMatch() {
  S.arenaCfg.a = $('arena-a').value;
  S.arenaCfg.b = $('arena-b').value;
  S.arenaKnobs.A[S.arenaCfg.a] = readKnobs('arenaA', S.arenaCfg.a);
  S.arenaKnobs.B[S.arenaCfg.b] = readKnobs('arenaB', S.arenaCfg.b);
  S.arenaCfg.games = clampInt($('arena-games').value, 1, 20, 1);
  S.arenaCfg.opening = $('arena-opening').checked;
  S.generation++;
  S.match = {
    n: S.arenaCfg.games, games: [], aWins: 0, bWins: 0, draws: 0, finished: false,
    opening: S.arenaCfg.opening,
    a: { engineId: S.arenaCfg.a, label: ENGINE_LABELS[S.arenaCfg.a], knobs: Object.assign({}, S.arenaKnobs.A[S.arenaCfg.a]) },
    b: { engineId: S.arenaCfg.b, label: ENGINE_LABELS[S.arenaCfg.b], knobs: Object.assign({}, S.arenaKnobs.B[S.arenaCfg.b]) },
  };
  S.pendingNext = null;
  S.matchView = 0;
  S.notice = null; S.noticeError = false;
  startArenaGame(0);
}

function startArenaGame(index) {
  const m = S.match;
  if (!m) return;
  const aColor = index % 2 === 0 ? 'w' : 'b';
  const A = { engineId: m.a.engineId, label: m.a.label, knobs: m.a.knobs };
  const B = { engineId: m.b.engineId, label: m.b.label, knobs: m.b.knobs };
  const g = makeGame({
    mode: 'arena', matchIndex: index, aColor, opening: m.opening,
    white: aColor === 'w' ? A : B, black: aColor === 'w' ? B : A,
    label: `Game ${index + 1}`,
  });
  m.games.push(g);
  S.matchView = m.games.length - 1;
  S.viewPly = g.moves.length; S.followLive = true; S.selected = null; S.promo = null;
  S.pendingNext = null;
  render();
  kick(g);
}

function kick(g) {
  if (!g || g._driving || g.status !== 'playing') return;
  const token = ++S.generation;
  g._driving = true;
  driver(g, token)
    .catch((e) => setNotice('Driver error: ' + ((e && e.message) || e), true))
    .finally(() => { g._driving = false; });
}

async function driver(g, token) {
  while (token === S.generation) {
    if (g.status !== 'playing') return;
    if (g.mode === 'arena') {
      while (token === S.generation && !S.autoPlay) await sleep(120);
      if (token !== S.generation) return;
    }
    const turn = g.chess.turn();
    if (g.mode === 'play' && turn === g.humanColor) return;
    const delay = g.mode === 'arena' ? Math.max(0, S.speedMs) : 140;
    if (g.mode === 'arena' || g.moves.length > 0) await sleep(delay);
    if (token !== S.generation || g.status !== 'playing') return;
    if (g.mode === 'arena' && !S.autoPlay) continue;
    const side = turn === 'w' ? g.white : g.black;
    let res;
    try {
      renderStatus(g);
      res = await ENGINES[side.engineId].getMove(g.chess.fen(), side.knobs, g.chess);
    } catch (e) {
      setNotice(`${side.label} failed: ${(e && e.message) || e}`, true);
      return;
    }
    if (token !== S.generation || g.status !== 'playing') return;
    const rec = applyRecord(g, {
      uci: res.uci, engineId: side.engineId, label: side.label,
      meta: res.meta || {}, timeMs: res.meta && res.meta.timeMs != null ? res.meta.timeMs : null,
    });
    render();
    if (!rec) { setNotice(`${side.label} produced an illegal move: ${res.uci}`, true); return; }
    if (g.status === 'over') { await afterGameOver(g, token); return; }
  }
}

async function afterGameOver(g, token) {
  setNotice(null);
  if (g.mode !== 'arena' || !S.match) { render(); return; }
  const m = S.match;
  if (!g.resultRecorded) {
    g.resultRecorded = true;
    const t = g.result.text;
    if (t === '1-0' || t === '0-1') {
      const wc = t === '1-0' ? 'w' : 'b';
      if (wc === g.aColor) m.aWins++; else m.bWins++;
    } else m.draws++;
  }
  if ((g.matchIndex ?? -1) >= m.n - 1) { m.finished = true; render(); return; }
  if (!S.autoPlay) { S.pendingNext = g.matchIndex + 1; render(); return; }
  render();
  await sleep(1600);
  if (token !== S.generation || S.mode !== 'arena' || S.match !== m) return;
  if (!S.autoPlay) { S.pendingNext = g.matchIndex + 1; render(); return; }
  startArenaGame(g.matchIndex + 1);
}

// ---------------------------------------------------------------- human play
function canHumanMove(g) {
  return !!g && g.mode === 'play' && g.status === 'playing' && g.chess.turn() === g.humanColor && S.viewPly === g.moves.length && !S.promo;
}

function playHumanMove(g, from, to, promo) {
  S.selected = null;
  S.promo = null;
  const rec = applyRecord(g, { uci: from + to + (promo || ''), engineId: 'human', label: 'You', meta: {}, timeMs: null });
  render();
  if (!rec) { setNotice('Illegal move.', true); return; }
  if (g.status === 'over') return;
  kick(g);
}

function onSquareClick(sq) {
  const g = currentGame();
  if (!g) return;
  if (!canHumanMove(g)) {
    if (g.mode === 'play' && g.status === 'playing' && g.chess.turn() !== g.humanColor && S.viewPly === g.moves.length) {
      setNotice('It is the engine’s turn — wait for its move.');
    }
    return;
  }
  const c = g.chess;
  const sel = S.selected;
  if (sel) {
    const ms = c.moves({ verbose: true }).filter((m) => m.from === sel && m.to === sq);
    if (ms.length) {
      if (ms[0].promotion) { S.promo = { from: sel, to: sq }; render(); return; }
      playHumanMove(g, sel, sq, null);
      return;
    }
  }
  const p = c.get(sq);
  S.selected = p && p.color === c.turn() ? sq : null;
  render();
}

function findKing(c, color) {
  for (const row of c.board()) for (const cell of row) {
    if (cell && cell.type === 'k' && cell.color === color) return cell.square;
  }
  return null;
}

// ---------------------------------------------------------------- rendering
function goTo(ply) {
  const g = currentGame();
  if (!g) return;
  const p = Math.max(0, Math.min(g.moves.length, ply));
  S.viewPly = p;
  S.followLive = p === g.moves.length;
  S.selected = null;
  S.promo = null;
  render();
}

function renderBoard(g) {
  const board = $('board');
  board.innerHTML = '';
  const promo = $('promo');
  promo.innerHTML = '';
  promo.classList.add('hidden');
  if (!g) {
    // No game yet: show the standard starting position (read-only preview).
    g = { mode: 'play', humanColor: 'w', startFen: START_FEN, moves: [], chess: null };
    S.viewPly = 0;
    S.selected = null;
    S.promo = null;
  }
  board.classList.remove('empty');
  const viewFen = S.viewPly === 0 ? g.startFen : g.moves[S.viewPly - 1].fenAfter;
  const vc = new Chess(viewFen);
  const flipped = g.mode === 'play' && g.humanColor === 'b';
  const files = flipped ? ['h', 'g', 'f', 'e', 'd', 'c', 'b', 'a'] : ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
  const ranks = flipped ? [1, 2, 3, 4, 5, 6, 7, 8] : [8, 7, 6, 5, 4, 3, 2, 1];
  const targets = new Set();
  if (S.selected && canHumanMove(g)) {
    for (const m of g.chess.moves({ verbose: true })) if (m.from === S.selected) targets.add(m.to);
  }
  const last = S.viewPly > 0 ? g.moves[S.viewPly - 1] : null;
  const lastFrom = last ? last.uci.slice(0, 2) : null;
  const lastTo = last ? last.uci.slice(2, 4) : null;
  const checkSq = vc.isCheck() ? findKing(vc, vc.turn()) : null;
  for (const rk of ranks) {
    for (const fl of files) {
      const sq = fl + rk;
      const piece = vc.get(sq);
      const light = ((fl.charCodeAt(0) - 97) + rk) % 2 === 0;
      const cls = ['sq', light ? 'lt' : 'dk'];
      if (sq === S.selected) cls.push('sel');
      if (targets.has(sq)) { cls.push('target'); if (piece) cls.push('occ'); }
      if (sq === lastFrom || sq === lastTo) cls.push('last');
      if (sq === checkSq) cls.push('check');
      const cell = h('div', { class: cls.join(' '), dataset: { sq }, onclick: () => onSquareClick(sq) });
      if (piece) cell.append(h('span', { class: 'pc ' + piece.color + (S.pieceSet === 'letters' ? ' letters' : ''), text: glyphFor(piece.color, piece.type) }));
      if (rk === ranks[ranks.length - 1]) cell.append(h('span', { class: 'cf', text: fl }));
      if (fl === files[0]) cell.append(h('span', { class: 'cr', text: rk }));
      board.append(cell);
    }
  }
  if (S.promo) {
    promo.classList.remove('hidden');
    promo.append(h('div', { class: 'promo-title', text: 'Promote to' }));
    for (const pc of ['q', 'r', 'b', 'n']) {
      promo.append(h('button', {
        class: 'promo-btn ' + (g.humanColor === 'b' ? 'b' : 'w'),
        onclick: () => playHumanMove(g, S.promo.from, S.promo.to, pc),
        title: pc.toUpperCase(),
      }, glyphFor(g.humanColor || 'w', pc)));
    }
  }
}

function knobsSummary(engineId, k) {
  if (!k) return '';
  if (engineId === 'random') return 'uniform';
  if (engineId === 'stockfish') {
    const bits = [];
    if (Number(k.nodes) > 0) bits.push('nodes ' + k.nodes);
    if (Number(k.depth) > 0) bits.push('depth ' + k.depth);
    if (Number(k.movetime) > 0) bits.push(k.movetime + ' ms');
    bits.push('skill ' + k.skill);
    return bits.join(' · ');
  }
  if (engineId === 'model') {
    if (k.mode === 'mcts') return `MCTS ${k.sims} sims · c ${k.c_puct}`;
    if (k.mode === 'sample') return `sample · T ${k.temperature}`;
    return 'greedy';
  }
  return '';
}

function renderPlayers(g) {
  for (const [pid, color] of [['player-top', null], ['player-bottom', null]]) {
    const box = $(pid);
    box.innerHTML = '';
    if (!g) continue;
    const flipped = g.mode === 'play' && g.humanColor === 'b';
    const bottomColor = flipped ? 'b' : 'w';
    const c = pid === 'player-bottom' ? bottomColor : (bottomColor === 'w' ? 'b' : 'w');
    const s = c === 'w' ? g.white : g.black;
    const turn = g.chess.turn() === c && g.status === 'playing';
    const thinking = turn && ((g.mode === 'play' && s.engineId !== 'human') || (g.mode === 'arena' && S.autoPlay));
    const name = s.engineId === 'human' ? (c === 'w' ? 'You — White' : 'You — Black') : s.label;
    const tag = g.mode === 'arena' ? (c === g.aColor ? 'Side A' : 'Side B') : (c === 'w' ? 'White' : 'Black');
    box.className = 'playerbar' + (turn ? ' turn' : '');
    box.append(h('span', { class: 'dot ' + c }));
    box.append(h('span', { class: 'pname', text: name }));
    box.append(h('span', { class: 'ptag', text: tag }));
    if (s.engineId !== 'human' && g.mode !== 'play') box.append(h('span', { class: 'pknobs', text: knobsSummary(s.engineId, s.knobs) }));
    else if (g.mode === 'play' && s.engineId !== 'human') box.append(h('span', { class: 'pknobs', text: knobsSummary(s.engineId, s.knobs) }));
    if (thinking) box.append(h('span', { class: 'thinking', text: 'thinking…' }));
    if (g.mode === 'arena') {
      box.append(h('span', {
        class: 'pchips',
        text: ' · ' + (s.engineId === 'random' ? 'random' : knobsSummary(s.engineId, s.knobs)),
      }));
    }
  }
}

function renderStatus(g) {
  const box = $('game-status');
  box.innerHTML = '';
  if (!g) {
    box.append(h('div', { class: 'gs-main', text: S.mode === 'play' ? 'No game yet' : 'No match yet' }));
    box.append(h('div', { class: 'gs-sub', text: S.mode === 'play' ? 'Pick an opponent and press Start game.' : 'Pick Side A and Side B, then press Start match.' }));
    return;
  }
  let main = '', sub = '';
  if (g.status === 'over') {
    main = `Game over · ${g.result.text}`;
    sub = g.result.reason;
  } else if (g.status === 'stopped') {
    main = 'Game stopped';
    sub = 'You switched mode — start a new game.';
  } else if (S.mode !== 'play' ? S.matchView !== S.match.games.length - 1 : S.viewPly !== g.moves.length) {
    const rec = S.viewPly > 0 ? g.moves[S.viewPly - 1] : null;
    main = S.viewPly === 0 ? 'Reviewing start position' : `Reviewing ply ${S.viewPly} / ${g.moves.length}`;
    sub = rec ? `${rec.color === 'w' ? 'White' : 'Black'} (${rec.label}) played ${rec.san}` : 'Press ▶ / End to return to live.';
  } else if (g.mode === 'play') {
    const turn = g.chess.turn();
    if (turn === g.humanColor) {
      main = `Your move (${turn === 'w' ? 'White' : 'Black'})`;
      sub = g.chess.isCheck() ? 'You are in check.' : 'Click a piece, then a highlighted square.';
    } else {
      const s = turn === 'w' ? g.white : g.black;
      main = `${s.label} is thinking…`;
      sub = `${turn === 'w' ? 'White' : 'Black'} to move`;
    }
  } else {
    const turn = g.chess.turn();
    const s = turn === 'w' ? g.white : g.black;
    main = `${s.label} to move`;
    sub = S.autoPlay ? 'Auto-play is running.' : 'Auto-play is paused — enable it in the panel to continue.';
  }
  box.append(h('div', { class: 'gs-main', text: main }));
  box.append(h('div', { class: 'gs-sub', text: sub }));
  if (g.status === 'over' && g.mode === 'play') {
    box.append(h('button', { class: 'primary', onclick: () => startPlayGame() }, 'New game'));
  }
  if (S.notice) box.append(h('div', { class: 'notice' + (S.noticeError ? ' err' : ''), text: S.notice }));
}

function renderTransport(g) {
  const n = g ? g.moves.length : 0;
  $('ply-label').textContent = g ? `Ply ${S.viewPly} / ${n}${n ? ` · move ${Math.ceil(S.viewPly / 2)}` : ''}` : '—';
  $('nav-first').disabled = !g || S.viewPly === 0;
  $('nav-prev').disabled = !g || S.viewPly === 0;
  $('nav-next').disabled = !g || S.viewPly >= n;
  $('nav-last').disabled = !g || S.viewPly >= n;
  const live = $('btn-live');
  if (g && S.viewPly < n) live.classList.remove('hidden');
  else live.classList.add('hidden');
}

function renderMoves(g) {
  const box = $('moves');
  box.innerHTML = '';
  $('moves-count').textContent = g ? `${g.moves.length} plies` : '';
  if (!g) return;
  for (let i = 0; i < g.moves.length; i += 2) {
    const row = h('div', { class: 'mv-row' });
    row.append(h('span', { class: 'mv-num', text: `${i / 2 + 1}.` }));
    for (const k of [i, i + 1]) {
      if (k >= g.moves.length) { row.append(h('span', { class: 'mv-empty' })); continue; }
      const rec = g.moves[k];
      row.append(h('button', {
        class: 'mv' + (S.viewPly === k + 1 ? ' cur' : '') + (rec.engineId === 'opening' ? ' opening' : ''),
        dataset: { ply: k + 1 },
        title: `${rec.label} · ${rec.san}`,
        onclick: () => goTo(k + 1),
      }, rec.san));
    }
    box.append(row);
  }
  const cur = box.querySelector('.mv.cur');
  if (cur) cur.scrollIntoView({ block: 'nearest' });
}

const fmtSigned = (x, d = 2) => (x >= 0 ? '+' : '') + x.toFixed(d);
const evalText = (v) => `${fmtSigned(v, 3)} (mover win-score ${(((v + 1) / 2) * 100).toFixed(1)}%)`;

function renderDetail(g) {
  const box = $('move-detail');
  box.innerHTML = '';
  if (!g) return;
  if (S.viewPly === 0) {
    box.append(h('div', { class: 'md-head' }, [h('b', { text: 'Start position' })]));
    box.append(h('div', { class: 'md-sub', text: g.mode === 'play'
      ? `You play ${g.humanColor === 'w' ? 'White' : 'Black'} vs ${(g.humanColor === 'w' ? g.black : g.white).label}`
      : `${g.label} · Side A (${g.aColor === 'w' ? 'White' : 'Black'}) vs Side B` }));
    if (g.moves.length >= 2 && g.moves[0].engineId === 'opening') box.append(h('div', { class: 'md-sub', text: 'Opening: 2 random legal plies.' }));
    return;
  }
  const rec = g.moves[S.viewPly - 1];
  const mover = rec.color === 'w' ? 'White' : 'Black';
  const moveNo = Math.ceil(rec.ply / 2);
  const title = `${moveNo}${rec.color === 'b' ? '...' : '.'} ${rec.san}`;
  box.append(h('div', { class: 'md-head' }, [
    h('b', { text: title }),
    h('span', { class: 'md-mover ' + rec.color, text: mover }),
  ]));
  box.append(h('div', { class: 'md-sub', text: `${rec.label} · ply ${rec.ply}${rec.captured ? ` · captures ${rec.captured}` : ''}${rec.promotion ? ' · promotion' : ''}` }));
  const rows = h('div', { class: 'md-rows' });
  const add = (k, v) => rows.append(h('div', { class: 'md-row' }, [h('span', { class: 'k', text: k }), h('span', { class: 'v', text: v })]));
  const m = rec.meta || {};
  if (m.timeMs != null) add('Think time', `${(m.timeMs / 1000).toFixed(2)} s`);
  if (rec.engineId === 'stockfish') {
    add('Engine', 'Stockfish 19 (WASM)');
    add('Depth', `${m.depth || '—'}${m.seldepth ? ' / ' + m.seldepth : ''}`);
    add('Nodes', m.nodes ? Number(m.nodes).toLocaleString() : '—');
    if (m.scoreMate != null) add('Score (mover POV)', m.scoreMate > 0 ? `mate in ${m.scoreMate}` : `mated in ${Math.abs(m.scoreMate)}`);
    else if (m.scoreCp != null) add('Score (mover POV)', `${fmtSigned(m.scoreCp / 100, 2)} pawns`);
    if (m.nps) add('Speed', `${Math.round(m.nps / 1000)} knps`);
    if (m.pv) add('PV first move', m.pv);
  } else if (rec.engineId === 'model') {
    add('Engine', 'Tiny Chessformer (9.2M, ONNX)');
    if (m.value != null) add('Value (mover POV)', evalText(m.value));
    if (m.mode === 'mcts') {
      add('Search', `MCTS ${m.sims} sims · c_puct ${m.c_puct}`);
      if (m.bestVisits != null) add('Best-move visits', `${m.bestVisits} / ${m.sims}`);
      if (m.bestQ != null) add('Best-move mean value', fmtSigned(m.bestQ, 3));
      add('Prior P(best move)', m.topProb != null ? (100 * m.topProb).toFixed(1) + '%' : '—');
    } else {
      add('Decision rule', m.mode === 'sample' ? `Sample · T=${m.temperature}` : 'Greedy (argmax)');
      add(m.mode === 'sample' ? 'Chosen-move prob.' : 'Top-move prob.', m.topProb != null ? (100 * m.topProb).toFixed(1) + '%' : '—');
    }
    if (m.nLegal != null) add('Legal moves', String(m.nLegal));
  } else if (rec.engineId === 'random') {
    add('Engine', 'Random Sampler');
    add('Rule', `uniform over ${m.nLegal} legal moves (p=${(100 * (m.topProb ?? 0)).toFixed(1)}%)`);
  } else if (rec.engineId === 'opening') {
    add('Opening', `random legal move (uniform over ${m.nLegal})`);
  } else if (rec.engineId === 'human') {
    add('Player', 'You');
  }
  box.append(rows);
}

function renderArena() {
  const box = $('arena-board');
  box.innerHTML = '';
  if (S.mode !== 'arena') { box.classList.add('hidden'); return; }
  box.classList.remove('hidden');
  const m = S.match;
  if (!m) {
    box.append(h('div', { class: 'muted small', text: 'No match yet — configure sides and start a match.' }));
    return;
  }
  box.append(h('div', { class: 'score' }, [
    h('span', { class: 'team', text: 'A · ' + m.a.label }),
    h('span', { class: 'pts', text: `${m.aWins} – ${m.bWins}` }),
    h('span', { class: 'team', text: m.b.label + ' · B' }),
  ]));
  box.append(h('div', { class: 'muted small', text: `${m.draws} draw${m.draws === 1 ? '' : 's'} · ${m.games.length} / ${m.n} games${m.finished ? ' · match finished' : ''} · A is White in odd games` }));
  const chips = h('div', { class: 'chips' });
  m.games.forEach((g, i) => {
    chips.append(h('button', {
      class: 'chip' + (i === S.matchView ? ' active' : ''),
      onclick: () => { S.matchView = i; S.viewPly = g.moves.length; S.followLive = true; S.selected = null; S.promo = null; render(); },
    }, `G${i + 1} ${g.status === 'over' ? g.result.text : '…'}`));
  });
  box.append(chips);
  if (S.pendingNext != null) {
    box.append(h('button', { class: 'primary', onclick: () => startArenaGame(S.pendingNext) }, `Next game (G${S.pendingNext + 1}) →`));
  }
  if (m.finished) {
    box.append(h('button', { class: 'primary', onclick: () => startArenaMatch() }, 'Rematch (same settings)'));
  }
}

function render() {
  const g = currentGame();
  if (g && S.viewPly > g.moves.length) S.viewPly = g.moves.length;
  renderBoard(g);
  renderPlayers(g);
  renderStatus(g);
  renderTransport(g);
  renderMoves(g);
  renderDetail(g);
  renderArena();
}

function setMode(mode) {
  if (S.mode === mode) return;
  S.generation++;
  for (const g of (S.match ? S.match.games : [])) if (g.status === 'playing') g.status = 'stopped';
  if (S.playGame && S.playGame.status === 'playing') S.playGame.status = 'stopped';
  S.mode = mode;
  for (const b of $('mode-tabs').children) b.classList.toggle('active', b.dataset.mode === mode);
  S.selected = null; S.promo = null; S.pendingNext = null;
  S.notice = 'Previous game stopped — start a new one.';
  S.noticeError = false;
  const g = currentGame();
  S.viewPly = g ? g.moves.length : 0;
  S.followLive = true;
  renderSetup();
  render();
}

// ---------------------------------------------------------------- init
function initBadges() {
  const sf = $('badge-stockfish');
  ENGINES.stockfish.readyPromise.then(() => {
    sf.textContent = 'Stockfish 19 WASM · ready';
    sf.classList.add('ok');
  }).catch((e) => {
    sf.textContent = 'Stockfish: ' + ((e && e.message) || e);
    sf.classList.add('err');
  });
  const mb = $('badge-model');
  ENGINES.model.onProgress = (p) => {
    const pct = p.total ? Math.round((100 * p.loaded) / p.total) : 0;
    mb.textContent = `Model: downloading ${pct}% (${(p.loaded / 1e6).toFixed(1)} MB)`;
  };
  ENGINES.model.readyPromise.then((info) => {
    const st = info.selfTest;
    if (st.ok) {
      mb.textContent = `Model ready · self-test ✓ (Δv ${st.maxValueDiff.toExponential(1)}, Δlogit ${st.maxLogitDiff.toExponential(1)}, ${(info.loadMs / 1000).toFixed(1)} s)`;
      mb.classList.add('ok');
    } else {
      mb.textContent = `Model loaded · self-test FAILED (Δv ${st.maxValueDiff.toExponential(1)}, Δlogit ${st.maxLogitDiff.toExponential(1)})`;
      mb.classList.add('err');
    }
    mb.title = JSON.stringify(st.per, null, 1);
    window.__chessDebug = Object.assign(window.__chessDebug || {}, { modelReady: true, selfTest: st, modelInfo: info });
  }).catch((e) => {
    mb.textContent = 'Model: ' + ((e && e.message) || e);
    mb.classList.add('err');
    window.__chessDebug = Object.assign(window.__chessDebug || {}, { modelReady: false, modelError: String((e && e.message) || e) });
  });
}

function wire() {
  for (const b of $('mode-tabs').children) b.addEventListener('click', () => setMode(b.dataset.mode));
  $('nav-first').addEventListener('click', () => goTo(0));
  $('nav-prev').addEventListener('click', () => goTo(S.viewPly - 1));
  $('nav-next').addEventListener('click', () => goTo(S.viewPly + 1));
  $('nav-last').addEventListener('click', () => { const g = currentGame(); goTo(g ? g.moves.length : 0); });
  $('btn-live').addEventListener('click', () => { const g = currentGame(); goTo(g ? g.moves.length : 0); });
  window.addEventListener('keydown', (e) => {
    const tag = e.target && e.target.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.key === 'ArrowLeft') { goTo(S.viewPly - 1); e.preventDefault(); }
    else if (e.key === 'ArrowRight') { goTo(S.viewPly + 1); e.preventDefault(); }
    else if (e.key === 'Home') { goTo(0); e.preventDefault(); }
    else if (e.key === 'End') { const g = currentGame(); goTo(g ? g.moves.length : 0); e.preventDefault(); }
  });
}

function init() {
  wire();
  initBadges();
  renderSetup();
  render();
  window.__chessDebug = Object.assign(window.__chessDebug || {}, {
    S, ENGINES, currentGame, goTo, startPlayGame, startArenaMatch, startArenaGame, setMode, render, renderSetup,
  });
  window.__appReady = true;
}

init();
