const CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6];
const WIN_SCORE = 1000000;
const WEIGHTS = [0, 1, 5, 40, 0];

const WINDOWS = (() => {
  const windows = [];
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 7; c++) {
      for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [-1, 1]]) {
        const endR = r + 3 * dr;
        const endC = c + 3 * dc;
        if (endR < 0 || endR >= 6 || endC < 0 || endC >= 7) continue;
        const cells = [];
        for (let i = 0; i < 4; i++) cells.push([r + dr * i, c + dc * i]);
        windows.push(cells);
      }
    }
  }
  return windows;
})();

function heuristic(board) {
  const me = board.playerToMove;
  let score = 0;
  for (const cells of WINDOWS) {
    let mine = 0;
    let theirs = 0;
    for (const [r, c] of cells) {
      const v = board.grid[r][c];
      if (v === me) mine += 1;
      else if (v) theirs += 1;
    }
    if (theirs === 0) score += WEIGHTS[mine];
    else if (mine === 0) score -= WEIGHTS[theirs];
  }
  for (let r = 0; r < 6; r++) {
    const v = board.grid[r][3];
    if (v === me) score += 3;
    else if (v) score -= 3;
  }
  return score;
}

function negamax(board, depth, alpha, beta, ply) {
  const legal = board.legalMoves();
  if (!legal.length) return 0;
  for (const c of legal) if (board.isWinningMove(c)) return WIN_SCORE - ply - 1;
  if (depth <= 0) return heuristic(board);
  let best = -Infinity;
  for (const c of CENTER_ORDER) {
    if (!board.canPlay(c)) continue;
    board.play(c);
    const value = board.isFull() ? 0 : -negamax(board, depth - 1, -beta, -alpha, ply + 1);
    board.undo();
    if (value > best) best = value;
    if (value > alpha) alpha = value;
    if (alpha >= beta) break;
  }
  return best;
}

function columnScores(board, depth) {
  const scores = {};
  const work = board.clone();
  for (const c of CENTER_ORDER) {
    if (!work.canPlay(c)) continue;
    if (work.isWinningMove(c)) {
      scores[c] = WIN_SCORE;
      continue;
    }
    work.play(c);
    scores[c] = work.isFull() ? 0 : -negamax(work, depth - 1, -Infinity, Infinity, 1);
    work.undo();
  }
  return scores;
}

function scoreToValue(score) {
  if (score >= WIN_SCORE - 10000) return 1;
  if (score <= -WIN_SCORE + 10000) return -1;
  return 0.95 * Math.tanh(score / 150);
}

function immediateTactic(board) {
  const legal = board.legalMoves();
  for (const c of legal) if (board.isWinningMove(c)) return c;
  for (const c of legal) if (opponentWinsAt(board, c)) return c;
  return null;
}

function opponentWinsAt(board, column) {
  if (!board.canPlay(column)) return false;
  const row = 5 - board.heights[column];
  const opponent = board.playerToMove === 1 ? 2 : 1;
  board.grid[row][column] = opponent;
  let won = false;
  for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
    let count = 1;
    for (const sign of [1, -1]) {
      let rr = row + dr * sign;
      let cc = column + dc * sign;
      while (rr >= 0 && rr < 6 && cc >= 0 && cc < 7 && board.grid[rr][cc] === opponent) {
        count += 1;
        rr += dr * sign;
        cc += dc * sign;
      }
    }
    if (count >= 4) won = true;
  }
  board.grid[row][column] = 0;
  return won;
}

const MINIMAX_LEVELS = {
  easy: { depth: 1, random: 0.3, noise: 30 },
  medium: { depth: 3, random: 0, noise: 10 },
  hard: { depth: 6, random: 0, noise: 0 },
  impossible: { depth: 7, random: 0, noise: 0 }
};

function minimaxMove(board, level) {
  const settings = MINIMAX_LEVELS[level] || MINIMAX_LEVELS.medium;
  const legal = board.legalMoves();
  if (settings.random && Math.random() < settings.random) {
    return { move: legal[Math.floor(Math.random() * legal.length)], scores: null };
  }
  const scores = columnScores(board, settings.depth);
  const best = Math.max(...Object.values(scores));
  const tolerance = Math.abs(best) < WIN_SCORE - 10000 ? settings.noise : 0;
  const candidates = Object.keys(scores).map(Number).filter((c) => scores[c] >= best - tolerance);
  const move = tolerance > 0
    ? candidates[Math.floor(Math.random() * candidates.length)]
    : candidates.sort((a, b) => CENTER_ORDER.indexOf(a) - CENTER_ORDER.indexOf(b))[0];
  const values = {};
  for (const c of Object.keys(scores)) values[c] = scoreToValue(scores[c]);
  return { move, scores: values };
}

window.Minimax = { minimaxMove, columnScores, scoreToValue, immediateTactic, opponentWinsAt, heuristic };
