const ROWS = 6;
const COLUMNS = 7;
const DIRECTIONS = [[0, 1], [1, 0], [1, 1], [1, -1]];

class Board {
  constructor(moves = []) {
    this.grid = Array.from({ length: ROWS }, () => Array(COLUMNS).fill(0));
    this.heights = Array(COLUMNS).fill(0);
    this.moves = [];
    for (const column of moves) this.play(column);
  }

  clone() {
    const copy = new Board();
    copy.grid = this.grid.map((row) => row.slice());
    copy.heights = this.heights.slice();
    copy.moves = this.moves.slice();
    return copy;
  }

  get playerToMove() {
    return this.moves.length % 2 === 0 ? 1 : 2;
  }

  canPlay(column) {
    return column >= 0 && column < COLUMNS && this.heights[column] < ROWS;
  }

  legalMoves() {
    const moves = [];
    for (let c = 0; c < COLUMNS; c++) if (this.canPlay(c)) moves.push(c);
    return moves;
  }

  play(column) {
    if (!this.canPlay(column)) throw new Error("illegal move " + column);
    const row = ROWS - 1 - this.heights[column];
    this.grid[row][column] = this.playerToMove;
    this.heights[column] += 1;
    this.moves.push(column);
    return row;
  }

  undo() {
    const column = this.moves.pop();
    this.heights[column] -= 1;
    const row = ROWS - 1 - this.heights[column];
    this.grid[row][column] = 0;
    return column;
  }

  winningCells() {
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLUMNS; c++) {
        const player = this.grid[r][c];
        if (!player) continue;
        for (const [dr, dc] of DIRECTIONS) {
          const cells = [];
          for (let i = 0; i < 4; i++) {
            const rr = r + dr * i;
            const cc = c + dc * i;
            if (rr < 0 || rr >= ROWS || cc < 0 || cc >= COLUMNS || this.grid[rr][cc] !== player) break;
            cells.push([rr, cc]);
          }
          if (cells.length === 4) return { player, cells };
        }
      }
    }
    return null;
  }

  isWinningMove(column) {
    if (!this.canPlay(column)) return false;
    this.play(column);
    const won = this.lastMoveWon();
    this.undo();
    return won;
  }

  lastMoveWon() {
    if (!this.moves.length) return false;
    const column = this.moves[this.moves.length - 1];
    const row = ROWS - this.heights[column];
    const player = this.grid[row][column];
    for (const [dr, dc] of DIRECTIONS) {
      let count = 1;
      for (const sign of [1, -1]) {
        let rr = row + dr * sign;
        let cc = column + dc * sign;
        while (rr >= 0 && rr < ROWS && cc >= 0 && cc < COLUMNS && this.grid[rr][cc] === player) {
          count += 1;
          rr += dr * sign;
          cc += dc * sign;
        }
      }
      if (count >= 4) return true;
    }
    return false;
  }

  isFull() {
    return this.moves.length >= ROWS * COLUMNS;
  }

  isTerminal() {
    return this.lastMoveWon() || this.isFull();
  }

  result() {
    if (this.lastMoveWon()) return this.moves.length % 2 === 1 ? 1 : 2;
    if (this.isFull()) return 0;
    return null;
  }

  planes() {
    const me = this.playerToMove;
    const data = new Float32Array(2 * ROWS * COLUMNS);
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLUMNS; c++) {
        const value = this.grid[r][c];
        if (!value) continue;
        const plane = value === me ? 0 : 1;
        data[plane * 42 + r * 7 + c] = 1;
      }
    }
    return data;
  }
}

window.Board = Board;
window.ROWS = ROWS;
window.COLUMNS = COLUMNS;
