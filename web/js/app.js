(() => {
  const TAUNTS = {
    start: ["Ready to lose? I polished my bits.", "New game, new luck. You'll need it.", "I promise to be nice. That was a lie."],
    winning: ["I can already see the win. It's purple.", "The plan is working. You, not so much.", "My eval bar is as full as my confidence."],
    losing: ["I'm only letting you win so you come back.", "Wait, who taught you that?", "This is just a small dent in my Elo."],
    aiWins: ["GG! The second G stands for 'got you'.", "Victory! I'm dancing now. In binary.", "Saving this one under 'Easy Wins'."],
    humanWins: ["What?! That must be a glitch in the matrix.", "Fine, you may brag today. Only today.", "My Elo just squeaked."],
    draw: ["A draw. We're both winners. Me a little more.", "Fine, ceasefire. Until the rematch."]
  };

  const boardEl = document.getElementById("board");
  const thoughtsEl = document.getElementById("thoughts");
  const statusEl = document.getElementById("status");
  const tauntEl = document.getElementById("taunt");
  const evalFill = document.getElementById("eval-fill");
  const evalText = document.getElementById("eval-text");
  const opponentEl = document.getElementById("opponent");
  const levelEl = document.getElementById("level");
  const sideEl = document.getElementById("side");
  const showThoughtsEl = document.getElementById("show-thoughts");
  const form = document.getElementById("submit-form");
  const submitStatus = document.getElementById("submit-status");

  let board = new Board();
  let humanPlayer = 1;
  let busy = false;
  let lastDrop = null;
  let submitted = false;
  let usedUndo = false;

  const pick = (lines) => lines[Math.floor(Math.random() * lines.length)];

  function cells() {
    boardEl.innerHTML = "";
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLUMNS; c++) {
        const cell = document.createElement("div");
        cell.className = "cell";
        cell.dataset.column = c;
        cell.dataset.row = r;
        cell.addEventListener("click", () => humanMove(c));
        boardEl.appendChild(cell);
      }
    }
  }

  function render() {
    const win = board.winningCells();
    const winSet = new Set(win ? win.cells.map(([r, c]) => r + "," + c) : []);
    const last = board.moves.length ? board.moves[board.moves.length - 1] : null;
    for (const cell of boardEl.children) {
      const r = Number(cell.dataset.row);
      const c = Number(cell.dataset.column);
      const value = board.grid[r][c];
      cell.className = "cell" + (value ? " p" + value : "");
      if (winSet.has(r + "," + c)) cell.classList.add("win");
      if (last === c && value && ROWS - board.heights[c] === r) {
        cell.classList.add("last");
        if (lastDrop === board.moves.length) cell.classList.add("drop");
      }
    }
    updateStatus();
  }

  function updateStatus() {
    const result = board.result();
    if (result === null) {
      statusEl.textContent = board.playerToMove === humanPlayer ? "Your move" : "AI is thinking...";
      return;
    }
    if (result === 0) statusEl.textContent = "Draw!";
    else statusEl.textContent = result === humanPlayer ? "You win!" : "The AI wins!";
  }

  function showThoughts(scores) {
    thoughtsEl.innerHTML = "";
    if (!showThoughtsEl.checked || !scores) return;
    const values = Object.values(scores);
    const best = Math.max(...values);
    for (let c = 0; c < COLUMNS; c++) {
      const el = document.createElement("div");
      el.className = "thought";
      if (scores[c] === undefined) el.textContent = "--";
      else {
        const v = Number(scores[c]);
        el.textContent = (v >= 0 ? "+" : "") + v.toFixed(2);
        el.style.color = v >= 0 ? "#34d399" : "#f87171";
        if (v >= best - 1e-9) el.classList.add("best");
      }
      thoughtsEl.appendChild(el);
    }
  }

  function updateEval() {
    if (board.isTerminal()) {
      const result = board.result();
      const share = result === 0 ? 0.5 : result === 1 ? 1 : 0;
      setEval(share);
      return;
    }
    const scores = Minimax.columnScores(board, 4);
    const best = Math.max(...Object.values(scores));
    let value = Minimax.scoreToValue(best);
    if (board.playerToMove === 2) value = -value;
    setEval((value + 1) / 2);
    return value;
  }

  function setEval(share) {
    evalFill.style.height = Math.round(share * 100) + "%";
    evalText.textContent = ((share - 0.5) * 2).toFixed(1);
  }

  async function aiMove() {
    if (board.isTerminal() || board.playerToMove === humanPlayer) return;
    busy = true;
    updateStatus();
    await new Promise((resolve) => setTimeout(resolve, 60));
    const opponent = opponentEl.value;
    const level = levelEl.value;
    let choice;
    try {
      if (opponent === "alphazero") choice = await Neural.alphazeroMove(board, level);
      else if (opponent === "torch_cnn") choice = await Neural.cnnMove(board, level);
      else choice = Minimax.minimaxMove(board, level);
    } catch (error) {
      tauntEl.textContent = "Neural model unavailable (" + error.message + "), using minimax.";
      choice = Minimax.minimaxMove(board, level === "easy" ? "easy" : "medium");
    }
    board.play(choice.move);
    lastDrop = board.moves.length;
    showThoughts(choice.scores);
    busy = false;
    render();
    const value = updateEval();
    if (value !== undefined) {
      const aiValue = humanPlayer === 1 ? -value : value;
      if (aiValue > 0.85 && Math.random() < 0.5) tauntEl.textContent = pick(TAUNTS.winning);
      else if (aiValue < -0.85 && Math.random() < 0.5) tauntEl.textContent = pick(TAUNTS.losing);
    }
    finish();
  }

  function humanMove(column) {
    if (busy || board.isTerminal() || board.playerToMove !== humanPlayer || !board.canPlay(column)) return;
    board.play(column);
    lastDrop = board.moves.length;
    render();
    updateEval();
    if (!finish()) aiMove();
  }

  function finish() {
    const result = board.result();
    if (result === null) return false;
    if (result === 0) tauntEl.textContent = pick(TAUNTS.draw);
    else tauntEl.textContent = result === humanPlayer ? pick(TAUNTS.humanWins) : pick(TAUNTS.aiWins);
    form.hidden = submitted || usedUndo;
    if (usedUndo && !submitted) submitStatus.textContent = "Games with undo do not count for the leaderboard.";
    return true;
  }

  function newGame() {
    board = new Board();
    humanPlayer = Number(sideEl.value);
    submitted = false;
    usedUndo = false;
    form.hidden = true;
    submitStatus.textContent = "";
    thoughtsEl.innerHTML = "";
    tauntEl.textContent = pick(TAUNTS.start);
    lastDrop = null;
    render();
    setEval(0.5);
    aiMove();
  }

  function undo() {
    if (busy || !board.moves.length) return;
    usedUndo = true;
    board.undo();
    if (board.moves.length && board.playerToMove !== humanPlayer) board.undo();
    form.hidden = true;
    render();
    updateEval();
    aiMove();
  }

  async function refreshLeaderboard() {
    document.getElementById("leaderboard-mode").textContent = Leaderboard.mode();
    const list = document.getElementById("leaderboard");
    const entries = await Leaderboard.top();
    list.innerHTML = "";
    for (const entry of entries) {
      const li = document.createElement("li");
      li.textContent = entry.name + " - " + entry.points + " pts (" + entry.games + " games)";
      list.appendChild(li);
    }
    if (!entries.length) list.innerHTML = "<li>no games yet</li>";
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = document.getElementById("player-name").value.trim();
    const result = await Leaderboard.submit({
      name,
      moves: board.moves.slice(),
      opponent: opponentEl.value,
      level: levelEl.value,
      humanPlayer,
      result: board.result()
    });
    if (result.ok) {
      submitted = true;
      form.hidden = true;
      submitStatus.textContent = "Saved: +" + result.points + " points";
      refreshLeaderboard();
    } else {
      submitStatus.textContent = "Rejected: " + result.error;
    }
  });

  document.getElementById("new-game").addEventListener("click", newGame);
  document.getElementById("undo").addEventListener("click", undo);
  cells();
  newGame();
  refreshLeaderboard();
})();
