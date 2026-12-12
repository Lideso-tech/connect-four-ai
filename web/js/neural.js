const Neural = (() => {
  const sessions = {};
  const SIMULATIONS = { easy: 16, medium: 64, hard: 200, impossible: 400 };
  const TEMPERATURE = { easy: 1.0, medium: 0.25, hard: 0, impossible: 0 };

  async function session(name) {
    if (!window.ort) throw new Error("onnxruntime-web did not load");
    if (!sessions[name]) {
      ort.env.wasm.numThreads = 1;
      sessions[name] = ort.InferenceSession.create("models/" + name + ".onnx", { executionProviders: ["wasm"] });
    }
    return sessions[name];
  }

  async function run(name, board) {
    const s = await session(name);
    const input = new ort.Tensor("float32", board.planes(), [1, 2, 6, 7]);
    return s.run({ planes: input });
  }

  function softmax(values) {
    const max = Math.max(...values);
    const exps = values.map((v) => Math.exp(v - max));
    const total = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / total);
  }

  function sample(columns, weights) {
    const total = weights.reduce((a, b) => a + b, 0);
    let r = Math.random() * total;
    for (let i = 0; i < columns.length; i++) {
      r -= weights[i];
      if (r <= 0) return columns[i];
    }
    return columns[columns.length - 1];
  }

  function choose(scores, level) {
    const columns = Object.keys(scores).map(Number);
    const temperature = TEMPERATURE[level] ?? 0;
    if (temperature <= 0) {
      return columns.reduce((best, c) => (scores[c] > scores[best] ? c : best), columns[0]);
    }
    const weights = softmax(columns.map((c) => scores[c] / temperature));
    return sample(columns, weights);
  }

  async function cnnMove(board, level) {
    const output = await run("torch_cnn", board);
    const values = Array.from(output.values.data);
    const scores = {};
    for (const c of board.legalMoves()) scores[c] = values[c];
    if (level !== "easy") {
      const tactic = Minimax.immediateTactic(board);
      if (tactic !== null) return { move: tactic, scores };
    } else if (Math.random() < 0.15) {
      const legal = board.legalMoves();
      return { move: legal[Math.floor(Math.random() * legal.length)], scores };
    }
    return { move: choose(scores, level), scores };
  }

  async function evaluate(board) {
    const output = await run("alphazero", board);
    const logits = Array.from(output.policy.data);
    const legal = board.legalMoves();
    const priors = softmax(legal.map((c) => logits[c]));
    return { legal, priors, value: output.value.data[0] };
  }

  async function mcts(board, simulations) {
    const root = { visits: 0, valueSum: 0, prior: 1, children: null };
    const expand = async (node, position) => {
      const { legal, priors, value } = await evaluate(position);
      node.children = new Map();
      legal.forEach((c, i) => node.children.set(c, { visits: 0, valueSum: 0, prior: priors[i], children: null }));
      return value;
    };
    await expand(root, board);
    const work = board.clone();
    for (let i = 0; i < simulations; i++) {
      let node = root;
      const path = [root];
      let depth = 0;
      while (node.children && node.children.size) {
        let best = null;
        let bestScore = -Infinity;
        const scale = 1.5 * Math.sqrt(node.visits + 1);
        for (const [column, child] of node.children) {
          const q = child.visits ? child.valueSum / child.visits : 0;
          const score = q + (scale * child.prior) / (1 + child.visits);
          if (score > bestScore) {
            bestScore = score;
            best = [column, child];
          }
        }
        work.play(best[0]);
        depth += 1;
        node = best[1];
        path.push(node);
      }
      let leafValue;
      if (work.lastMoveWon()) leafValue = -1;
      else if (work.isFull()) leafValue = 0;
      else leafValue = await expand(node, work);
      let value = -leafValue;
      for (let j = path.length - 1; j >= 0; j--) {
        path[j].valueSum += value;
        path[j].visits += 1;
        value = -value;
      }
      for (let j = 0; j < depth; j++) work.undo();
    }
    return root;
  }

  async function alphazeroMove(board, level) {
    if (level === "easy" && Math.random() < 0.15) {
      const legal = board.legalMoves();
      return { move: legal[Math.floor(Math.random() * legal.length)], scores: null };
    }
    if (level !== "easy") {
      const tactic = Minimax.immediateTactic(board);
      if (tactic !== null) return { move: tactic, scores: null };
    }
    const root = await mcts(board, SIMULATIONS[level] || 64);
    const scores = {};
    const visits = {};
    for (const [column, child] of root.children) {
      scores[column] = child.visits ? child.valueSum / child.visits : -1;
      visits[column] = child.visits;
    }
    const temperature = TEMPERATURE[level] ?? 0;
    const columns = Object.keys(visits).map(Number);
    let move;
    if (temperature <= 0) move = columns.reduce((a, b) => (visits[b] > visits[a] ? b : a), columns[0]);
    else move = sample(columns, columns.map((c) => Math.pow(visits[c] + 1e-3, 1 / temperature)));
    return { move, scores };
  }

  return { cnnMove, alphazeroMove };
})();

window.Neural = Neural;
