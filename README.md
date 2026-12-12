# connect-four-ai

[![CI](https://github.com/Lideso-tech/connect-four-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Lideso-tech/connect-four-ai/actions/workflows/ci.yml)
[![Nightly](https://github.com/Lideso-tech/connect-four-ai/actions/workflows/nightly.yml/badge.svg)](https://github.com/Lideso-tech/connect-four-ai/actions/workflows/nightly.yml)
[![Pages](https://github.com/Lideso-tech/connect-four-ai/actions/workflows/pages.yml/badge.svg)](https://lideso-tech.github.io/connect-four-ai/)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.15-8b5cf6)
![License](https://img.shields.io/badge/license-MIT-3b82f6)
![Ruff](https://img.shields.io/badge/code%20style-ruff-a855f7)

Connect Four with **self-built AIs**: alpha-beta minimax, a perfect solver, neural networks
written **from scratch in NumPy** and again **in PyTorch**, DQN, an **AlphaZero-style** agent,
a **trash-talking chat bot** with its own language models, a pygame GUI, a browser version with
ONNX models, LAN multiplayer, a bot arena, distributed self-play and webcam board detection.

No external LLMs, no AI APIs, no pretrained models: every model in this repo was trained by the
code in this repo, on a normal CPU.

<p align="center">
  <img src="docs/images/gui_demo.gif" alt="GUI: AlphaZero vs minimax" width="600"><br>
  <em>pygame GUI: eval bar, column thoughts, chat panel, achievements</em>
</p>

<p align="center">
  <img src="docs/images/timelapse.gif" alt="AlphaZero evolution timelapse" width="560"><br>
  <em>Evolution timelapse: early AlphaZero generations against the newest one</em>
</p>

## Contents

- [Features](#features)
- [Quick start (Windows)](#quick-start-windows)
- [Command line](#command-line)
- [How to train each AI](#how-to-train-each-ai)
- [Results](#results)
- [Architecture](#architecture)
- [Web version and leaderboard](#web-version-and-leaderboard)
- [Networking](#networking)
- [Security and data poisoning](#security-and-data-poisoning)
- [Vision](#vision)
- [Development](#development)

## Features

**Game and core**
- Terminal play: human vs human, human vs AI, AI vs AI, with colors, undo, hints and chat
- List board (`board.py`, easy to read) and bitboard (`bitboard.py`, 25x faster), tested against
  each other on thousands of random games

**Classic AIs**
- Minimax with alpha-beta pruning, move ordering and a threat-based heuristic
- Levels `easy`, `medium`, `hard`, `impossible` (search depth, model checkpoints, solver)
- Personalities: `aggressive`, `defensive` (the wall), `troll` (wins as late as possible),
  `merciful`
- Perfect solver: negamax, alpha-beta, transposition table, move ordering, bitboards, iterative
  null-window search

**Neural AIs**
- NumPy MLP from scratch (dense layers, activations, losses, SGD/Adam, dropout, backprop),
  verified on XOR and with numerical gradient checking, trained on solver-labelled positions
- NumPy DQN: self-play, replay buffer, target network, epsilon-greedy
- PyTorch MLP vs CNN comparison, PyTorch DQN, CUDA used automatically when available
- AlphaZero-style agent: MCTS with PUCT + residual policy/value network, self-play loop, model
  lineage with Elo per generation
- Hyperparameter experiments from JSON configs, results as CSV + plots
- Learning from human games (saved automatically, filtered, used for fine-tuning)

**Evaluation**
- Elo ratings, round-robin tournaments with statistics, opening analysis
- Solver accuracy benchmark: % of an AI's moves that are perfect
- AlphaZero family tree and evolution timelapse GIF

**Explainability**
- Column "thoughts", eval bar, occlusion and gradient saliency heatmaps, live CNN feature maps

**Trash talk (three levels, all self-built, German default, English available)**
1. Template engine reacting to eval swings (blunder, comeback, winning, losing, draw, ...),
   without immediate repeats
2. Intent classifier (NumPy network) that recognizes bragging, complaining, insults, questions,
   greetings, ... and answers fittingly
3. Character-level RNN (NumPy) and mini transformer (PyTorch) trained on a self-written dialogue
   corpus in `data/chat/` (thousands of lines, English and German)

**Everything else**
- pygame GUI with purple/blue theme, falling pieces, replays, AI vs AI spectating at adjustable
  speed, undo, stats, 12 achievements, eval bar, thoughts, heatmap, neuron view, chat panel
- Static web app (GitHub Pages) with minimax in JavaScript and ONNX models in onnxruntime-web
- FastAPI leaderboard that replays every submitted game (anti-cheat)
- LAN multiplayer and bot arena over a JSON-lines TCP protocol, distributed self-play workers,
  live training dashboard over WebSocket
- Hardened protocol (schemas, size limits, timeouts, rate limits), data poisoning experiment with
  a working defense
- OpenCV webcam detection of a physical board, with calibration mode

## Quick start (Windows)

You need Python 3.12 or newer and Git. In PowerShell:

```powershell
git clone https://github.com/Lideso-tech/connect-four-ai.git
cd connect-four-ai
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
connect-four play
```

The core game and the NumPy AIs need only NumPy: `pip install -e .` is enough for
`connect-four play --p2 numpy_mlp`.

### Which Python version?

| Extra | What it adds | Python 3.12 / 3.13 | Python 3.15 on Windows |
|---|---|---|---|
| core | game, minimax, solver, NumPy networks, chat (templates, intent, RNN) | yes | yes |
| `[plot]` | matplotlib charts, GIFs | yes | yes |
| `[web]` | FastAPI leaderboard, dashboard | yes | yes |
| `[dev]` | pytest, ruff, pre-commit | yes | yes |
| `[gui]` | pygame (`pygame-ce` on 3.14+) | yes | yes (pygame-ce) |
| `[torch]` | PyTorch, ONNX, onnxruntime | yes | **no wheels yet** |
| `[vision]` | OpenCV | yes | **no wheels yet** |

When this project was built (December 2026), torch, onnx, onnxruntime and opencv had no Windows
wheels for Python 3.15. The project was therefore developed with **two virtual environments**:

```powershell
py -3.15 -m venv .venv          # core + NumPy AI + GUI + web + dev
.\.venv\Scripts\pip install -e ".[plot,gui,web,dev]"

winget install Python.Python.3.13
py -3.13 -m venv .venv-ml       # everything, including PyTorch and OpenCV
.\.venv-ml\Scripts\pip install -e ".[all]"
```

If you only want one environment, use Python 3.13 and `pip install -e ".[all]"`.

## Command line

Everything is reachable through one command, `connect-four` (or `python -m connect_four`).
`connect-four <command> --help` shows all options. Columns are numbered 0 to 6.

| Command | What it does |
|---|---|
| `connect-four play --p1 human --p2 alphazero --level hard` | play in the terminal (type text to chat, `u` undo, `h` hint) |
| `connect-four play --p2 troll --thoughts` | play against a personality and see its column evaluations |
| `connect-four watch --p1 minimax --p2 torch_cnn --delay 0.3` | watch two AIs |
| `connect-four gui` | open the pygame GUI |
| `connect-four gui --p1 alphazero --p2 minimax --speed 2` | spectate AI vs AI |
| `connect-four chat --chat-mode transformer` | talk to the trash talk bot (`template`, `intent`, `rnn`, `transformer`) |
| `connect-four solve 33333322222244` | solve a position with the perfect solver |
| `connect-four explain 3342 --agent torch_cnn` | eval bar, thoughts, saliency heatmap, feature maps |
| `connect-four tournament --games 4 --update-elo` | round robin tournament, updates `models/elo.json` |
| `connect-four elo --plot docs/images/elo.png` | show and plot Elo ratings |
| `connect-four openings --games-file runs/tournament/games.json` | opening statistics |
| `connect-four lineage --plot docs/images/lineage.png` | AlphaZero family tree |
| `connect-four timelapse` | evolution GIF of AlphaZero generations |
| `connect-four plots` | training graphs for every run in `runs/` |
| `connect-four benchmark boards` / `solver` / `accuracy --agent numpy_mlp` | benchmarks |
| `connect-four experiment experiments/configs/*.json` | hyperparameter experiments |
| `connect-four poisoning` | data poisoning experiment and defense |
| `connect-four export-onnx` | export PyTorch models for the web app |
| `connect-four serve --mode lan` / `arena` / `selfplay` | start a server |
| `connect-four connect --host 192.168.0.10 --name Nils` | join a LAN game |
| `connect-four bot --agent numpy_dqn --games 10` | send your bot into the arena |
| `connect-four worker --host 192.168.0.10` | generate self-play games for a trainer |
| `connect-four dashboard` | live training dashboard at http://127.0.0.1:8050 |
| `connect-four leaderboard` | leaderboard backend at http://127.0.0.1:8000 |
| `connect-four vision --calibrate` / `vision` / `vision --demo` | play on a real board via webcam |

Agents: `random`, `minimax`, `solver`, `aggressive`, `defensive`, `troll`, `merciful`,
`numpy_mlp`, `numpy_dqn`, `torch_mlp`, `torch_cnn`, `torch_dqn`, `alphazero`.

## How to train each AI

Default settings are small and finish in minutes on a laptop CPU. Add `--full` for the
full-length settings (hours). All runs write metrics to `runs/<name>/metrics.csv` and to
`runs/live.jsonl`, which the dashboard streams.

| AI | Default (minutes) | Full length |
|---|---|---|
| Solver labels (training data) | `connect-four train labels` (3,000 positions) | `connect-four train labels --full` (30,000) |
| NumPy MLP | `connect-four train numpy-mlp` | `connect-four train numpy-mlp --full` |
| NumPy DQN | `connect-four train numpy-dqn` (3,000 episodes) | `connect-four train numpy-dqn --full` (30,000) |
| PyTorch MLP / CNN | `connect-four train torch-mlp` / `torch-cnn` | add `--full` |
| MLP vs CNN comparison | `connect-four train compare` | `--epochs 120` |
| PyTorch DQN | `connect-four train torch-dqn` | add `--full` |
| AlphaZero | `connect-four train alphazero` (6 generations) | `connect-four train alphazero --full` (80 generations, 200 games each, 100 simulations) |
| Continue AlphaZero | `connect-four train alphazero --resume --generations 10` | |
| Fine-tune on your games | `connect-four train human` | `--epochs 20`, `--no-filter` to skip the quality filter |
| Chat corpus | `connect-four train corpus` | |
| Intent classifier | `connect-four train chat-intent` | `--epochs 200` |
| Char-RNN (NumPy) | `connect-four train chat-rnn --language de` | add `--full` |
| Mini transformer | `connect-four train chat-transformer` | add `--full` |
| Distributed AlphaZero | `connect-four serve --mode selfplay` + `connect-four worker` on other PCs | more workers |

Games you play against an AI in the terminal are saved to `data/human_games/` (unless you pass
`--no-save`) and can be used by `train human`.

## Results

All numbers below come from the small default models in `models/`.

### Tournament (4 games per pairing, openings varied)

<img src="docs/images/elo.png" alt="Elo ratings" width="560">

| Agent | Score | Notes |
|---|---|---|
| minimax hard (depth 6) | 94% | classic search is very strong at this game |
| AlphaZero hard (gen 39) | 82% | MCTS + network, tactics check, solver in the endgame |
| minimax medium (depth 3) | 72% | |
| AlphaZero medium (gen 20) | 68% | |
| PyTorch CNN | 46% | supervised on 3,000 solver-labelled positions |
| PyTorch MLP | 40% | |
| NumPy MLP | 39% | same data, hand-written backprop |
| NumPy DQN | 33% | learned by self-play only |
| minimax easy | 25% | |
| random | 0% | |

### Perfect moves (solver accuracy benchmark, 52 solved positions)

| Agent | Perfect moves | Outcome-preserving moves |
|---|---|---|
| minimax hard | 94.2% | 100% |
| AlphaZero hard | 86.5% | 100% |
| PyTorch CNN | 82.7% | 100% |
| NumPy MLP | 80.8% | 96.2% |

### Bitboard vs list board

`connect-four benchmark boards`: list board 1,211 random games/s, bitboard 30,762 games/s
(**25x faster**).

### AlphaZero family tree

<img src="docs/images/lineage.png" alt="AlphaZero lineage" width="800">

40 generations, 50 self-play games each, about one hour on a CPU. Each generation's Elo is a
*performance rating against its parent*, so the numbers chain upwards and are much higher than
the tournament Elo. That is normal for self-play ladders. The blue curve, the score against an
independent depth-2 minimax, is the honest progress signal.

### Training graphs

| AlphaZero | NumPy MLP | NumPy DQN | PyTorch DQN |
|---|---|---|---|
| <img src="docs/images/training_alphazero.png" width="220"> | <img src="docs/images/training_numpy_mlp.png" width="220"> | <img src="docs/images/training_numpy_dqn.png" width="220"> | <img src="docs/images/training_torch_dqn.png" width="220"> |

### MLP vs CNN and hyperparameter experiments

Same data, same number of epochs (`experiments/mlp_vs_cnn/results.csv`):

| Model | Parameters | Validation move accuracy |
|---|---|---|
| MLP | 55,559 | 40.7% |
| CNN | 420,551 | **55.7%** |

The CNN sees the board as a 2D image and shares weights across positions, so it generalizes
better from only 3,000 positions. Experiment configs live in `experiments/configs/`, results
in `experiments/results/`:

| Experiment | Finding |
|---|---|
| `torch_cnn_channels` | more channels and layers help: 46% (16 ch, 2 layers) to 56% (64 ch, 4 layers) |
| `numpy_mlp_architecture` | wider/deeper helps a little (45% to 48%), dropout matters little at this size |
| `numpy_mlp_learning_rate` | 1e-3 is best; 1e-4 is too slow, 1e-2 too noisy |
| `dqn_gamma` | all discount factors beat random 100%, none beats minimax at 2,000 episodes |

<img src="experiments/results/torch_cnn_channels.png" alt="CNN channels experiment" width="480">

### Opening analysis

<img src="docs/images/openings.png" alt="Opening statistics" width="480">

## Architecture

```
src/connect_four/
  board.py            list board (beginner friendly reference implementation)
  bitboard.py         bitboard, same rules, 25x faster
  game.py             game state, records, verification
  terminal.py         terminal UI
  cli.py              all subcommands
  encoding.py         board -> network input
  agents/             random, minimax, solver, personalities, MCTS, AlphaZero, NumPy and torch agents, registry
  nn_numpy/           layers, activations, losses, optimizers, gradient check, XOR demo
  nn_torch/           MLP, CNN, policy/value ResNet
  training/           solver labels, supervised (NumPy + torch), DQN (NumPy + torch), AlphaZero,
                      replay buffer, experiments, human games, game filter, poisoning
  evaluation/         arena, Elo, tournaments, openings, solver accuracy, lineage, timelapse, plots
  explain/            thoughts, eval bar, saliency, activations
  chat/               templates, intent classifier, char-RNN, mini transformer, corpus, bot
  gui/                pygame app, theme, profile and achievements
  net/                protocol, security, server (LAN + arena), client, distributed self-play
  web_api/            FastAPI leaderboard, WebSocket dashboard
  vision/             board detection, live webcam game, camera-free demo
web/                  static site for GitHub Pages (JS game + ONNX models)
experiments/          configs and results of hyperparameter runs
models/               small default models (NumPy .npz, PyTorch state_dict .pt)
docs/images/          charts and GIFs for this README
tests/                pytest suite
.github/workflows/    ci, nightly, release, pages
```

```mermaid
flowchart LR
  B[bitboard] --> S[solver]
  S -->|labels| SUP[supervised NumPy / torch]
  B --> DQN[DQN self-play]
  B --> MCTS --> AZ[AlphaZero self-play]
  SUP & DQN & AZ --> M[(models/)]
  M --> CLI[terminal] & GUI[pygame GUI] & ONNX[ONNX] --> WEB[browser]
  M --> NET[LAN / arena / workers]
  AZ --> L[lineage + Elo] --> R[README charts]
```

Models are never stored with pickle: NumPy models are `.npz` files loaded with
`allow_pickle=False`, PyTorch models are `state_dict` checkpoints loaded with
`weights_only=True`.

## Web version and leaderboard

The `web/` folder is a static site: the game, a JavaScript minimax and the exported ONNX models
(AlphaZero with a small JS MCTS, and the CNN) running in onnxruntime-web. The `pages.yml`
workflow deploys it to GitHub Pages on every push to `main` (enable *Settings → Pages → Source:
GitHub Actions* once).

The leaderboard works locally in the browser out of the box. For a shared leaderboard, run the
backend and point `web/config.js` at it:

```powershell
connect-four leaderboard --host 0.0.0.0 --port 8000 --origins https://lideso-tech.github.io
```

```js
window.CONNECT_FOUR_CONFIG = { leaderboardApi: "https://your-server.example" };
```

The server replays every submitted game move by move, rejects illegal, unfinished and duplicate
games, and checks that the claimed AI actually played like that AI.

To update the browser models after training: `connect-four export-onnx`.

## Networking

All network features use a small JSON-lines protocol over TCP (one JSON object per line, at most
4 KiB, see `net/protocol.py`).

```powershell
connect-four serve --mode lan                         # PC 1
connect-four connect --host 192.168.0.10 --name Ada  # PC 2 and PC 3
```

- **Bot arena**: `connect-four serve --mode arena` pairs connected bots; if nobody else is
  waiting, a house bot plays you. Write your own bot in any language: send
  `{"type":"hello","name":"mybot","role":"bot","version":1}`, then `{"type":"queue"}`, and
  answer every `your_turn` with `{"type":"move","game_id":"g1","column":3}`.
- **Distributed self-play**: `connect-four serve --mode selfplay` runs the AlphaZero trainer;
  every `connect-four worker` downloads the newest network (checksummed), plays MCTS games and
  uploads them. The trainer verifies each game, trains every 20 games and publishes a new model
  version.
- **Live dashboard**: `connect-four dashboard` streams every training run (`runs/live.jsonl`) to
  the browser over WebSocket.

## Security and data poisoning

See [SECURITY.md](SECURITY.md) for the threat model. Highlights: strict schema validation,
size limits, timeouts, token bucket rate limits, connection limits, a server-authoritative game
state, sanitized chat, and tests that throw malformed and malicious messages at the servers.

**Poisoning experiment** (`connect-four poisoning`): a NumPy MLP is trained on solver labels,
then fine-tuned on "human" games. 300 poisoned games come from attackers that always play the
edge columns and throw games, mixed with 150 clean games.

| Condition | Games | Edge-column preference | Move accuracy |
|---|---|---|---|
| base (solver labels only) | 0 | -0.02 | 42.8% |
| + clean human games | 150 | -0.29 | 44.1% |
| + clean + poisoned games | 450 | **+0.76** | 42.0% |
| + poisoned games, filtered (defense) | 252 | +0.30 | 43.1% |

The poison teaches the model to love the edge columns (a terrible strategy in Connect Four).
The defense (`training/game_filter.py`) replays every game, measures tactical blunders (missed
wins, ignored threats) and drops games with a high blunder rate or outlier statistics. It
removed 198 of 300 poisoned games and 0 of 150 clean ones, and cut the damage by more than half.

<img src="experiments/poisoning/poisoning.png" alt="Poisoning experiment" width="560">

## Vision

```powershell
pip install -e ".[vision]"
connect-four vision --calibrate   # click the 4 corners of the holes area
connect-four vision --agent alphazero --ai-player 2
connect-four vision --demo        # no camera: simulated board images, same pipeline
```

The detector samples every cell in HSV color space (hand-written conversion, so it is testable
without OpenCV), needs several identical frames before it trusts a reading, checks that the
board is physically possible (gravity, piece counts) and accepts exactly one new piece per move.
The AI announces its move, and the detector complains if you drop its piece into the wrong
column.

## Development

```powershell
pip install -e ".[all]"
pre-commit install
ruff check .
ruff format --check .
pytest
```

- Code style: type hints everywhere, no comments or docstrings: names should explain the code.
- CI runs ruff and pytest on Windows and Ubuntu (Python 3.12 and 3.13) plus a NumPy-only job.
- The nightly workflow trains one more AlphaZero generation, runs a tournament and updates the
  Elo chart.
- Pushing a tag `v*` builds the package and attaches the trained models to a GitHub Release.
- Small default models are committed (all under 3 MB). Only every fifth AlphaZero generation is
  kept in git; bigger or extra models belong in GitHub Releases.

## License

MIT, see [LICENSE](LICENSE).
