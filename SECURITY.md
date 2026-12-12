# Security

connect-four-ai ships network services (LAN server, bot arena, distributed self-play trainer,
leaderboard API, training dashboard). They are hobby services, but they are built as if strangers
will connect to them. This document describes the threat model, the defenses and how to report
problems.

## Reporting a vulnerability

Please open a private security advisory on GitHub
(*Security → Report a vulnerability*) instead of a public issue. Include the command you ran, the
messages you sent and what happened. You should get an answer within a week.

## Threat model

| Asset | Threat | Defense |
|---|---|---|
| Game state | Clients cheat (illegal moves, moving twice, moving in other games) | The server is authoritative: it owns the board, checks turn order, game id and column legality, and only sends results it computed itself |
| Server availability | Floods, huge messages, slowloris connections | Max message size (4 KiB), per-connection token bucket rate limit, per-address and total connection limits, handshake timeout, idle timeout, per-move timeouts, violation counter that kicks abusive clients |
| Server process | Malformed or malicious JSON | Strict schema validation per message type: required fields, exact types (no `bool` for `int`), ranges, max lengths, enum choices, name pattern, unknown fields rejected, `NaN`/`Infinity` rejected, invalid UTF-8 rejected |
| Other players | Chat abuse, terminal escape injection | Chat is sanitized (Unicode NFKC, control characters stripped, length limit) |
| Training data | Workers upload fake self-play games | Every uploaded game is replayed: legal moves only, game must be finished, played column must have visits, no visits on full columns, stale model versions rejected; only `worker` clients may upload; model downloads are limited per version and protected by a SHA-256 checksum |
| Training data | Poisoned human games | `training/game_filter.py` drops games with a high tactical blunder rate and statistical outliers before fine-tuning (see the poisoning experiment in the README) |
| Leaderboard | Fake wins | The backend replays every submitted game, rejects illegal or unfinished games, checks that the claimed minimax AI played plausibly (it never misses an immediate win on medium+ and always blocks a single threat on hard+), rejects duplicates, rate-limits per IP and limits the request body size |
| Model files | Code execution through model files | No `pickle`: NumPy models use `np.load(..., allow_pickle=False)`, PyTorch models are loaded with `torch.load(..., weights_only=True)` |

## Known limitations

- The leaderboard can not prove that a human played the moves. Someone could let a stronger
  engine play for them. The plausibility check only catches games where the *AI side* was faked.
- Undo in the web app is enforced only on the client: games with undo are not offered for
  submission, but a modified client could still submit them.
- There is no TLS and no authentication. Run the servers on a trusted network or behind a reverse
  proxy that terminates TLS.
- The rate limiter state lives in memory and resets when the server restarts.

## Tests

`tests/test_net.py`, `tests/test_distributed.py` and `tests/test_web_api.py` send malformed,
oversized, out-of-turn, illegal and spammy messages and check that the server rejects them, keeps
running and kicks repeat offenders.

## Running the services safely

- Bind to `127.0.0.1` (the default for clients, dashboard and leaderboard) unless you really want
  LAN access. `connect-four serve` binds to `0.0.0.0` so friends on your LAN can join.
- Restrict CORS for the leaderboard: `connect-four leaderboard --origins https://<you>.github.io`.
