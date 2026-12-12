const Leaderboard = (() => {
  const STORAGE_KEY = "connect-four-ai-leaderboard";
  const POINTS = { easy: 1, medium: 3, hard: 10, impossible: 25 };

  function api() {
    const config = window.CONNECT_FOUR_CONFIG || {};
    return (config.leaderboardApi || "").replace(/\/$/, "");
  }

  function readLocal() {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    } catch (error) {
      return [];
    }
  }

  function writeLocal(entries) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
    } catch (error) {
      return;
    }
  }

  function localScore(game) {
    if (game.result === 0) return POINTS[game.level] / 2;
    return game.result === game.humanPlayer ? POINTS[game.level] : 0;
  }

  async function submit(game) {
    if (!api()) {
      const entries = readLocal();
      const existing = entries.find((e) => e.name === game.name);
      const points = localScore(game);
      if (existing) {
        existing.points += points;
        existing.games += 1;
      } else {
        entries.push({ name: game.name, points, games: 1 });
      }
      writeLocal(entries);
      return { ok: true, points, local: true };
    }
    const response = await fetch(api() + "/api/games", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: game.name,
        moves: game.moves,
        opponent: game.opponent,
        level: game.level,
        human_player: game.humanPlayer
      })
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) return { ok: false, error: data.detail || response.statusText };
    return { ok: true, points: data.points, local: false };
  }

  async function top() {
    if (!api()) {
      return readLocal().sort((a, b) => b.points - a.points).slice(0, 10);
    }
    try {
      const response = await fetch(api() + "/api/leaderboard");
      if (!response.ok) throw new Error(response.statusText);
      return await response.json();
    } catch (error) {
      return readLocal().sort((a, b) => b.points - a.points).slice(0, 10);
    }
  }

  function mode() {
    return api() ? "online leaderboard (server-verified)" : "local leaderboard (this browser only)";
  }

  return { submit, top, mode };
})();

window.Leaderboard = Leaderboard;
