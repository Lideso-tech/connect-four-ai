from __future__ import annotations

from pathlib import Path


def format_lineage(lineage: list[dict]) -> str:
    lines = []
    for entry in lineage:
        indent = "  " * min(entry["generation"], 1)
        parent = entry.get("parent")
        arrow = f"<- gen {parent}" if parent is not None else "(random init)"
        vs_parent = entry.get("score_vs_parent")
        vs_minimax = entry.get("score_vs_minimax")
        details = ""
        if vs_parent is not None:
            details = f" vs parent {vs_parent:.2f}"
        if vs_minimax is not None:
            details += f", vs minimax {vs_minimax:.2f}"
        lines.append(
            f"{indent}gen {entry['generation']:>3} {arrow:<14} elo {entry['elo']:>7.1f}{details}"
        )
    return "\n".join(lines)


def plot_lineage(lineage: list[dict], output: Path, title: str = "AlphaZero family tree") -> Path:
    import matplotlib.pyplot as plt

    from connect_four.evaluation.plots import BLUE, CYAN, PURPLE, TEXT, apply_theme

    apply_theme()
    generations = [e["generation"] for e in lineage]
    elos = [e["elo"] for e in lineage]
    fig, (tree, curve) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    tree.set_xlim(-0.6, max(generations) + 0.6)
    low, high = min(elos), max(elos)
    span = max(high - low, 1.0)
    tree.set_ylim(low - 0.25 * span, high + 0.35 * span)
    for entry in lineage:
        parent = entry.get("parent")
        if parent is None:
            continue
        parent_entry = next((e for e in lineage if e["generation"] == parent), None)
        if parent_entry is None:
            continue
        tree.annotate(
            "",
            xy=(entry["generation"], entry["elo"]),
            xytext=(parent_entry["generation"], parent_entry["elo"]),
            arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 1.6},
        )
    size = 420 if len(lineage) <= 12 else 120
    every = max(1, round(len(lineage) / 8))
    tree.scatter(generations, elos, s=size, c=PURPLE, edgecolors=BLUE, linewidths=2, zorder=3)
    for index, (gen, elo) in enumerate(zip(generations, elos, strict=True)):
        if index % every and index != len(lineage) - 1:
            continue
        if len(lineage) <= 12:
            tree.text(gen, elo, str(gen), ha="center", va="center", color="white", fontsize=9)
        label = f"{elo:.0f}" if len(lineage) <= 12 else f"g{gen}: {elo:.0f}"
        tree.text(gen, elo + 0.08 * span, label, ha="center", color=TEXT, fontsize=8)
    tree.set_title("lineage (node = generation, label = Elo)")
    tree.set_xlabel("generation")
    tree.set_ylabel("Elo")
    minimax_scores = [e.get("score_vs_minimax") for e in lineage]
    curve.plot(generations, elos, marker="o", color=PURPLE, linewidth=2, label="Elo")
    curve.set_xlabel("generation")
    curve.set_ylabel("Elo")
    curve.set_title("Elo per generation")
    if any(s is not None for s in minimax_scores):
        twin = curve.twinx()
        xs = [g for g, s in zip(generations, minimax_scores, strict=True) if s is not None]
        ys = [s for s in minimax_scores if s is not None]
        twin.plot(xs, ys, marker="s", color=BLUE, linewidth=1.5, label="score vs minimax")
        twin.set_ylim(-0.05, 1.05)
        twin.set_ylabel("score vs minimax depth 2")
    fig.suptitle(title)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110)
    plt.close(fig)
    return output
