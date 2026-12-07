import argparse
import numpy as np
from collections import defaultdict
from analyze_optim_rl import COLORS, complexity
from deadcode.score import load_jsonl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="analysis/complexity.png")
    args = parser.parse_args()

    cells = defaultdict(list)
    for item in load_jsonl(args.data):
        cells[(item["params"]["d"], item["params"]["N"])].append(complexity(item))
    keys = sorted(cells)

    print("d   N   k   state changes (mean, min-max)   states visited (mean)   dead lines (mean)")
    for d, N in keys:
        cs = cells[(d, N)]
        sc = [c["n_state_changes"] for c in cs]
        print(f"{d:<3} {N:<3} {d + 2:<3} {np.mean(sc):5.1f} ({min(sc)}-{max(sc)})"
              f"{np.mean([c['n_states_visited'] for c in cs]):24.1f}{np.mean([c['n_dead_lines'] for c in cs]):20.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = [f"d={d}\nN={N}" for d, N in keys]
    colors = [COLORS[sorted({d for d, _ in keys}).index(d)] for d, _ in keys]
    axes[0].bar(labels, [d + 2 for d, _ in keys], color=colors, width=0.6)
    axes[0].set_yticks(range(0, max(d for d, _ in keys) + 3))
    axes[0].set_ylabel("k (states in minimal DFA)")
    axes[0].set_title("State count per cell (N = run length is the x label)", fontsize=11)
    parts = axes[1].violinplot([[c["n_state_changes"] for c in cells[key]] for key in keys], showmedians=True)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(0.6)
    axes[1].set_xticks(range(1, len(keys) + 1), labels)
    axes[1].set_ylabel("state changes per problem")
    axes[1].set_title("Non-self-loop transitions per problem", fontsize=11)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
