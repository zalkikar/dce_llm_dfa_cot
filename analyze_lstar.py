import os
import csv
import json
import argparse
import numpy as np
from collections import defaultdict
from deadcode.score import load_jsonl, score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]


def complexity(item):
    before, after = item["states_before"][1:], item["states_after"][1:]
    return {
        "k": item["params"]["d"] + 2,
        "N": len(item["symbols"]),
        "n_state_changes": sum(b != a for b, a in zip(before, after)),
        "n_states_visited": len(set(item["states_after"])),
        "n_dead_lines": len(item["dead_lines"]),
    }


def lstar(lengths, correct, n_bins):
    order = np.argsort(lengths)
    lengths, correct = np.asarray(lengths)[order], np.asarray(correct, dtype=float)[order]
    bins = [b for b in np.array_split(np.arange(len(lengths)), n_bins) if len(b)]
    curve = [(float(np.median(lengths[b])), float(correct[b].mean()), len(b)) for b in bins]
    best = max(range(len(curve)), key=lambda i: curve[i][1])
    return curve[best][0], curve[best][1], curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", default="analysis")
    parser.add_argument("--bins", type=int, default=8, help="equal-count length buckets per cell")
    parser.add_argument("--drop-truncated", action="store_true",
                        help="drop generations that hit the token limit (default: keep them, scored as they are)")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = {item["id"]: item for item in load_jsonl(args.data)}
    rows = []
    for gen in load_jsonl(args.results):
        item = data[gen["id"]]
        s = score(item, gen["answer"])
        rows.append({
            "id": gen["id"], "d": item["params"]["d"], **complexity(item),
            "n_thinking_tokens": gen["n_thinking_tokens"], "finished_thinking": gen["finished_thinking"],
            "format_ok": s["format_ok"], "exact": s["correct"], "decision": s.get("decision_correct", False),
        })
    n_truncated = sum(not r["finished_thinking"] for r in rows)
    if args.drop_truncated:
        rows = [r for r in rows if r["finished_thinking"]]

    with open(os.path.join(args.out, "per_generation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cells = defaultdict(list)
    for r in rows:
        cells[(r["d"], r["N"])].append(r)

    summary, curves = [], {}
    for (d, N), rs in sorted(cells.items()):
        lengths = [r["n_thinking_tokens"] for r in rs]
        entry = {"d": d, "N": N, "k": d + 2, "n": len(rs),
                 "mean_state_changes": float(np.mean([r["n_state_changes"] for r in rs])),
                 "mean_states_visited": float(np.mean([r["n_states_visited"] for r in rs])),
                 "mean_dead_lines": float(np.mean([r["n_dead_lines"] for r in rs])),
                 "median_thinking_tokens": float(np.median(lengths)),
                 "truncated": sum(not r["finished_thinking"] for r in rs)}
        for metric in ("exact", "decision"):
            L, acc, curve = lstar(lengths, [r[metric] for r in rs], args.bins)
            entry[f"acc_{metric}"] = float(np.mean([r[metric] for r in rs]))
            entry[f"Lstar_{metric}"], entry[f"acc_at_Lstar_{metric}"] = L, acc
            curves[(d, N, metric)] = curve
        summary.append(entry)

    with open(os.path.join(args.out, "lstar_by_cell.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(args.out, "accuracy_curves.json"), "w") as f:
        json.dump([{"d": d, "N": N, "metric": m, "curve": c} for (d, N, m), c in curves.items()], f, indent=1)

    print(f"{len(rows)} generations scored ({n_truncated} hit the token limit"
          f"{', dropped' if args.drop_truncated else ', kept'})")
    for e in summary:
        print(f"d={e['d']} N={e['N']} k={e['k']}  acc exact={e['acc_exact']:.2f} decision={e['acc_decision']:.2f}  "
              f"L* exact={e['Lstar_exact']:.0f} decision={e['Lstar_decision']:.0f}  "
              f"state changes={e['mean_state_changes']:.1f}  truncated={e['truncated']}")

    if not args.no_plots:
        plot(summary, curves, args.out)


def plot(summary, curves, out):

    ds = sorted({e["d"] for e in summary})
    Ns = sorted({e["N"] for e in summary})
    style = dict(linewidth=2, markersize=8)

    fig, axes = plt.subplots(2, len(ds), figsize=(4.2 * len(ds), 7), squeeze=False, sharey=True)
    for row, metric in enumerate(("decision", "exact")):
        for col, d in enumerate(ds):
            ax = axes[row][col]
            for i, N in enumerate(Ns):
                curve = curves.get((d, N, metric))
                if curve:
                    ax.plot([c[0] for c in curve], [c[1] for c in curve], marker=MARKERS[i], color=COLORS[i], label=f"N={N}", **style)
            ax.set_title(f"d={d} (k={d + 2}), {metric} accuracy", fontsize=11)
            ax.set_xlabel("thinking tokens (bucket median)")
            ax.grid(alpha=0.25)
        axes[row][0].set_ylabel("accuracy")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "accuracy_vs_length.png"), dpi=150)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for i, d in enumerate(ds):
        es = [e for e in summary if e["d"] == d]
        axes[0].plot([e["N"] for e in es], [e["Lstar_decision"] for e in es], marker=MARKERS[i], color=COLORS[i], label=f"d={d} (k={d + 2})", **style)
    axes[0].set_xticks(Ns)
    axes[0].set_xlabel("N (lines = DFA run length)")
    for i, N in enumerate(Ns):
        es = [e for e in summary if e["N"] == N]
        axes[1].plot([e["k"] for e in es], [e["Lstar_decision"] for e in es], marker=MARKERS[i], color=COLORS[i], label=f"N={N}", **style)
    axes[1].set_xticks([d + 2 for d in ds])
    axes[1].set_xlabel("k (DFA states = d + 2)")
    for i, d in enumerate(ds):
        for j, N in enumerate(Ns):
            e = next((e for e in summary if e["d"] == d and e["N"] == N), None)
            if e:
                axes[2].scatter(e["mean_state_changes"], e["Lstar_decision"], color=COLORS[i], marker=MARKERS[j], s=70,
                                label=f"d={d}, N={N}", edgecolors="white", linewidths=2)
    axes[2].set_xlabel("mean state changes per problem")
    axes[0].set_ylabel("L* (thinking tokens, decision accuracy)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lstar_vs_complexity.png"), dpi=150)


if __name__ == "__main__":
    main()
