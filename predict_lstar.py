import os
import argparse
import numpy as np
from collections import defaultdict
from deadcode.score import load_jsonl, score
from analyze_optim_rl import complexity, lstar, doable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", default="analysis/predict")
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--metric", choices=["decision", "exact"], default="decision")
    parser.add_argument("--features", nargs="*", default=[], choices=["n_state_changes", "n_states_visited", "n_dead_lines"],
                        help="extra per-cell mean features on top of N and k")
    parser.add_argument("--drop-truncated", action="store_true")
    parser.add_argument("--lstar-method", choices=["ours", "paper"], default="ours")
    parser.add_argument("--doable-floor", type=float, default=None, help="fit only cells with acc at L* minus SEM > floor")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = {item["id"]: item for item in load_jsonl(args.data)}
    cells = defaultdict(list)
    for gen in load_jsonl(args.results):
        if args.drop_truncated and not gen["finished_thinking"]:
            continue
        item = data[gen["id"]]
        s = score(item, gen["answer"])
        ok = s["correct"] if args.metric == "exact" else s.get("decision_correct", False)
        cells[(item["params"]["d"], item["params"]["N"])].append((gen["n_thinking_tokens"], bool(ok), complexity(item)))
    keys = sorted(cells)
    res = {k: lstar([c[0] for c in cells[k]], [c[1] for c in cells[k]], args.bins, args.lstar_method) for k in keys}
    if args.doable_floor is not None:
        keys = [k for k in keys if doable(res[k][1], next(c[2] for c in res[k][2] if c[:2] == res[k][:2]), args.doable_floor)]

    L = np.array([res[k][0] for k in keys])
    cols = [np.array([N for _, N in keys], float), np.array([d + 2 for d, _ in keys], float)]
    cols += [np.array([np.mean([c[2][f] for c in cells[k]]) for k in keys]) for f in args.features]
    names = ["N", "k"] + args.features
    X = np.column_stack([np.ones(len(keys))] + cols)

    b = np.linalg.lstsq(X, L, rcond=None)[0]
    loo = np.array([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(L, i), rcond=None)[0] for i in range(len(keys))])
    print(f"{len(keys)} cells, {sum(len(v) for v in cells.values())} generations")
    print("L* = " + f"{b[0]:.0f} " + " ".join(f"{'+' if c >= 0 else '-'} {abs(c):.1f}*{n}" for c, n in zip(b[1:], names)))
    print(f"R^2 in-sample = {r2(L, X @ b):.2f}   leave-one-cell-out = {r2(L, loo):.2f}   (paper average: 0.65)")
    print(f"mean absolute leave-one-cell-out error = {np.abs(L - loo).mean():.0f} tokens")
    with open(os.path.join(args.out, "lstar_predictions.csv"), "w") as f:
        f.write("d,N,k,Lstar,Lstar_pred_loo\n")
        for (d, N), y, p in zip(keys, L, loo):
            f.write(f"{d},{N},{d + 2},{y:.0f},{p:.0f}\n")

    ds = sorted({d for d, _ in keys})
    fig, ax = plt.subplots(figsize=(5, 4.6))
    lim = [0, max(L.max(), loo.max()) * 1.08]
    ax.plot(lim, lim, color="#9c9c9c", linestyle="--", linewidth=1, label="perfect prediction")
    for i, d in enumerate(ds):
        idx = [j for j, (dd, _) in enumerate(keys) if dd == d]
        ax.scatter(loo[idx], L[idx], color=SERIES[i % len(SERIES)], s=50, edgecolors="white", linewidths=1.5, label=f"d={d} (k={d + 2})", zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted L* (leave-one-cell-out)")
    ax.set_ylabel("measured L*")
    ax.set_title(f"L* ~ {' + '.join(names)}   R² = {r2(L, loo):.2f}", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "lstar_prediction.png"), dpi=150)


if __name__ == "__main__":
    main()
