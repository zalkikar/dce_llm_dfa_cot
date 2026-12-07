import os
import csv
import argparse
import numpy as np
from collections import defaultdict
from deadcode.score import load_jsonl, score
from analyze_optim_rl import lstar, complexity, COLORS, MARKERS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D


FEATURES = {"N": "N", "k": "k", "changes": "state changes", "dead": "dead lines"}
MODELS = [["N", "k"], ["N", "k", "changes"], ["N", "k", "dead"], ["N", "k", "changes", "dead"]]


def fit(X, y):
    A = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    loo = np.array([A[i] @ np.linalg.lstsq(np.delete(A, i, 0), np.delete(y, i), rcond=None)[0] for i in range(len(y))])
    r2 = lambda p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    Z = (X - X.mean(0)) / X.std(0)
    bz = np.linalg.lstsq(np.column_stack([np.ones(len(y)), Z]), (y - y.mean()) / y.std(), rcond=None)[0][1:]
    return r2(A @ b), r2(loo), bz, loo


def ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f" [{lo:.2f}, {hi:.2f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--out", default="analysis/combined")
    parser.add_argument("--lstar-method", choices=["ours", "paper"], default="paper")
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--metric", choices=["decision", "exact"], default="decision")
    parser.add_argument("--drop-truncated", action="store_true", help="exclude traces that hit the token limit")
    parser.add_argument("--skip-d", type=int, nargs="*", default=[], help="leave out these depths (e.g. 0)")
    parser.add_argument("--bootstrap", type=int, default=0, help="resamples for 95%% intervals (0 = off)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    data = {item["id"]: item for path in args.data for item in load_jsonl(path)}
    cells, seen = defaultdict(list), set()
    for path in args.results:
        for gen in load_jsonl(path):
            if gen["id"] in seen or gen["id"] not in data:
                continue
            seen.add(gen["id"])
            item = data[gen["id"]]
            p = item["params"]
            if p["d"] in args.skip_d or (args.drop_truncated and not gen["finished_thinking"]):
                continue
            s = score(item, gen["answer"])
            c = complexity(item)
            cells[(p["d"], p["N"], p.get("n_regions", 1))].append({
                "L": gen["n_thinking_tokens"], "finished": gen["finished_thinking"],
                "ok": bool(s["correct"] if args.metric == "exact" else s.get("decision_correct", False)),
                "changes": c["n_state_changes"], "dead": c["n_dead_lines"]})
    keys = sorted(cells)

    rows = []
    for d, N, r in keys:
        rs = cells[(d, N, r)]
        L, ok = np.array([x["L"] for x in rs]), np.array([x["ok"] for x in rs])
        ls, acc_at, _ = lstar(L, ok, args.bins, args.lstar_method)
        rows.append({"d": d, "N": N, "regions": r, "k": d + 2, "n": len(rs),
                     "changes": float(np.mean([x["changes"] for x in rs])), "dead": float(np.mean([x["dead"] for x in rs])),
                     "accuracy": float(ok.mean()), "no_answer": float(np.mean([not x["finished"] for x in rs])),
                     "median": float(np.median(L)), "Lstar": float(ls), "acc_at_Lstar": float(acc_at)})
    boot = None
    if args.bootstrap:
        boot = np.zeros((len(keys), args.bootstrap))
        boot_acc = np.zeros((len(keys), args.bootstrap))
        for i, key in enumerate(keys):
            L = np.array([x["L"] for x in cells[key]])
            ok = np.array([x["ok"] for x in cells[key]])
            idx = rng.integers(0, len(L), size=(args.bootstrap, len(L)))
            boot[i] = [lstar(L[j], ok[j], args.bins, args.lstar_method)[0] for j in idx]
            boot_acc[i] = ok[idx].mean(1)
            rows[i]["Lstar_lo"], rows[i]["Lstar_hi"] = np.percentile(boot[i], [2.5, 97.5])

    with open(os.path.join(args.out, "combined_cells.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    col = lambda name: np.array([x[name] for x in rows], float)
    y = {"Lstar": col("Lstar"), "accuracy": col("accuracy")}
    print(f"{sum(x['n'] for x in rows)} generations, {len(rows)} cells (d, N, regions); L* = {args.lstar_method}, "
          f"{args.bins} buckets; {args.metric} accuracy" + ("; token-limit runs dropped" if args.drop_truncated else "")
          + (f"; d {args.skip_d} left out" if args.skip_d else ""))
    print("\ncorrelations across cells")
    for target in ("Lstar", "accuracy"):
        for f_ in ("N", "k", "changes", "dead"):
            r = np.corrcoef(y[target], col(f_))[0, 1]
            extra = ""
            if boot is not None:
                B = boot if target == "Lstar" else boot_acc
                extra = ci([np.corrcoef(B[:, j], col(f_))[0, 1] for j in range(B.shape[1]) if B[:, j].std() > 0])
            print(f"  r({target}, {FEATURES[f_]}) = {r:.2f}{extra}")
    print("\nregressions (standardized coefficients; R^2 in-sample / leave-one-cell-out)")
    loo_best = None
    for target in ("Lstar", "accuracy"):
        for feats in MODELS:
            X = np.column_stack([col(f_) for f_ in feats])
            r2, r2_loo, bz, loo = fit(X, y[target])
            if target == "Lstar" and feats == ["N", "k", "changes"]:
                loo_best = loo
            coefs = []
            for j, f_ in enumerate(feats):
                extra = ""
                if boot is not None:
                    B = boot if target == "Lstar" else boot_acc
                    extra = ci([fit(X, B[:, b])[2][j] for b in range(B.shape[1])])
                coefs.append(f"{FEATURES[f_]} {bz[j]:+.2f}{extra}")
            print(f"  {target} ~ {' + '.join(FEATURES[f_] for f_ in feats):34s} R2 {r2:.2f} / {r2_loo:.2f}   " + ", ".join(coefs))

    ds, Ns, Rs = sorted({x["d"] for x in rows}), sorted({x["N"] for x in rows}), sorted({x["regions"] for x in rows})
    rmark = {r: m for r, m in zip(Rs, ["o", "s", "^", "D"])}

    def err(xs):
        if "Lstar_lo" not in xs[0]:
            return None
        v = np.array([x["Lstar"] for x in xs])
        return np.clip([v - [x["Lstar_lo"] for x in xs], [x["Lstar_hi"] for x in xs] - v], 0, None)

    def panels(metric, ylabel, fname, logy):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
        bar = dict(capsize=2, elinewidth=1, alpha=0.9)
        for i, d in enumerate(ds):
            for r in Rs:
                xs = sorted([x for x in rows if x["d"] == d and x["regions"] == r], key=lambda x: x["N"])
                if not xs:
                    continue
                off = (Rs.index(r) - (len(Rs) - 1) / 2) * 2.0 + (i - (len(ds) - 1) / 2) * 0.6
                axes[0].errorbar([x["N"] + off for x in xs], [x[metric] for x in xs], yerr=err(xs) if metric == "Lstar" else None,
                                 color=COLORS[i % len(COLORS)], marker=rmark[r], linestyle="-" if r == 1 else "--",
                                 linewidth=1.5, markersize=6, **bar)
        for j, N in enumerate(Ns):
            for r in Rs:
                xs = sorted([x for x in rows if x["N"] == N and x["regions"] == r], key=lambda x: x["k"])
                if not xs:
                    continue
                off = (Rs.index(r) - (len(Rs) - 1) / 2) * 0.08 + (j - (len(Ns) - 1) / 2) * 0.02
                axes[1].errorbar([x["k"] + off for x in xs], [x[metric] for x in xs], yerr=err(xs) if metric == "Lstar" else None,
                                 color=COLORS[j % len(COLORS)], marker=rmark[r], linestyle="-" if r == 1 else "--",
                                 linewidth=1.5, markersize=6, **bar)
        for x in rows:
            i = ds.index(x["d"])
            axes[2].errorbar(x["changes"], x[metric], yerr=err([x]) if metric == "Lstar" else None, color=COLORS[i % len(COLORS)],
                             marker=rmark[x["regions"]], markersize=7, markeredgecolor="white", linestyle="none", **bar)
        axes[0].set_xticks(Ns)
        axes[0].set_xlabel("N (lines = DFA run length)")
        axes[1].set_xticks([d + 2 for d in ds])
        axes[1].set_xlabel("k (DFA states = d + 2)")
        axes[2].set_xlabel("mean DFA state changes per problem")
        axes[0].set_ylabel(ylabel)
        if logy:
            axes[0].set_yscale("log")
            axes[0].yaxis.set_major_locator(matplotlib.ticker.FixedLocator([250, 500, 1000, 2000, 4000, 8000, 16000]))
            axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        dh = [Line2D([], [], color=COLORS[i % len(COLORS)], marker="o", label=f"d={d} (k={d + 2})") for i, d in enumerate(ds)]
        nh = [Line2D([], [], color=COLORS[j % len(COLORS)], marker="o", label=f"N={N}") for j, N in enumerate(Ns)]
        rh = [Line2D([], [], color="#555555", marker=rmark[r], linestyle="-" if r == 1 else "--", label=f"{r} region{'s' if r > 1 else ''}") for r in Rs]
        axes[0].legend(handles=dh + rh, frameon=False, fontsize=7)
        axes[1].legend(handles=nh + rh, frameon=False, fontsize=7)
        axes[2].legend(handles=rh, frameon=False, fontsize=7, title="colour = d", title_fontsize=7)
        for ax in axes:
            ax.grid(alpha=0.25)
        if metric == "Lstar" and boot is not None:
            fig.suptitle("L* with 95% bootstrap intervals (problems resampled within each cell)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, fname), dpi=150)
        plt.close(fig)

    panels("Lstar", f"L* (thinking tokens, {args.metric} accuracy)", "combined_lstar.png", True)
    panels("accuracy", f"overall {args.metric} accuracy", "combined_accuracy.png", False)

    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    for x, p in zip(rows, loo_best):
        ax.scatter(p, x["Lstar"], color=COLORS[ds.index(x["d"]) % len(COLORS)], marker=rmark[x["regions"]], s=30)
    lim = [0, max(max(loo_best), y["Lstar"].max()) * 1.05]
    ax.plot(lim, lim, color="#9c9c9c", linestyle="--", linewidth=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted L* (leave-one-cell-out)")
    ax.set_ylabel("measured L*")
    ax.set_title(f"L* ~ N + k + state changes  ({len(rows)} cells)", fontsize=10)
    ax.legend(handles=[Line2D([], [], color=COLORS[i % len(COLORS)], marker="o", linestyle="none", label=f"d={d}") for i, d in enumerate(ds)]
              + [Line2D([], [], color="#555555", marker=rmark[r], linestyle="none", label=f"{r} region{'s' if r > 1 else ''}") for r in Rs],
              frameon=False, fontsize=7, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "combined_prediction.png"), dpi=150)
    print(f"\nwritten to {args.out}/")


if __name__ == "__main__":
    main()
