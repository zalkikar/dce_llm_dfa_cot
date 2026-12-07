import os
import csv
import json
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
from deadcode.score import load_jsonl, score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker


COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def complexity(item):
    before, after = item["states_before"][1:], item["states_after"][1:]
    return {
        "k": item["params"]["d"] + 2,
        "N": len(item["symbols"]),
        "n_state_changes": sum(b != a for b, a in zip(before, after)),
        "n_states_visited": len(set(item["states_after"])),
        "n_dead_lines": len(item["dead_lines"]),
    }


def lstar(lengths, correct, n_bins, method="ours"):
    if method == "paper":
        return lstar_paper(lengths, correct, n_bins)
    order = np.argsort(lengths)
    lengths, correct = np.asarray(lengths)[order], np.asarray(correct, dtype=float)[order]
    bins = [b for b in np.array_split(np.arange(len(lengths)), n_bins) if len(b)]
    curve = [(float(np.median(lengths[b])), float(correct[b].mean()), len(b)) for b in bins]
    best = max(range(len(curve)), key=lambda i: curve[i][1])
    return curve[best][0], curve[best][1], curve


def lstar_paper(lengths, correct, n_bins):
    """L* as in Lee et al. (2025). Ported from celine-lee/critical_thinking."""
    df = pd.DataFrame({"len": np.asarray(lengths), "ok": np.asarray(correct, dtype=float)})
    unique_lengths = df["len"].unique()
    if len(unique_lengths) == 1:
        curve = [(float(unique_lengths[0]), float(df["ok"].mean()), len(df))]
    else:
        if len(unique_lengths) < n_bins:
            df["b"] = pd.qcut(df["len"], q=len(unique_lengths) + 1, duplicates="drop")
        else:
            unique_vals, counts = np.unique(df["len"], return_counts=True)
            cumulative_counts = np.cumsum(counts)
            boundaries = [unique_vals[0]]
            target_size = len(df) / n_bins
            for b in range(1, n_bins):
                idx = np.searchsorted(cumulative_counts, b * target_size, side="left")
                if idx >= len(unique_vals):
                    idx = len(unique_vals) - 1
                while idx < len(unique_vals) and unique_vals[idx] <= boundaries[-1]:
                    idx += 1
                if idx >= len(unique_vals):
                    break
                boundaries.append(unique_vals[idx])
            if boundaries[-1] < unique_vals[-1]:
                boundaries.append(unique_vals[-1])
            df["b"] = pd.cut(df["len"], bins=np.unique(boundaries), include_lowest=True, duplicates="drop")
        g = df.groupby("b", observed=True)["ok"]
        curve = [(float((iv.left + iv.right) / 2), float(m), int(n)) for (iv, m), n in zip(g.mean().items(), g.count())]
    best = int(np.argmax([c[1] for c in curve]))
    return curve[best][0], curve[best][1], curve


def doable(acc, n, floor):
    """Lee et al.'s cell filter."""
    sem = np.sqrt(acc * (1 - acc) / (n - 1)) if n > 1 else np.nan
    return bool(acc - sem > floor)


def bootstrap_lstar(lengths, correct, n_bins, method, B, rng):
    lengths, correct = np.asarray(lengths), np.asarray(correct)
    idx = rng.integers(0, len(lengths), size=(B, len(lengths)))
    return np.array([lstar(lengths[i], correct[i], n_bins, method)[0] for i in idx])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", default="analysis")
    parser.add_argument("--bins", type=int, default=8, help="equal-count length buckets per cell")
    parser.add_argument("--drop-truncated", action="store_true",
                        help="drop generations that hit the token limit (default: keep them, scored as they are)")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--lstar-method", choices=["ours", "paper"], default="ours",
                        help="ours: equal-count buckets, bucket median (default); paper: Lee et al. buckets, interval midpoint")
    parser.add_argument("--doable-floor", type=float, default=None,
                        help="mark cells with acc at L* minus SEM > floor (paper's filter); bootstrap correlations use only these")
    parser.add_argument("--bootstrap", type=int, default=0, help="bootstrap resamples for L* and Corr(L*, N/k) CIs (0 = off)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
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

    summary, curves, boots = [], {}, {}
    for (d, N), rs in sorted(cells.items()):
        lengths = [r["n_thinking_tokens"] for r in rs]
        entry = {"d": d, "N": N, "k": d + 2, "n": len(rs),
                 "mean_state_changes": float(np.mean([r["n_state_changes"] for r in rs])),
                 "mean_states_visited": float(np.mean([r["n_states_visited"] for r in rs])),
                 "mean_dead_lines": float(np.mean([r["n_dead_lines"] for r in rs])),
                 "median_thinking_tokens": float(np.median(lengths)),
                 "truncated": sum(not r["finished_thinking"] for r in rs)}
        for metric in ("exact", "decision"):
            L, acc, curve = lstar(lengths, [r[metric] for r in rs], args.bins, args.lstar_method)
            entry[f"acc_{metric}"] = float(np.mean([r[metric] for r in rs]))
            entry[f"Lstar_{metric}"], entry[f"acc_at_Lstar_{metric}"] = L, acc
            curves[(d, N, metric)] = curve
            if args.doable_floor is not None:
                n_peak = next(c[2] for c in curve if c[0] == L and c[1] == acc)
                entry[f"doable_{metric}"] = doable(acc, n_peak, args.doable_floor)
            if args.bootstrap:
                b = bootstrap_lstar(lengths, [r[metric] for r in rs], args.bins, args.lstar_method, args.bootstrap, rng)
                entry[f"Lstar_{metric}_lo"], entry[f"Lstar_{metric}_hi"] = np.percentile(b, [2.5, 97.5])
                boots[(d, N, metric)] = b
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
    if args.bootstrap:
        for metric in ("exact", "decision"):
            es = [e for e in summary if e.get(f"doable_{metric}", True)]
            if len(es) < 3:
                continue
            N_, k_ = np.array([e["N"] for e in es], float), np.array([e["k"] for e in es], float)
            L_ = np.array([e[f"Lstar_{metric}"] for e in es])
            B_ = np.array([boots[(e["d"], e["N"], metric)] for e in es])
            for name, x in (("N", N_), ("k", k_)):
                r_b = [np.corrcoef(B_[:, j], x)[0, 1] for j in range(B_.shape[1]) if B_[:, j].std() > 0]
                lo, hi = np.percentile(r_b, [2.5, 97.5])
                print(f"{metric}: Corr(L*, {name}) = {np.corrcoef(L_, x)[0, 1]:.2f}  95% bootstrap CI [{lo:.2f}, {hi:.2f}]  ({len(es)} cells)")

    if not args.no_plots:
        plot(summary, curves, args.out)


def lstar_err(es):
    """Bootstrap error bars."""
    if "Lstar_decision_lo" not in es[0]:
        return None
    y = np.array([e["Lstar_decision"] for e in es])
    return np.clip([y - [e["Lstar_decision_lo"] for e in es], [e["Lstar_decision_hi"] for e in es] - y], 0, None)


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

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    bar = dict(capsize=2, elinewidth=1, alpha=0.9)
    dodge = lambda i, n, w: (i - (n - 1) / 2) * w
    for i, d in enumerate(ds):
        es = [e for e in summary if e["d"] == d]
        axes[0].errorbar([e["N"] + dodge(i, len(ds), 1.5) for e in es], [e["Lstar_decision"] for e in es], yerr=lstar_err(es),
                         marker=MARKERS[i], color=COLORS[i], label=f"d={d} (k={d + 2})", **style, **bar)
    axes[0].set_xticks(Ns)
    axes[0].set_xlabel("N (lines = DFA run length)")
    for i, N in enumerate(Ns):
        es = [e for e in summary if e["N"] == N]
        axes[1].errorbar([e["k"] + dodge(i, len(Ns), 0.06) for e in es], [e["Lstar_decision"] for e in es], yerr=lstar_err(es),
                         marker=MARKERS[i], color=COLORS[i], label=f"N={N}", **style, **bar)
    axes[1].set_xticks([d + 2 for d in ds])
    axes[1].set_xlabel("k (DFA states = d + 2)")
    for i, d in enumerate(ds):
        for j, N in enumerate(Ns):
            e = next((e for e in summary if e["d"] == d and e["N"] == N), None)
            if e:
                x = e["mean_state_changes"] + dodge(j, len(Ns), 0.03)
                axes[2].errorbar(x, e["Lstar_decision"], yerr=lstar_err([e]), color=COLORS[i], marker=MARKERS[j],
                                 markersize=9, markeredgecolor="white", linestyle="none", **bar)
    axes[2].set_xlabel("mean state changes per problem")
    axes[2].set_title("colour = d (left), marker = N (middle)", fontsize=9)
    axes[0].set_ylabel("L* (thinking tokens, decision accuracy)")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_locator(matplotlib.ticker.FixedLocator([500, 1000, 2000, 4000, 8000, 16000]))
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for ax in axes:
        ax.grid(alpha=0.25)
    for ax in axes[:2]:
        ax.legend(frameon=False, fontsize=8)
    if "Lstar_decision_lo" in summary[0]:
        fig.suptitle("L* with 95% bootstrap intervals (resampling problems within each cell)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lstar_vs_complexity.png"), dpi=150)


if __name__ == "__main__":
    main()
