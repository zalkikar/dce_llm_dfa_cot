import os
import csv
import argparse
import numpy as np
from collections import defaultdict
from deadcode.score import load_jsonl, score
from analyze_optim_rl import lstar


def fit(keys, L):
    X = np.column_stack([np.ones(len(keys)), [N for _, N in keys], [d + 2 for d, _ in keys]]).astype(float)
    b = np.linalg.lstsq(X, L, rcond=None)[0]
    loo = np.array([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(L, i), rcond=None)[0] for i in range(len(keys))])
    r2 = lambda p: 1 - ((L - p) ** 2).sum() / ((L - L.mean()) ** 2).sum()
    return b, r2(X @ b), r2(loo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", default="analysis/bucket_sensitivity.csv")
    parser.add_argument("--bins", type=int, nargs="+", default=[3, 4, 5, 8, 10])
    parser.add_argument("--metric", choices=["decision", "exact"], default="decision")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    data = {item["id"]: item for item in load_jsonl(args.data)}
    cells = defaultdict(list)
    for gen in load_jsonl(args.results):
        item = data[gen["id"]]
        s = score(item, gen["answer"])
        ok = s["correct"] if args.metric == "exact" else s.get("decision_correct", False)
        cells[(item["params"]["d"], item["params"]["N"])].append((gen["n_thinking_tokens"], bool(ok), gen["finished_thinking"]))
    keys = sorted(cells)

    rows = []
    for drop in (False, True):
        for method in ("ours", "paper"):
            for nb in args.bins:
                use = {k: [c for c in cells[k] if c[2] or not drop] for k in keys}
                L = np.array([lstar([c[0] for c in use[k]], [c[1] for c in use[k]], nb, method)[0] for k in keys])
                b, r2_in, r2_loo = fit(keys, L)
                rows.append({"lstar_method": method, "bins": nb, "drop_truncated": drop, "n_cells": len(keys),
                             "corr_N": np.corrcoef(L, [N for _, N in keys])[0, 1],
                             "corr_k": np.corrcoef(L, [d + 2 for d, _ in keys])[0, 1],
                             "intercept": b[0], "coef_N": b[1], "coef_k": b[2], "r2_in": r2_in, "r2_loo": r2_loo})

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'method':6s} {'bins':>4s} {'capped':>7s} {'r(L*,N)':>8s} {'r(L*,k)':>8s} {'coef N':>7s} {'coef k':>7s} {'R2 in':>6s} {'R2 loo':>7s}")
    for r in rows:
        print(f"{r['lstar_method']:6s} {r['bins']:4d} {'dropped' if r['drop_truncated'] else 'kept':>7s} {r['corr_N']:8.2f} {r['corr_k']:8.2f} "
              f"{r['coef_N']:7.1f} {r['coef_k']:7.1f} {r['r2_in']:6.2f} {r['r2_loo']:7.2f}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
