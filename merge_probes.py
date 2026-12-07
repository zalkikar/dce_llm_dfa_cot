import os
import csv
import argparse
import numpy as np
from probe import plot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="probe.py --out directories of the shards")
    parser.add_argument("--target", choices=["state", "drop"], default="state")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    baselines, hidden = {}, {}
    head_acc = None
    for d in args.inputs:
        fp = os.path.join(d, f"probe_{args.target}.csv")
        if os.path.exists(fp):
            for r in csv.DictReader(open(fp)):
                row = {"probe": r["probe"], "layer": int(r["layer"]) if r["layer"] else "",
                       "acc": float(r["acc"]), "acc_nonadjacent": float(r["acc_nonadjacent"])}
                if row["probe"] == "hidden":
                    hidden[row["layer"]] = row
                else:
                    baselines.setdefault(row["probe"], row)
        hp = os.path.join(d, f"probe_{args.target}_heads.npy")
        if os.path.exists(hp):
            h = np.load(hp)
            head_acc = h if head_acc is None else np.fmax(head_acc, h)

    rows = [baselines[k] for k in ("majority", "surface") if k in baselines] + [hidden[l] for l in sorted(hidden)]
    with open(os.path.join(args.out, f"probe_{args.target}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["probe", "layer", "acc", "acc_nonadjacent"])
        w.writeheader()
        w.writerows(rows)
    if head_acc is not None:
        np.save(os.path.join(args.out, f"probe_{args.target}_heads.npy"), head_acc)
        missing = int(np.isnan(head_acc).any(axis=1).sum())
        if missing:
            print(f"[warn] {missing} layers have no head results")
    print(f"{len(hidden)} hidden-state layers" + (f", heads for {head_acc.shape[0]} layers" if head_acc is not None else ""))
    for r in rows:
        print(f"  {r['probe']:8s} {str(r['layer']):>3s}  acc {r['acc']:.3f}  nonadjacent {r['acc_nonadjacent']:.3f}")
    plot(rows, head_acc, argparse.Namespace(target=args.target, out=args.out))


if __name__ == "__main__":
    main()
