import os
import csv
import glob
import argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRIGGERS = {"terminator", "if_false"}


def load(paths, use_heads, layers):
    meta = {"y_state": [], "y_drop": [], "groups": [], "surface": [], "nonadjacent": [], "d": []}
    hidden, heads = [], []
    for p in paths:
        z = np.load(p)
        kinds, levels = z["kinds"], z["levels"]
        rows = np.arange(1, len(kinds))
        sel = layers if layers is not None else slice(None)
        hidden.append(z["hidden"][rows][:, sel])
        if use_heads:
            heads.append(z["heads"][rows])
        meta["y_state"] += list(z["states"][rows])
        meta["y_drop"] += list(z["dead"][rows])
        meta["groups"] += [os.path.basename(p)] * len(rows)
        meta["surface"] += [[levels[i], kinds[i], levels[i - 1], kinds[i - 1]] for i in rows]
        meta["nonadjacent"] += [kinds[i - 1] not in TRIGGERS for i in rows]
        meta["d"] += [int(z["d"])] * len(rows)
    meta = {k: np.array(v) for k, v in meta.items()}
    return np.concatenate(hidden), (np.concatenate(heads) if use_heads else None), meta


def fit_eval(X, y, train, test, nonadjacent, C):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=C))
    clf.fit(X[train], y[train])
    pred = clf.predict(X[test])
    na = nonadjacent[test]
    return float((pred == y[test]).mean()), float((pred[na] == y[test][na]).mean()) if na.any() else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", default="activations")
    parser.add_argument("--out", default="analysis/probe")
    parser.add_argument("--target", choices=["state", "drop"], default="state",
                        help="state = Live/Dead@j after each line; drop = whether the line is dead")
    parser.add_argument("--layers", type=int, nargs="+", default=None, help="hidden-state indices to load (default: all)")
    parser.add_argument("--d", type=int, nargs="+", default=None, help="only use problems with these depths")
    parser.add_argument("--heads", action="store_true", help="also probe each attention head (slow)")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.activations, "*.npz")))
    hidden, heads, meta = load(paths, args.heads, args.layers)
    keep = np.isin(meta["d"], args.d) if args.d else np.ones(len(meta["d"]), bool)
    hidden, meta = hidden[keep], {k: v[keep] for k, v in meta.items()}
    heads = heads[keep] if heads is not None else None
    y = meta[f"y_{args.target}"]
    train, test = next(GroupShuffleSplit(1, test_size=args.test_size, random_state=args.seed)
                       .split(hidden, y, meta["groups"]))
    na = meta["nonadjacent"]
    print(f"{len(y)} lines from {len(set(meta['groups']))} problems; classes {dict(zip(*np.unique(y, return_counts=True)))}")

    values, counts = np.unique(y[train], return_counts=True)
    majority = values[counts.argmax()]
    rows = [{"probe": "majority", "layer": "", "acc": float((y[test] == majority).mean()),
             "acc_nonadjacent": float((y[test][na[test]] == majority).mean())}]
    surface = OneHotEncoder(handle_unknown="ignore").fit_transform(meta["surface"].astype(str)).toarray()
    acc, acc_na = fit_eval(surface, y, train, test, na, args.C)
    rows.append({"probe": "surface", "layer": "", "acc": acc, "acc_nonadjacent": acc_na})
    print(f"majority {rows[0]['acc']:.3f}   surface {acc:.3f} (nonadjacent {acc_na:.3f})")

    layer_ids = args.layers if args.layers is not None else list(range(hidden.shape[1]))
    for j, layer in enumerate(layer_ids):
        acc, acc_na = fit_eval(hidden[:, j].astype(np.float32), y, train, test, na, args.C)
        rows.append({"probe": "hidden", "layer": layer, "acc": acc, "acc_nonadjacent": acc_na})
        print(f"layer {layer:2d}  acc {acc:.3f}  nonadjacent {acc_na:.3f}")

    with open(os.path.join(args.out, f"probe_{args.target}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    head_acc = None
    if heads is not None:
        n_layers, n_heads = heads.shape[1], heads.shape[2]
        head_acc = np.zeros((n_layers, n_heads))
        for l in range(n_layers):
            for h in range(n_heads):
                head_acc[l, h], _ = fit_eval(heads[:, l, h].astype(np.float32), y, train, test, na, args.C)
            print(f"heads of layer {l}: best {head_acc[l].max():.3f} (head {head_acc[l].argmax()})")
        np.save(os.path.join(args.out, f"probe_{args.target}_heads.npy"), head_acc)

    plot(rows, head_acc, args)


def plot(rows, head_acc, args):
    hid = [r for r in rows if r["probe"] == "hidden"]
    base = {r["probe"]: r for r in rows if r["probe"] != "hidden"}
    ncols = 2 if head_acc is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.2), squeeze=False)
    ax = axes[0][0]
    ax.plot([r["layer"] for r in hid], [r["acc"] for r in hid], color="#257de0", marker="o", linewidth=2, markersize=6, label="hidden state, all lines")
    ax.plot([r["layer"] for r in hid], [r["acc_nonadjacent"] for r in hid], color="#f47230", marker="s", linewidth=2, markersize=6, label="hidden state, non-adjacent lines")
    ax.axhline(base["surface"]["acc"], color="#9c9c9c", linestyle="--", linewidth=1.5, label="surface-feature baseline")
    ax.axhline(base["majority"]["acc"], color="#9c9c9c", linestyle=":", linewidth=1.5, label="majority class")
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("test accuracy")
    ax.set_title(f"Linear probe for DFA {args.target}", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    if head_acc is not None:
        im = axes[0][1].imshow(head_acc.T, aspect="auto", origin="lower", cmap="Blues")
        axes[0][1].set_xlabel("layer")
        axes[0][1].set_ylabel("head")
        axes[0][1].set_title("Per-head probe accuracy", fontsize=11)
        fig.colorbar(im, ax=axes[0][1])
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"probe_{args.target}.png"), dpi=150)


if __name__ == "__main__":
    main()
