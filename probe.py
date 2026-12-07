import os
import csv
import glob
import argparse
import torch
import torch.nn as nn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRIGGERS = {"terminator", "if_false"}


class LinearProbe(nn.Module):
    def __init__(self, input_size, output_size=2):
        super().__init__()
        self.output = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.output(x)


def load(paths, use_heads, layers, head_layers=None):
    meta = {"y_state": [], "y_drop": [], "groups": [], "surface": [], "nonadjacent": [], "d": []}
    hidden, heads = [], []
    for p in paths:
        z = np.load(p)
        kinds, levels = z["kinds"], z["levels"]
        rows = np.arange(1, len(kinds))
        sel = layers if layers is not None else slice(None)
        hidden.append(z["hidden"][rows][:, sel])
        if use_heads:
            heads.append(z["heads"][rows] if head_layers is None else z["heads"][rows][:, head_layers])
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


def fit_eval_torch(X, y, train, test, nonadjacent, groups, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    tr_idx, val_idx = next(GroupShuffleSplit(1, test_size=args.val_size, random_state=args.seed)
                           .split(train, groups=groups[train]))
    tr, val = train[tr_idx], train[val_idx]
    to_t = lambda idx: torch.from_numpy(np.asarray(X[idx], dtype=np.float32)).to(device)
    x_tr, x_val, x_te = to_t(tr), to_t(val), to_t(test)
    mu, sigma = x_tr.mean(dim=0), x_tr.std(dim=0).clamp_min(1e-6)
    x_tr, x_val, x_te = (x_tr - mu) / sigma, (x_val - mu) / sigma, (x_te - mu) / sigma
    y_all = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(device)
    y_tr, y_val, y_te = y_all[tr], y_all[val], y_all[test]

    probe = LinearProbe(x_tr.size(1), int(y_all.max().item()) + 1).to(device)
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(probe.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        optimizer = torch.optim.Adam(probe.parameters(), lr=args.lr, weight_decay=args.wd)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_state = -1.0, None
    for _ in range(args.epochs):
        probe.train()
        perm = torch.randperm(x_tr.size(0), device=device)
        for s in range(0, x_tr.size(0), args.batch_size):
            batch = perm[s:s + args.batch_size]
            loss = criterion(probe(x_tr[batch]), y_tr[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        probe.eval()
        with torch.no_grad():
            acc = (probe(x_val).argmax(dim=-1) == y_val).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        correct = (probe(x_te).argmax(dim=-1) == y_te).cpu().numpy()
    na = nonadjacent[test]
    return float(correct.mean()), float(correct[na].mean()) if na.any() else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations", default="activations")
    parser.add_argument("--out", default="analysis/probe")
    parser.add_argument("--target", choices=["state", "drop"], default="state",
                        help="state = Live/Dead@j after each line; drop = whether the line is dead")
    parser.add_argument("--layers", type=int, nargs="+", default=None, help="hidden-state indices to load (default: all)")
    parser.add_argument("--d", type=int, nargs="+", default=None, help="only use problems with these depths")
    parser.add_argument("--heads", action="store_true", help="also probe each attention head (slow)")
    parser.add_argument("--head-layers", type=int, nargs="+", default=None,
                        help="with --heads: only these transformer layers (0-based), e.g. to split heads across GPUs (default: all)")
    parser.add_argument("--skip-hidden", action="store_true", help="skip the per-layer hidden-state probes (e.g. for a heads-only shard)")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=["sklearn", "torch"], default="sklearn",
                        help="torch: LinearProbe trained as in onset steering's train_probe.py (the options below)")
    parser.add_argument("--epochs", type=int, default=30, help="torch backend only")
    parser.add_argument("--batch-size", type=int, default=1024, help="torch backend only")
    parser.add_argument("--lr", type=float, default=1e-3, help="torch backend only")
    parser.add_argument("--wd", type=float, default=1e-4, help="torch backend only: weight decay (onset train_probe.py default)")
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam", help="torch backend only")
    parser.add_argument("--val-size", type=float, default=0.2,
                        help="torch backend only: share of train problems held out for early stopping")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.activations, "*.npz")))
    hidden, heads, meta = load(paths, args.heads, [0] if args.skip_hidden else args.layers, args.head_layers)
    keep = np.isin(meta["d"], args.d) if args.d else np.ones(len(meta["d"]), bool)
    hidden, meta = hidden[keep], {k: v[keep] for k, v in meta.items()}
    heads = heads[keep] if heads is not None else None
    y = meta[f"y_{args.target}"]
    train, test = next(GroupShuffleSplit(1, test_size=args.test_size, random_state=args.seed)
                       .split(hidden, y, meta["groups"]))
    na = meta["nonadjacent"]
    if args.backend == "torch":
        fit = lambda X: fit_eval_torch(X, y, train, test, na, meta["groups"], args)
    else:
        fit = lambda X: fit_eval(X, y, train, test, na, args.C)
    print(f"{len(y)} lines from {len(set(meta['groups']))} problems; classes {dict(zip(*np.unique(y, return_counts=True)))}")

    values, counts = np.unique(y[train], return_counts=True)
    majority = values[counts.argmax()]
    rows = [{"probe": "majority", "layer": "", "acc": float((y[test] == majority).mean()),
             "acc_nonadjacent": float((y[test][na[test]] == majority).mean())}]
    surface = OneHotEncoder(handle_unknown="ignore").fit_transform(meta["surface"].astype(str)).toarray()
    acc, acc_na = fit(surface)
    rows.append({"probe": "surface", "layer": "", "acc": acc, "acc_nonadjacent": acc_na})
    print(f"majority {rows[0]['acc']:.3f}   surface {acc:.3f} (nonadjacent {acc_na:.3f})")

    layer_ids = [] if args.skip_hidden else (args.layers if args.layers is not None else list(range(hidden.shape[1])))
    for j, layer in enumerate(layer_ids):
        acc, acc_na = fit(hidden[:, j].astype(np.float32))
        rows.append({"probe": "hidden", "layer": layer, "acc": acc, "acc_nonadjacent": acc_na})
        print(f"layer {layer:2d}  acc {acc:.3f}  nonadjacent {acc_na:.3f}")

    with open(os.path.join(args.out, f"probe_{args.target}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    head_acc = None
    if heads is not None:
        n_heads = heads.shape[2]
        if args.head_layers is None:
            n_layers, head_layer_ids = heads.shape[1], list(range(heads.shape[1]))
            head_acc = np.zeros((n_layers, n_heads))
        else:
            n_layers, head_layer_ids = int(np.load(paths[0])["heads"].shape[1]), args.head_layers
            head_acc = np.full((n_layers, n_heads), np.nan)
        for j, l in enumerate(head_layer_ids):
            for h in range(n_heads):
                head_acc[l, h], _ = fit(heads[:, j, h].astype(np.float32))
            print(f"heads of layer {l}: best {np.nanmax(head_acc[l]):.3f} (head {np.nanargmax(head_acc[l])})")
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
