"""Batch EM for a mixture of von Mises-Fisher distributions on prompt embeddings.

Produces the learning-objective plot the report requires (average log-likelihood per prompt
after each EM iteration) and measures how well the learned clusters line up with answer
classes (purity), compared with the online DP-vMF clustering used by the cache.

Usage:
    python scripts/fit_vmf_em.py --data data/processed/lmarena_e5.npz --k 300 --n 20000
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semcache.embed import l2_normalize
from semcache.online.mixture import OnlineDPVMF, batch_vmf_em
from semcache.vcache_data import class_split_mask, load_prepared


def purity(assign, labels):
    total = 0
    for k in np.unique(assign):
        total += np.bincount(labels[assign == k]).max()
    return total / len(labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/lmarena_e5.npz")
    p.add_argument("--k", type=int, default=300)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--lam", type=float, default=None, help="online DP-vMF threshold to compare")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    stem = Path(args.data).stem
    X, labels, _ = load_prepared(args.data)
    rows = np.nonzero(class_split_mask(labels, "test"))[0]
    rows = np.random.default_rng(args.seed).permutation(rows)[:args.n]
    X = l2_normalize(X[rows]).astype(np.float32)
    y = np.unique(labels[rows], return_inverse=True)[1]
    print(f"{stem}: {len(rows):,} test-class prompts, dim {X.shape[1]}, {y.max() + 1:,} classes")

    fit = batch_vmf_em(X, args.k, n_iter=args.iters, seed=args.seed)
    hist = np.array(fit["loglik_history"])
    print("log-likelihood per prompt:", " ".join(f"{v:.2f}" for v in hist[[0, 1, 2, 5, 10, -1]]))
    drops = np.diff(hist)
    print(f"largest decrease between iterations: {min(drops.min(), 0):.2e} "
          "(the approximate kappa update makes EM only approximately monotone)")
    res = {"data": stem, "n": int(len(rows)), "k": args.k, "loglik_history": hist.tolist(),
           "batch_em_purity": purity(fit["resp_argmax"], y),
           "median_kappa": float(np.median(fit["kappas"]))}

    sel_path = Path("results/online") / f"selected_{stem}.json"
    lam = args.lam if args.lam is not None else (
        json.loads(sel_path.read_text())["lam"] if sel_path.exists() else 0.9)
    online = OnlineDPVMF(lam)
    assign = np.array([online.add(x) for x in X])
    res.update(online_lam=lam, online_clusters=int(online.n_clusters),
               online_purity=purity(assign, y))
    print(json.dumps({k: v for k, v in res.items() if k != "loglik_history"}, indent=2))

    Path("results/report").mkdir(parents=True, exist_ok=True)
    Path(f"results/report/vmf_em_{stem}.json").write_text(json.dumps(res, indent=2))
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(np.arange(len(hist)), hist, color="#257de0", lw=2, marker="o", ms=3)
    ax.set_xlabel("EM iteration", fontsize=9)
    ax.set_ylabel("average log-likelihood per prompt", fontsize=9)
    ax.set_title(f"Batch EM, vMF mixture (K = {args.k})", fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    Path("figures/report").mkdir(parents=True, exist_ok=True)
    fig.savefig(f"figures/report/fig_em_{stem}.png", dpi=220)
    print(f"saved figures/report/fig_em_{stem}.png")


if __name__ == "__main__":
    main()
