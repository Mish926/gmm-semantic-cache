"""Run one cache policy over one prompt stream under the online (vCache) protocol.

Methods
  static          fixed cosine threshold                       --param = threshold
  local           vCache, per-prompt threshold model           --param = delta (target error)
  global          vCache-global, one shared threshold model    --param = delta
  cluster         ours: threshold model pooled per vMF cluster --param = delta, --lam
  beta            ours: Beta-Bernoulli per cluster              --param = epsilon, --lam
  random_cluster  ablation: pooled per RANDOM cluster           --param = delta, --n-clusters
  hbeta           ours: hierarchical Beta-Bernoulli            --param = epsilon, --lam, --m, --band
                  (--lam -2 pools over the whole cache)

Stream order: --seed -1 keeps the dataset's own order (as vCache's benchmark does);
any other seed shuffles the prompts.
Split: --split all (every prompt), dev (a fixed 20% of classes, for choosing hyperparameters)
or test (the other 80% of classes, for evaluation).

Usage:
    python scripts/run_online.py --data data/processed/lmarena_e5.npz --method cluster \\
        --param 0.02 --lam 0.9 --seed -1
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from semcache.embed import l2_normalize
from semcache.online.mixture import OnlineDPVMF, RandomPartition
from semcache.online.policies import (BetaCluster, HierBeta, StaticThreshold, VerifiedCluster,
                                      VerifiedGlobal, VerifiedLocal)
from semcache.online.simulator import simulate
from semcache.vcache_data import class_split_mask, load_prepared, merge_identical_text_classes

_DATA_CACHE = {}


def load_stream_data(path, merge_identical=False):
    key = (str(path), merge_identical)
    if key not in _DATA_CACHE:
        X, labels, prompts = load_prepared(path)
        if merge_identical:
            labels, _ = merge_identical_text_classes(labels, prompts)
        _DATA_CACHE[key] = (l2_normalize(X).astype(np.float32), np.asarray(labels))
    return _DATA_CACHE[key]


def make_policy(method, param, lam=0.9, n_clusters=1000, seed=0, band=0.05, m=4.0):
    if method == "static":
        return StaticThreshold(param)
    if method == "local":
        return VerifiedLocal(param, seed=seed)
    if method == "global":
        return VerifiedGlobal(param, seed=seed)
    if method == "cluster":
        return VerifiedCluster(param, OnlineDPVMF(lam), seed=seed)
    if method == "beta":
        return BetaCluster(param, OnlineDPVMF(lam), band=band, seed=seed)
    if method == "random_cluster":
        return VerifiedCluster(param, RandomPartition(n_clusters, seed=seed), seed=seed)
    if method == "hbeta":
        return HierBeta(param, OnlineDPVMF(lam), m=m, band=band, seed=seed)
    raise ValueError(method)


def run_tag(data, method, param, seed, max_samples, lam=None, n_clusters=None, merge=False, band=None,
            split="all", m=None):
    parts = [Path(data).stem + ("_merged" if merge else ""), split, method, f"p{param:g}",
             f"s{seed}", f"n{max_samples}"]
    if method in ("cluster", "beta", "hbeta") and lam is not None:
        parts.append(f"lam{lam:g}")
    if method == "beta" and band is not None and band != 0.05:
        parts.append(f"band{band:g}")
    if method == "hbeta":
        parts += [f"band{band:g}", f"m{m:g}"]
    if method == "random_cluster":
        parts.append(f"K{n_clusters}")
    return "__".join(parts)


def run_one(data, method, param, seed=-1, max_samples=60000, lam=0.9, n_clusters=1000,
            merge_identical=False, band=0.05, out_dir="results/online", progress=False,
            overwrite=False, split="all", m=4.0):
    tag = run_tag(data, method, param, seed, max_samples, lam, n_clusters, merge_identical, band,
                  split, m)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{tag}.json"
    if json_path.exists() and not overwrite:
        return json.loads(json_path.read_text())

    X, labels = load_stream_data(data, merge_identical)
    rows = np.nonzero(class_split_mask(labels, split))[0]
    order = rows if seed < 0 else rows[np.random.default_rng(seed).permutation(len(rows))]
    order = order[:max_samples]
    policy = make_policy(method, param, lam, n_clusters, seed=max(seed, 0), band=band, m=m)
    res = simulate(X, labels, order, policy, progress=progress)

    summary = res.summary()
    summary.update(dict(tag=tag, data=Path(data).stem, merged=merge_identical, split=split,
                        method=method, param=param, seed=seed, max_samples=max_samples))
    if method in ("cluster", "beta", "random_cluster", "hbeta"):
        clus = policy.clusterer
        sizes = np.bincount(policy.cluster_of) if policy.cluster_of else np.zeros(1)
        summary.update(dict(lam=lam if method != "random_cluster" else None,
                            n_clusters=int(clus.n_clusters),
                            median_cluster_size=float(np.median(sizes[sizes > 0])),
                            max_cluster_size=int(sizes.max())))
        if method in ("beta", "hbeta"):
            summary["band"] = band
        if method == "hbeta":
            summary["m"] = m
    if method == "random_cluster":
        summary["n_clusters_target"] = n_clusters

    extra = {}
    if method in ("cluster", "beta", "random_cluster", "hbeta"):
        ids = sorted(policy.pools)
        fits = [policy.pools[k].current_fit() if method in ("cluster", "random_cluster") else None
                for k in ids]
        extra = dict(
            entry_cluster=np.array(policy.cluster_of),
            pool_ids=np.array(ids),
            pool_n=np.array([policy.pools[k].n for k in ids]),
            pool_t_hat=np.array([f[0] if f else np.nan for f in fits]),
            pool_gamma=np.array([f[1] if f else np.nan for f in fits]),
        )
    np.savez_compressed(out_dir / f"{tag}.npz", order=order, hit=res.hit, error=res.error,
                        nn_sim=res.nn_sim, nn_correct=res.nn_correct,
                        prior_same_class=res.prior_same_class, entry_query=res.entry_query,
                        **extra)
    json_path.write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--method", required=True,
                   choices=["static", "local", "global", "cluster", "beta", "random_cluster", "hbeta"])
    p.add_argument("--param", type=float, required=True)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--max-samples", type=int, default=60000)
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--band", type=float, default=0.05)
    p.add_argument("--m", type=float, default=4.0, help="prior strength for hbeta")
    p.add_argument("--n-clusters", type=int, default=1000)
    p.add_argument("--merge-identical", action="store_true")
    p.add_argument("--split", default="all", choices=["all", "dev", "test"])
    p.add_argument("--out-dir", default="results/online")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    s = run_one(args.data, args.method, args.param, args.seed, args.max_samples, args.lam,
                args.n_clusters, args.merge_identical, args.band, args.out_dir, progress=True,
                overwrite=args.overwrite, split=args.split, m=args.m)
    print(json.dumps(s, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
