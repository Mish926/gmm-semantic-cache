"""Run every experiment of the final report, in phases, in parallel, resumable.

Phases (run in this order; each skips runs that already have a result file):
  dev      choose the cluster threshold lambda (and the Beta band) on the 20% dev classes
  main     all methods on the 80% test classes, several stream orders
  lambda   lambda sweep on the test classes (pooling from per-prompt to global)
  repro    vCache local + static on the full benchmark in its original order (paper setup)
  hier     hierarchical Beta: choose pool (lambda) and prior strength m on dev, then test
  sweep2   finer lambda sweeps on the test classes for the cluster and hierarchical policies

Usage:
    python scripts/run_online_suite.py --data data/processed/lmarena_e5.npz --seeds -1 1 2 --jobs 4
    python scripts/run_online_suite.py --data data/processed/lmarena_gte.npz --seeds -1 --jobs 4 \\
        --phases dev main
Stop any time with Ctrl-C; rerunning continues where it left off.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one BLAS thread per worker; parallelism comes from jobs

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_online import run_one, run_tag  # noqa: E402

STATIC_THRESHOLDS = [0.80, 0.83, 0.86, 0.89, 0.92, 0.95, 0.97, 0.98, 0.99]  # vCache's grid
DELTAS = [0.01, 0.02, 0.03, 0.05, 0.07]
DEV_DELTAS = [0.02, 0.05]
LAMBDAS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
BANDS = [0.02, 0.05, 0.10]
HIER_LAMBDAS = [-2.0, 0.86, 0.90, 0.94]   # -2 = one pool for the whole cache
HIER_MS = [2.0, 4.0, 8.0]
SWEEP2_LAMBDAS = [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94]


def _worker(kwargs):
    t0 = time.time()
    try:
        s = run_one(**kwargs)
        return kwargs, s, time.time() - t0, None
    except Exception as exc:  # report and keep going
        return kwargs, None, time.time() - t0, repr(exc)


def run_many(jobs, tasks, out_dir):
    todo = []
    for t in tasks:
        tag = run_tag(t["data"], t["method"], t["param"], t["seed"], t["max_samples"],
                      t.get("lam"), t.get("n_clusters"), t.get("merge_identical", False),
                      t.get("band"), t.get("split", "all"), t.get("m"))
        if not (Path(out_dir) / f"{tag}.json").exists():
            todo.append(dict(t, out_dir=out_dir))
    print(f"  {len(tasks) - len(todo)} already done, {len(todo)} to run", flush=True)
    results = []
    if not todo:
        return
    with get_context("spawn").Pool(jobs) as pool:
        for i, (kw, s, sec, err) in enumerate(pool.imap_unordered(_worker, todo), 1):
            label = f"{kw['method']:<14} p={kw['param']:<5g} seed={kw['seed']:<3} " \
                    f"lam={kw.get('lam', '-')!s:<5} m={kw.get('m', '-')!s:<4} " \
                    f"split={kw.get('split', 'all')}"
            if err:
                print(f"  [{i}/{len(todo)}] FAILED {label}: {err}", flush=True)
            else:
                print(f"  [{i}/{len(todo)}] {label}  hit {s['hit_rate']:.3f}  "
                      f"err {s['error_rate']:.4f}  ({sec:.0f}s)", flush=True)
                results.append(s)
    return results


def load(out_dir, **match):
    found = []
    for f in Path(out_dir).glob("*.json"):
        if f.name.startswith("selected_"):
            continue
        s = json.loads(f.read_text())
        if all(s.get(k) == v for k, v in match.items()):
            found.append(s)
    return found


def select_lambda(out_dir, data_stem, max_samples):
    """Best lambda on dev: highest mean hit rate among settings whose realised error never
    exceeds its target delta; ties broken towards larger lambda (smaller clusters)."""
    best = None
    for lam in LAMBDAS:
        runs = [r for r in load(out_dir, data=data_stem, split="dev", method="cluster",
                                seed=-1, max_samples=max_samples) if r.get("lam") == lam]
        runs = [r for r in runs if r["param"] in DEV_DELTAS]
        if len(runs) < len(DEV_DELTAS):
            continue
        ok = all(r["error_rate"] <= r["param"] for r in runs)
        score = sum(r["hit_rate"] for r in runs) / len(runs)
        key = (ok, score, lam)
        if best is None or key > best[0]:
            best = (key, lam)
    return None if best is None else best[1]


def select_band(out_dir, data_stem, lam, max_samples):
    best = None
    for band in BANDS:
        runs = [r for r in load(out_dir, data=data_stem, split="dev", method="beta", seed=-1,
                                max_samples=max_samples)
                if r.get("lam") == lam and r.get("band") == band and r["param"] in DEV_DELTAS]
        if len(runs) < len(DEV_DELTAS):
            continue
        ok = all(r["error_rate"] <= r["param"] for r in runs)
        key = (ok, sum(r["hit_rate"] for r in runs) / len(runs), -band)
        if best is None or key > best[0]:
            best = (key, band)
    return None if best is None else best[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[-1, 1, 2])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=60000)
    p.add_argument("--phases", nargs="+",
                   default=["dev", "main", "lambda", "repro", "hier", "sweep2"])
    p.add_argument("--out-dir", default="results/online")
    args = p.parse_args()

    data, stem, n, out = args.data, Path(args.data).stem, args.max_samples, args.out_dir
    base = dict(data=data, max_samples=n)
    sel_path = Path(out) / f"selected_{stem}.json"

    if "dev" in args.phases:
        print("== dev: choose lambda on the dev classes", flush=True)
        tasks = [dict(base, method="cluster", param=d, seed=-1, lam=l, split="dev")
                 for l in LAMBDAS for d in DEV_DELTAS]
        tasks += [dict(base, method=m, param=d, seed=-1, split="dev")
                  for m in ("local", "global") for d in DEV_DELTAS]
        run_many(args.jobs, tasks, out)
        lam = select_lambda(out, stem, n)
        print(f"  selected lambda = {lam}", flush=True)
        print("== dev: choose the Beta similarity band at that lambda", flush=True)
        run_many(args.jobs, [dict(base, method="beta", param=d, seed=-1, lam=lam, band=b,
                                  split="dev") for b in BANDS for d in DEV_DELTAS], out)
        band = select_band(out, stem, lam, n)
        print(f"  selected band = {band}", flush=True)
        Path(out).mkdir(parents=True, exist_ok=True)
        sel_path.write_text(json.dumps(dict(lam=lam, band=band), indent=2))

    if not sel_path.exists():
        sys.exit(f"{sel_path} missing: run the dev phase first")
    hier_path = Path(out) / f"selected_hier_{stem}.json"
    sel = json.loads(sel_path.read_text())
    lam, band = sel["lam"], sel["band"]

    if "main" in args.phases:
        print(f"== main: all methods on the test classes (lambda={lam}, band={band})", flush=True)
        tasks = []
        for seed in args.seeds:
            tasks += [dict(base, method="static", param=t, seed=seed, split="test")
                      for t in STATIC_THRESHOLDS]
            for d in DELTAS:
                tasks += [dict(base, method="local", param=d, seed=seed, split="test"),
                          dict(base, method="global", param=d, seed=seed, split="test"),
                          dict(base, method="cluster", param=d, seed=seed, lam=lam, split="test"),
                          dict(base, method="beta", param=d, seed=seed, lam=lam, band=band,
                               split="test")]
        run_many(args.jobs, tasks, out)
        print("== main: random-cluster ablation (same number of clusters as ours)", flush=True)
        tasks = []
        for seed in args.seeds:
            for d in DELTAS:
                ours = [r for r in load(out, data=stem, split="test", method="cluster", seed=seed,
                                        param=d, max_samples=n) if r.get("lam") == lam]
                if ours:
                    tasks.append(dict(base, method="random_cluster", param=d, seed=seed,
                                      n_clusters=ours[0]["n_clusters"], split="test"))
        run_many(args.jobs, tasks, out)

    if "lambda" in args.phases:
        print("== lambda sweep on the test classes (original order, delta = 0.02)", flush=True)
        run_many(args.jobs, [dict(base, method="cluster", param=0.02, seed=-1, lam=l,
                                  split="test") for l in LAMBDAS], out)

    if "repro" in args.phases:
        print("== repro: vCache paper setup (all classes, original order)", flush=True)
        tasks = [dict(base, method="local", param=d, seed=-1, split="all") for d in DELTAS]
        tasks += [dict(base, method="static", param=t, seed=-1, split="all")
                  for t in STATIC_THRESHOLDS]
        run_many(args.jobs, tasks, out)

    if "hier" in args.phases:
        print(f"== hier: choose pool lambda and prior strength m on dev (band={band})", flush=True)
        run_many(args.jobs, [dict(base, method="hbeta", param=d, seed=-1, lam=l, m=m, band=band,
                                  split="dev")
                             for l in HIER_LAMBDAS for m in HIER_MS for d in DEV_DELTAS], out)
        best = None
        for l in HIER_LAMBDAS:
            for m in HIER_MS:
                runs = [r for r in load(out, data=stem, split="dev", method="hbeta", seed=-1,
                                        max_samples=n)
                        if r.get("lam") == l and r.get("m") == m and r.get("band") == band
                        and r["param"] in DEV_DELTAS]
                if len(runs) < len(DEV_DELTAS):
                    continue
                ok = all(r["error_rate"] <= r["param"] for r in runs)
                key = (ok, sum(r["hit_rate"] for r in runs) / len(runs), -m)
                if best is None or key > best[0]:
                    best = (key, l, m)
        hier = dict(lam=best[1], m=best[2], band=band)
        print(f"  selected {hier}", flush=True)
        hier_path.write_text(json.dumps(hier, indent=2))
        print("== hier: test classes, all targets and orders", flush=True)
        run_many(args.jobs, [dict(base, method="hbeta", param=d, seed=seed, lam=hier["lam"],
                                  m=hier["m"], band=band, split="test")
                             for seed in args.seeds for d in DELTAS], out)

    if "sweep2" in args.phases:
        hier = json.loads(hier_path.read_text()) if hier_path.exists() else dict(m=4.0)
        print("== sweep2: finer lambda sweeps on the test classes (original order)", flush=True)
        tasks = [dict(base, method="cluster", param=0.02, seed=-1, lam=l, split="test")
                 for l in SWEEP2_LAMBDAS]
        tasks += [dict(base, method="hbeta", param=d, seed=-1, lam=l, m=hier["m"], band=band,
                       split="test") for l in [-2.0] + SWEEP2_LAMBDAS for d in (0.02, 0.05)]
        run_many(args.jobs, tasks, out)

    print("all requested phases finished")


if __name__ == "__main__":
    main()
