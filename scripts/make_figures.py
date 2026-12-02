"""Build every figure and table of the final report from results/online/.

Outputs (in figures/report/ and results/report/):
  fig_tradeoff_<data>.png    error rate vs hit rate, all methods (test classes, mean +- sd over orders)
  fig_guarantee_<data>.png   realised error rate vs target delta
  fig_coldstart_<data>.png   hit rate vs number of earlier prompts of the same class
  fig_lambda_<data>.png      lambda sweep: from per-prompt (vCache) to global pooling
  fig_thresholds_<data>.png  learned per-cluster thresholds
  table_main_<data>.md/.csv  hit and error rates per method and target
  table_repro_<data>.md      vCache paper setup (all classes, original order)
  clusters_<data>.md         example prompts from clusters with the highest / lowest thresholds

Usage:
    python scripts/make_figures.py --data lmarena_e5
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Categorical order validated for colour-blind separation; marker shapes are the second encoding.
STYLE = {
    "hbeta":          dict(label="Ours: hierarchical Beta",       color="#257de0", marker="o"),
    "local":          dict(label="vCache (per-prompt)",           color="#f47230", marker="s"),
    "global":         dict(label="vCache-global",                 color="#00b894", marker="^"),
    "beta":           dict(label="Ours: pooled Beta",             color="#f2a600", marker="D"),
    "cluster":        dict(label="Cluster-pooled vCache",         color="#6a4ce2", marker="h"),
    "random_cluster": dict(label="Random-cluster vCache",         color="#ee7fac", marker="v"),
    "static":         dict(label="Static threshold (GPTCache)",   color="#8a8a8a", marker="x"),
}
ORDER = ["hbeta", "beta", "local", "global", "cluster", "random_cluster", "static"]
PLOT_ORDER = ["hbeta", "beta", "local", "global", "static"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def load_runs(res_dir, data):
    runs = []
    for f in Path(res_dir).glob("*.json"):
        if f.name.startswith("selected_"):
            continue
        s = json.loads(f.read_text())
        if s.get("data") == data and not s.get("merged"):
            runs.append(s)
    return runs


def main_runs(runs, lam, band, hier=None):
    keep = []
    for r in runs:
        if r.get("split") != "test":
            continue
        m = r["method"]
        if m == "cluster" and r.get("lam") != lam:
            continue
        if m == "beta" and (r.get("lam") != lam or r.get("band") != band):
            continue
        if m == "hbeta" and (hier is None or r.get("lam") != hier["lam"]
                             or r.get("m") != hier["m"] or r.get("band") != hier["band"]):
            continue
        keep.append(r)
    return keep


def aggregate(runs):
    """method -> param -> (hit mean, hit sd, err mean, err sd, n orders)"""
    groups = defaultdict(list)
    for r in runs:
        groups[(r["method"], r["param"])].append(r)
    out = defaultdict(dict)
    for (m, p), rs in groups.items():
        h = np.array([r["hit_rate"] for r in rs])
        e = np.array([r["error_rate"] for r in rs])
        out[m][p] = (h.mean(), h.std(), e.mean(), e.std(), len(rs))
    return out


def fig_tradeoff(agg, out_path, title):
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for m in PLOT_ORDER:
        if m not in agg:
            continue
        ps = sorted(agg[m])
        h = np.array([agg[m][p][0] for p in ps]); hs = np.array([agg[m][p][1] for p in ps])
        e = np.array([agg[m][p][2] for p in ps]); es = np.array([agg[m][p][3] for p in ps])
        st = STYLE[m]
        ax.errorbar(100 * e, 100 * h, xerr=100 * es, yerr=100 * hs, color=st["color"],
                    marker=st["marker"], ms=5, lw=2.2 if m == "hbeta" else 1.4,
                    capsize=0, elinewidth=0.8, label=st["label"],
                    ls="-" if m != "static" else "--")
    ax.set_xlabel("error rate (% of all prompts answered wrongly)", color=INK, fontsize=9)
    ax.set_ylabel("cache hit rate (% of prompts served)", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def fig_guarantee(agg, out_path, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    lim = 0
    for m in PLOT_ORDER:
        if m == "static" or m not in agg:
            continue
        ps = sorted(agg[m])
        e = np.array([agg[m][p][2] for p in ps]); es = np.array([agg[m][p][3] for p in ps])
        st = STYLE[m]
        ax.errorbar(100 * np.array(ps), 100 * e, yerr=100 * es, color=st["color"],
                    marker=st["marker"], ms=5, lw=1.6, capsize=0, label=st["label"])
        lim = max(lim, max(ps))
    ax.plot([0, 100 * lim], [0, 100 * lim], color=MUTED, lw=1, ls=":", label="error = target")
    ax.set_xlabel("target error rate delta (%)", color=INK, fontsize=9)
    ax.set_ylabel("realised error rate (%)", color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def fig_coldstart(res_dir, runs, delta, out_path, title):
    bins = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 9), (10, 10 ** 9)]
    labels = ["1", "2", "3", "4-5", "6-9", "10+"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3))
    for m in ["hbeta", "beta", "local", "global"]:
        rs = [r for r in runs if r["method"] == m and abs(r["param"] - delta) < 1e-9]
        if not rs:
            continue
        hits, errs = [], []
        for r in rs:
            z = np.load(Path(res_dir) / f"{r['tag']}.npz")
            k = z["prior_same_class"]
            masks = [(k >= a) & (k <= b) for a, b in bins]
            hits.append([z["hit"][mk].mean() if mk.any() else np.nan for mk in masks])
            errs.append([z["error"][mk].mean() if mk.any() else np.nan for mk in masks])
        st = STYLE[m]
        x = np.arange(len(bins))
        axes[0].plot(x, 100 * np.nanmean(hits, 0), color=st["color"], marker=st["marker"],
                     ms=5, lw=1.8, label=st["label"])
        axes[1].plot(x, 100 * np.nanmean(errs, 0), color=st["color"], marker=st["marker"],
                     ms=5, lw=1.8)
    for ax, yl in zip(axes, ["cache hit rate (%)", "error rate (%)"]):
        ax.set_xticks(np.arange(len(bins)), labels)
        ax.set_xlabel("earlier prompts of the same class in the stream", color=INK, fontsize=9)
        ax.set_ylabel(yl, color=INK, fontsize=9)
        style_axes(ax)
    axes[1].axhline(100 * delta, color=MUTED, lw=1, ls=":")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def fig_lambda(runs, out_path, title, hier=None, delta=0.02):
    """Hit and error rate against the cluster threshold lambda, for the cluster-pooled
    vCache and the hierarchical Beta policy, with per-prompt and one-pool references."""
    def pick(method, **kw):
        return [r for r in runs if r["method"] == method and r.get("split") == "test"
                and r["seed"] == -1 and abs(r["param"] - delta) < 1e-9
                and all(r.get(k) == v for k, v in kw.items())]
    clus = sorted([r for r in pick("cluster") if r["lam"] >= 0.8], key=lambda r: r["lam"])
    hb = []
    if hier:
        hb = sorted([r for r in pick("hbeta", m=hier["m"], band=hier["band"]) if r["lam"] > 0],
                    key=lambda r: r["lam"])
    if not clus and not hb:
        return False
    refs = [("local", pick("local"), "--"), ("global", pick("global"), "-.")]
    one_pool = pick("hbeta", lam=-2.0, m=hier["m"], band=hier["band"]) if hier else []
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    lines = []
    for ax, key, yl in [(axes[0], "hit_rate", "cache hit rate (%)"),
                        (axes[1], "error_rate", "error rate (%)")]:
        if clus:
            ax.plot([r["lam"] for r in clus], [100 * r[key] for r in clus],
                    color=STYLE["cluster"]["color"], marker="h", ms=5, lw=2,
                    label=STYLE["cluster"]["label"])
        if hb:
            ax.plot([r["lam"] for r in hb], [100 * r[key] for r in hb],
                    color=STYLE["hbeta"]["color"], marker="o", ms=5, lw=2,
                    label=STYLE["hbeta"]["label"])
        for m, rs, ls in refs:
            if rs:
                ax.axhline(100 * rs[0][key], color=STYLE[m]["color"], ls=ls, lw=1.3,
                           label=STYLE[m]["label"])
        if one_pool:
            ax.axhline(100 * one_pool[0][key], color=STYLE["hbeta"]["color"], ls=":", lw=1.3,
                       label="Hierarchical Beta, one pool")
        ax.set_xlabel("cluster threshold lambda (higher = smaller clusters)", color=INK, fontsize=9)
        ax.set_ylabel(yl, color=INK, fontsize=9)
        style_axes(ax)
    axes[1].axhline(100 * delta, color=MUTED, lw=1, ls=(0, (1, 3)))
    axes[1].text(axes[1].get_xlim()[0], 100 * delta, f" target {100*delta:g}%", color=MUTED,
                 fontsize=7, va="bottom")
    axes[0].legend(frameon=False, fontsize=6.5, loc="best")
    fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    rows = ["| Policy | lambda | Clusters | Hit rate (%) | Error rate (%) |", "|---|---|---|---|---|"]
    for name, rs in (("Cluster-pooled vCache", clus), ("Hierarchical Beta", hb)):
        for r in rs:
            rows.append(f"| {name} | {r['lam']:g} | {r.get('n_clusters', '')} | "
                        f"{100*r['hit_rate']:.1f} | {100*r['error_rate']:.2f} |")
    Path(str(out_path).replace("figures/report/fig_lambda", "results/report/table_lambda")
         .replace(".png", ".md")).write_text("\n".join(rows) + "\n")
    return True


def tables(agg, md_path, csv_path):
    lines = ["| Method | Target | Hit rate (%) | Error rate (%) | Orders |", "|---|---|---|---|---|"]
    rows = ["method,param,hit_mean,hit_sd,err_mean,err_sd,n"]
    for m in ORDER:
        for p in sorted(agg.get(m, {})):
            h, hs, e, es, n = agg[m][p]
            tgt = f"t = {p:g}" if m == "static" else f"delta = {p:g}"
            lines.append(f"| {STYLE[m]['label']} | {tgt} | {100*h:.1f} ± {100*hs:.1f} | "
                         f"{100*e:.2f} ± {100*es:.2f} | {n} |")
            rows.append(f"{m},{p},{h:.5f},{hs:.5f},{e:.5f},{es:.5f},{n}")
    Path(md_path).write_text("\n".join(lines) + "\n")
    Path(csv_path).write_text("\n".join(rows) + "\n")


def repro_table(runs, md_path):
    rs = [r for r in runs if r.get("split") == "all" and r["seed"] == -1
          and r["method"] in ("local", "static")]
    if not rs:
        return
    lines = ["| Method | Setting | Hit rate (%) | Error rate (%) | Prompts |", "|---|---|---|---|---|"]
    for r in sorted(rs, key=lambda r: (r["method"], r["param"])):
        setting = f"delta = {r['param']:g}" if r["method"] == "local" else f"t = {r['param']:g}"
        lines.append(f"| {STYLE[r['method']]['label']} | {setting} | {100*r['hit_rate']:.1f} | "
                     f"{100*r['error_rate']:.2f} | {r['n']:,} |")
    Path(md_path).write_text("\n".join(lines) + "\n")


def cluster_report(res_dir, runs, data_dir, data, delta, fig_path, md_path, lam):
    rs = [r for r in runs if r["method"] == "cluster" and r.get("split") == "test"
          and r["seed"] == -1 and abs(r["param"] - delta) < 1e-9 and r.get("lam") == lam]
    if not rs:
        print(f"no cluster-pooled run at lambda={lam}; skipping the cluster report")
        return
    z = np.load(Path(res_dir) / f"{rs[0]['tag']}.npz")
    pool_ids, pool_n, t_hat = z["pool_ids"], z["pool_n"], z["pool_t_hat"]
    entry_cluster, entry_query = z["entry_cluster"], z["entry_query"]
    fitted = (pool_n >= 30) & np.isfinite(t_hat)
    if fitted.sum() == 0:
        print("no cluster has >= 30 observations; skipping the cluster report")
        return

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.hist(t_hat[fitted], bins=30, color=STYLE["cluster"]["color"], edgecolor="white", lw=0.6)
    ax.set_xlabel("learned similarity threshold t of a cluster", color=INK, fontsize=9)
    ax.set_ylabel("clusters (with >= 30 observations)", color=INK, fontsize=9)
    ax.set_title(f"{fitted.sum()} clusters, lambda = {rs[0]['lam']}", color=INK, fontsize=10, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    prompts_path = Path(data_dir) / f"{data}_prompts.json"
    prompts = json.loads(prompts_path.read_text()) if prompts_path.exists() else None
    order = np.argsort(t_hat[fitted])
    ids, ns, ts = pool_ids[fitted][order], pool_n[fitted][order], t_hat[fitted][order]
    lines = [f"# Clusters with the lowest and highest learned thresholds ({data}, delta={delta})", ""]
    for title, sel in (("Lowest thresholds (reuse is safe at modest similarity)",
                        range(min(5, len(ids)))),
                       ("Highest thresholds (near-duplicates can still need different answers)",
                        range(len(ids) - 1, max(len(ids) - 6, -1), -1))):
        lines += [f"## {title}", ""]
        for i in sel:
            members = entry_query[entry_cluster == ids[i]][:4]
            lines.append(f"- cluster {ids[i]}: t = {ts[i]:.3f}, {ns[i]} observations, "
                         f"{(entry_cluster == ids[i]).sum()} cached prompts")
            if prompts:
                for q in members:
                    text = prompts[q].replace("\n", " ").strip()
                    lines.append(f"    - {text[:110]}{'...' if len(text) > 110 else ''}")
        lines.append("")
    Path(md_path).write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="lmarena_e5", help="dataset stem, e.g. lmarena_e5")
    p.add_argument("--res-dir", default="results/online")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--delta", type=float, default=0.02, help="target used for single-delta plots")
    p.add_argument("--cluster-lam", type=float, default=0.88,
                   help="lambda of the cluster-pooled run used to show per-cluster thresholds")
    args = p.parse_args()

    sel = json.loads((Path(args.res_dir) / f"selected_{args.data}.json").read_text())
    hier_path = Path(args.res_dir) / f"selected_hier_{args.data}.json"
    hier = json.loads(hier_path.read_text()) if hier_path.exists() else None
    runs = load_runs(args.res_dir, args.data)
    main = main_runs(runs, sel["lam"], sel["band"], hier)
    agg = aggregate(main)
    fig_dir, tab_dir = Path("figures/report"), Path("results/report")
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    d = args.data
    n_orders = max((v[4] for m in agg.values() for v in m.values()), default=0)
    fig_tradeoff(agg, fig_dir / f"fig_tradeoff_{d}.png",
                 f"{d}: hit rate vs error rate (test classes, {n_orders} stream orders)")
    fig_guarantee(agg, fig_dir / f"fig_guarantee_{d}.png", f"{d}: does the error target hold?")
    fig_coldstart(args.res_dir, main, args.delta, fig_dir / f"fig_coldstart_{d}.png",
                  f"{d}: cold start at delta = {args.delta:g}")
    fig_lambda(runs, fig_dir / f"fig_lambda_{d}.png",
               f"{d}: from per-prompt to global pooling (delta = 0.02)", hier)
    tables(agg, tab_dir / f"table_main_{d}.md", tab_dir / f"table_main_{d}.csv")
    repro_table(runs, tab_dir / f"table_repro_{d}.md")
    cluster_report(args.res_dir, runs, args.data_dir, d, args.delta,
                   fig_dir / f"fig_thresholds_{d}.png", tab_dir / f"clusters_{d}.md",
                   args.cluster_lam)
    print(f"selected lambda {sel['lam']}, band {sel['band']}; hierarchical: {hier}")
    print((tab_dir / f"table_main_{d}.md").read_text())
    print(f"figures in {fig_dir}, tables in {tab_dir}")


if __name__ == "__main__":
    main()
