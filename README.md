# Where Should a Semantic Cache Pool Its Evidence?

> A mixture-model study of verified semantic caching: per-prompt, per-cluster or global, which evidence lets an LLM cache reuse answers while keeping its error rate under a user-chosen bound?

LLM applications see many near-duplicate prompts ("What's Canada's capital?" / "Which city is the capital of Canada?"). A **semantic cache** embeds each prompt and, when a stored prompt is similar enough, returns the stored answer instead of calling the model. The hard part is deciding *how similar is similar enough*. A wrong reuse is a wrong answer served to a user.

[vCache](https://arxiv.org/abs/2502.03771) (ICLR 2026) bounds the rate of wrong answers at a target δ by learning a separate similarity threshold for every cached prompt. Every prompt starts with no evidence, so the cache is cautious for a long time. This project asks a modelling question: **should correctness evidence be pooled across prompts, and if so, over which groups?** We answer it with mixture models (an online Dirichlet-process von Mises–Fisher mixture, plus batch vMF EM) and conjugate Beta–Bernoulli models, all implemented from scratch, under vCache's exact online protocol.

**Final report:** [`docs/report/CS275P_Final_Report.pdf`](docs/report/CS275P_Final_Report.pdf)

![Hit rate against error rate and realised error against the target](figures/report/fig_tradeoff_lmarena_e5.png)

*LM-Arena benchmark, test classes, mean ± sd over three stream orders. Points further right serve more prompts from cache; points higher up serve more wrong answers.*

---

## Contents

- [Key findings](#key-findings)
- [Results](#results)
- [How it works](#how-it-works)
- [Setup](#setup)
- [Reproducing every number](#reproducing-every-number)
- [Project structure](#project-structure)
- [Design notes](#design-notes)
- [Limitations](#limitations)
- [Project history](#project-history)
- [Team](#team)
- [References](#references)

---

## Key findings

1. **Pooling one parametric threshold over different prompts is unsafe, and the failure can be invisible on held-out data.** A single global logistic threshold (vCache-global) breaks the error target in 27 of 45 runs, by up to 2.17×. On the gte embeddings it held the bound on our development classes and then broke it on the test classes.
2. **A conjugate model that pools correctness per similarity band is safe.** Our pooled Beta–Bernoulli cache held the target in all 45 runs (3 benchmarks/embeddings × 5 targets × 3 stream orders). It spends 43–80% of the error budget, against vCache's 7–32%. At δ ≥ 5% it serves more prompts than vCache (56.0% vs 44.4% at δ = 5%; 70.1% vs 46.8% at δ = 7%).
3. **Per-prompt evidence still wins at strict targets.** At δ ≤ 2% vCache serves more prompts than every pooled model we tried that also held the bound.
4. **Clustering helps only in a narrow window, and the window does not transfer.** Pooling per online DP-vMF cluster moves smoothly from global (few clusters) to vCache (one prompt per cluster). The λ values chosen on development classes broke the bound on the test classes for two of the three benchmark/embedding pairs. Random clusters of the same size do as well as the learned ones, so the gain comes from pooling, not from the mixture's geometry.
5. **A hierarchical Beta model was too conservative.** Shrinking each prompt toward a pooled prior spent only 16–19% of the budget and served fewer prompts than vCache. A prompt's wrong reuses count against every higher similarity, so early mistakes dominate.

---

## Results

All numbers are from `results/online/` and `results/report/` in this repository. Hit rate is the fraction of prompts answered from cache; error rate is the fraction of all prompts that received a wrong cached answer.

### Main table: SemBenchmarkLmArena, e5-large-v2, test classes, 3 stream orders (hit % / error %)

| Method | δ = 1% | δ = 2% | δ = 3% | δ = 5% | δ = 7% |
|---|---|---|---|---|---|
| vCache (per prompt) | **18.9** / 0.14 | **35.2** / 0.22 | **40.4** / 0.37 | 44.4 / 0.57 | 46.8 / 0.77 |
| vCache-global (one pool) | 17.9 / *1.52* | 55.5 / *4.28* | 71.4 / *5.17* | 82.0 / *6.01* | **85.9** / 6.51 |
| Pooled Beta (ours) | 14.1 / 0.78 | 26.7 / 1.52 | 37.8 / 2.25 | **56.0** / 3.46 | 70.1 / 4.73 |
| Hierarchical Beta (ours) | 6.1 / 0.17 | 11.6 / 0.35 | 16.2 / 0.54 | 23.9 / 0.87 | 30.3 / 1.18 |

*Italics: error above the target. Bold: most hits among methods that hold the target. vCache-global holds δ = 7% here, but breaks the target in 27 of 45 runs overall (see robustness).* Static thresholds for comparison: t = 0.99 gives 34.6 / 2.28, t = 0.98 gives 54.6 / 3.42.

### Robustness: runs over the error target (out of 15 = 5 targets × 3 orders)

| Method | LM-Arena, e5 | LM-Arena, gte | SearchQueries, gte |
|---|---|---|---|
| vCache | 0 | 0 | 0 |
| Pooled Beta (ours) | 0 | 0 | 0 |
| vCache-global | 12 | 12 | 3 |
| Cluster-pooled vCache (λ chosen on dev) | 12 | 6 | 0 |
| Random partition, same cluster count | 12 | 0 | 0 |

On SearchQueries (150,000 search queries, mostly singletons), every verified cache serves few prompts (vCache 2.3–9.5%). A static threshold of 0.98 serves 12.1% at 1.43% error, which beats them at similar error.

### Reproducing vCache

Under the vCache paper's own setup (all classes, original order, first 60,000 prompts), our reimplementation serves 18.1 / 33.6 / 38.7 / 42.6 / 44.4% of prompts at δ = 1 / 2 / 3 / 5 / 7%, with error 0.13–0.65%. That spends 9–13% of the budget, in line with the 12–14% that [Cui et al. (2026)](https://arxiv.org/abs/2611.02498) report.

### From per-prompt to global pooling

![Lambda sweep](figures/report/fig_lambda_lmarena_e5.png)

*Cluster-pooled vCache at δ = 2% as the DP-vMF threshold λ grows (more, tighter clusters). Large clusters (λ ≤ 0.86) break the target; λ = 0.88 holds it (0.50% error, 2,102 clusters) and serves 39.6% against vCache's 35.5%, but this window was found on test results and did not come out of the development selection.*

### Learned structure

![Batch vMF EM and learned thresholds](figures/report/fig_em_lmarena_e5.png)

*Batch EM for a 300-component vMF mixture on 20,000 test-class prompts. The average log-likelihood rises monotonically from 2,131 to 3,025 per prompt. Online DP-vMF clustering at λ = 0.9 finds 2,603 clusters with purity 0.90 for 2,733 true classes.*

---

## How it works

**Online protocol (identical to vCache).** Prompts arrive one at a time and the cache starts empty. For each prompt, the cache finds the nearest cached prompt by cosine similarity *s*, then either **serves** its answer or **explores**: it calls the LLM, observes whether the cached answer would have been correct (*c* = 1 if the two prompts share a class), records that observation, and inserts the new prompt only if *c* = 0. Error rate = wrong answers served / all prompts.

**Generative model.**

```
z_i  ~ CRP / DP(α)                     cluster of cached prompt i
x_i | z_i = k ~ vMF(μ_k, κ)            its unit-norm embedding
c_ij | s_ij, z_i = k ~ Bernoulli(ρ_k,b(s_ij))   is reusing i's answer for prompt j correct?
```

The cache decides at the nearest neighbour's similarity *s* whether the posterior probability of correctness is high enough to keep the overall error below δ.

**Where evidence is pooled.** The policies differ only in which observations inform the decision:

| Policy | Evidence used | Model |
|---|---|---|
| vCache | this cached prompt's own observations | logistic curve σ(γ(s − t)), delta-method uncertainty on t |
| vCache-global | every observation | the same logistic curve, one for the whole cache |
| Cluster-pooled vCache | observations of prompts in the same DP-vMF cluster | the same logistic curve, one per cluster |
| Pooled Beta (ours) | every observation with similarity in [s − w, s] | Beta(1 + correct, 1 + wrong); serve with probability min(1, δ / (1 − ρ_L)), ρ_L = 5% posterior quantile |
| Hierarchical Beta (ours) | pooled prior + this prompt's observations at similarity ≤ s | Beta prior with strength m centred on the pooled rate |
| Random partition | observations in a random group of the same size as a cluster | ablation for the cluster policy |

**Clustering.** `OnlineDPVMF` is the small-variance limit of a Dirichlet-process vMF mixture (DP-vMF-means; Straub et al. 2015, Kulis & Jordan 2012): a prompt joins the cluster whose mean direction is most similar if that similarity is at least λ, otherwise it opens a new cluster. λ moves the model from one global pool (λ → −1) to one cluster per prompt (λ → 1), which is exactly vCache. `batch_vmf_em` fits a K-component vMF mixture with EM (Banerjee et al. 2005), with log-Bessel functions computed by a Debye expansion so it is stable in 1,024 dimensions.

---

## Setup

Requires Python 3.9+. Tested on macOS with Python 3.11.

```bash
git clone https://github.com/Mish926/gmm-semantic-cache.git
cd gmm-semantic-cache

python3 -m venv .venv
source .venv/bin/activate          # if conda is active, run `conda deactivate` first
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q                # 7 tests
```

`data/` and `*.npz` are git-ignored; the scripts below recreate them.

---

## Reproducing every number

**1. Data.** The vCache benchmarks on Hugging Face are 2–6 GB parquet files with embeddings stored as text. The prepare script reads only the columns it needs and saves a compact `.npz`.

```bash
python scripts/inspect_vcache.py                                   # schemas, no download
python scripts/prepare_vcache.py --emb emb_e5_large_v2 --name lmarena_e5
python scripts/prepare_vcache.py --name lmarena_gte
python scripts/prepare_vcache.py --repo vCache/SemBenchmarkSearchQueries --label-col id_set --name search_gte
```

**2. Check the vCache reimplementation against the authors' code.** The original repository is cloned into `~/.cache/vcache_original` at test time and never copied here (its licence forbids redistributing modified copies). Both implementations are driven with the same seed and must make identical serve/explore decisions.

```bash
python -m pip install statsmodels
python scripts/validate_vcache_port.py --synthetic
python scripts/validate_vcache_port.py --data data/processed/lmarena_e5.npz --n 3000
```

**3. Experiments.** One suite runs all phases (development selection, main comparison, λ sweep, paper reproduction, hierarchical model, fine sweeps), in parallel and resumable.

```bash
python scripts/run_online_suite.py --data data/processed/lmarena_e5.npz --seeds -1 1 2 --jobs 4
python scripts/run_online_suite.py --data data/processed/lmarena_gte.npz --seeds -1 1 2 --jobs 4 --phases dev main
python scripts/run_online_suite.py --data data/processed/search_gte.npz  --seeds -1 1 2 --jobs 4 --phases dev main
```

A single run: `python scripts/run_online.py --data data/processed/lmarena_e5.npz --method beta --param 0.02 --split test`.

**4. Figures and tables.**

```bash
python scripts/make_figures.py --data lmarena_e5 --paper
python scripts/make_figures.py --data lmarena_gte --paper
python scripts/make_figures.py --data search_gte --paper
python scripts/fit_vmf_em.py --data data/processed/lmarena_e5.npz --k 300 --lam 0.9
```

Figures go to `figures/report/`, tables to `results/report/`. On a laptop CPU a 51k-prompt run takes 20 seconds to 4 minutes; the full e5 suite takes a few hours.

---

## Project structure

```
gmm-semantic-cache/
├── src/semcache/
│   ├── online/
│   │   ├── simulator.py      # vCache's online protocol, exact blocked nearest-neighbour search
│   │   ├── policies.py       # static, vCache, vCache-global, cluster, pooled Beta, hierarchical Beta
│   │   ├── verified_math.py  # vCache's logistic threshold fit and exploration probability
│   │   └── mixture.py        # online DP-vMF clustering, random partition, batch vMF EM
│   ├── vcache_data.py        # benchmark loading, dev/test class split
│   ├── gmm.py, cache.py      # pre-filled-cache GMM and k-NN baselines (project history)
│   └── data.py, embed.py, metrics.py, plots.py
├── scripts/
│   ├── inspect_vcache.py, prepare_vcache.py, diagnose_lmarena.py
│   ├── validate_vcache_port.py   # side-by-side check against the authors' vCache
│   ├── run_online.py             # one method, one target, one stream order
│   ├── run_online_suite.py       # every experiment of the report
│   ├── make_figures.py, fit_vmf_em.py
│   └── run_vcache_prelim.py, run_prelim.py, download_data.sh   # preliminary experiments
├── tests/                    # simulator, EM, and the cluster → vCache reduction (7 tests)
├── docs/                     # proposal and final report (PDF + LaTeX source)
├── results/online/           # one JSON per run
├── results/report/           # tables used in the report
├── figures/report/           # figures used in the report
├── pyproject.toml
└── requirements.txt
```

---

## Design notes

**Why reimplement vCache instead of importing it.** We need to change only *where evidence is pooled* while keeping every other detail identical, and vCache's licence (CC BY-NC-ND) forbids distributing modified code. So we rewrote its decision rule from the paper and proved equivalence: on 3,000 real prompts at three targets our version makes exactly the same decisions as the original (0 mismatches). A unit test also checks that cluster pooling with one prompt per cluster reduces exactly to vCache.

**Why a dev/test split of classes.** Every tuned knob (λ, Beta band width, prior strength m) is chosen on 20% of the paraphrase classes and evaluated on the other 80%. This is what exposed finding 1: a choice can look safe on development classes and break the bound on unseen ones.

**Why a random-partition ablation.** If clustering by meaning mattered, learned clusters should beat random groups of the same sizes. They do not, so we credit the gain to pooling and not to the mixture model. We report this rather than claim more than the data support.

**Why several stream orders.** A cache's result depends on which paraphrase arrives first. We report the benchmark's own order plus two shuffles, as mean ± sd.

**Why exact nearest neighbours.** Approximate search would add its own errors and blur the comparison between policies.

---

## Limitations

- Two benchmarks from one source (vCache) and two embedding models.
- Correctness is class identity, which carries the benchmark's label noise (we found 350 prompt texts that appear in more than one class).
- The λ windows where clustering helps were found on test results; the λ chosen on development classes did not transfer.
- The Beta model's guarantee assumes correctness does not fall as similarity rises within a band. We verified this empirically, not formally.
- The pooled Beta model does not beat vCache at strict targets (δ ≤ 2%), unlike Surplus (Cui et al. 2026).

---

## Project history

The project began with a different design: a Gaussian mixture fit by EM on a cache **filled in advance**, serving an answer when the posterior over answers was confident. On LM-Arena, a simple 10-nearest-neighbour vote beat that model (77.2% vs 52.9% of queries served at 98% precision). We also found label noise in the benchmark, and saw that a pre-filled cache is too easy to separate decision rules. We kept those results (`scripts/run_vcache_prelim.py`, `results/*.json`, `figures/vcache_*.png`) and moved to vCache's online setting, where pooling evidence is a real question. The proposal in [`docs/`](docs/) describes the original plan.

---

## Team

Mishika Ahuja · Praavin Kumar · Svetya Koppisetty · Ved Mistry

*Course project for CS275P, Probabilistic Machine Learning, University of California, Irvine.*

---

## References

- F. Bang. GPTCache: An open-source semantic cache for LLM applications enabling faster answers and cost savings. NLP-OSS Workshop, 2023.
- L. G. Schroeder et al. vCache: Verified semantic prompt caching. ICLR, 2026. [arXiv:2502.03771](https://arxiv.org/abs/2502.03771)
- H. Cui, Q. Ma, Z. Tang. Semantic caches for LLM web services leave their error budget unspent. [arXiv:2611.02498](https://arxiv.org/abs/2611.02498), 2026.
- W. Gill et al. MeanCache: User-centric semantic caching for LLM web services. IEEE IPDPS, 2025.
- A. Noshad, Z. Zheng, Y. Wu. MVR-cache: Optimizing semantic caching via multi-vector retrieval and learned prompt segmentation. ICML, 2026. [arXiv:2605.24914](https://arxiv.org/abs/2605.24914)
- A. Banerjee, I. S. Dhillon, J. Ghosh, S. Sra. Clustering on the unit hypersphere using von Mises–Fisher distributions. JMLR 6:1345–1382, 2005.
- A. P. Dempster, N. M. Laird, D. B. Rubin. Maximum likelihood from incomplete data via the EM algorithm. JRSS-B 39(1), 1977.
- B. Kulis, M. I. Jordan. Revisiting k-means: New algorithms via Bayesian nonparametrics. ICML, 2012.
- J. Straub, T. Campbell, J. P. How, J. W. Fisher III. Small-variance nonparametric clustering on the hypersphere. CVPR, 2015.
- L. Wang et al. Text embeddings by weakly-supervised contrastive pre-training. [arXiv:2212.03533](https://arxiv.org/abs/2212.03533), 2022.
