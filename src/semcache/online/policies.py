"""Cache decision policies for the online protocol.

Every policy answers three questions for the simulator:
  decide(entry, s)          serve the cached answer of `entry` at similarity s?  (True = hit)
  observe(entry, s, ok)     after a miss: would reusing `entry`'s answer have been correct?
  insert_on_miss(ok)        after a miss: store the new prompt in the cache?
and is told about every cached prompt through on_insert(entry, x).

Policies
  StaticThreshold    GPTCache-style fixed cosine threshold.
  VerifiedLocal      vCache: one threshold model per cached prompt.
  VerifiedGlobal     vCache-global: one threshold model shared by all prompts.
  VerifiedCluster    Ours: one threshold model per cluster of a vMF mixture over the cache.
  BetaCluster        Ours: Beta-Bernoulli model of correctness per cluster and similarity band.
"""
import random

import numpy as np
from scipy.stats import beta as beta_dist

from .verified_math import (MIN_OBSERVATIONS, SEED_OBSERVATIONS, exploration_probability,
                            fit_threshold)

N_SIM_BINS = 1001  # similarities are rounded to 3 decimals


def _sim_bin(s):
    return int(round(min(max(s, 0.0), 1.0) * 1000))


class StaticThreshold:
    name = "static"

    def __init__(self, threshold):
        self.threshold = threshold

    def on_insert(self, entry, x):
        pass

    def decide(self, entry, s):
        return s >= self.threshold

    def observe(self, entry, s, correct):
        pass

    def insert_on_miss(self, correct):
        return True  # as in vCache's static baseline: every miss is cached


class _VerifiedBase:
    """Shared randomized exploit/explore step of the verified rule."""

    def __init__(self, delta, seed=0):
        self.delta = delta
        self.rng = random.Random(seed)

    def _decide_from_fit(self, s, fit):
        if fit is None:
            return False
        t_hat, gamma, var_t = fit
        tau = exploration_probability(round(s, 3), t_hat, gamma, var_t, self.delta)
        return not (self.rng.uniform(0, 1) <= tau)

    def insert_on_miss(self, correct):
        return not correct  # only store prompts whose neighbour's answer was wrong


class VerifiedLocal(_VerifiedBase):
    """vCache: observations and threshold model per cached prompt."""
    name = "vcache_local"

    def __init__(self, delta, seed=0):
        super().__init__(delta, seed)
        self.obs = []        # entry -> list of (sim, label)
        self.fit_cache = []  # entry -> (n_obs_when_fit, fit)

    def on_insert(self, entry, x):
        self.obs.append(list(SEED_OBSERVATIONS))
        self.fit_cache.append((-1, None))

    def decide(self, entry, s):
        obs = self.obs[entry]
        if len(obs) < MIN_OBSERVATIONS:
            return False
        n_fit, fit = self.fit_cache[entry]
        if n_fit != len(obs):
            arr = np.array(obs)
            fit = fit_threshold(arr[:, 0], arr[:, 1].astype(int))
            self.fit_cache[entry] = (len(obs), fit)
        return self._decide_from_fit(s, fit)

    def observe(self, entry, s, correct):
        self.obs[entry].append((round(s, 3), int(correct)))


class _PooledCounts:
    """Observations of one pool, kept both in arrival order and as counts per similarity bin.

    When correct and wrong observations overlap, the logistic MLE is unique and is fit on the
    counts (same likelihood, bounded cost). When they are perfectly separable the MLE does not
    exist and the optimizer's stopping point depends on the data layout, so we then fit on the
    observations in arrival order, exactly as vCache does.
    """

    def __init__(self):
        self.pos = np.zeros(N_SIM_BINS, dtype=np.int64)
        self.neg = np.zeros(N_SIM_BINS, dtype=np.int64)
        self.sims, self.labels = [], []
        self.version = 0
        for s, y in SEED_OBSERVATIONS:
            self.add(s, y)
        self.fit_version = -1
        self.fit = None

    @property
    def n(self):
        return len(self.sims)

    def add(self, s, y):
        (self.pos if y else self.neg)[_sim_bin(s)] += 1
        self.sims.append(s)
        self.labels.append(y)
        self.version += 1

    def current_fit(self):
        if self.fit_version != self.version:
            ip, ineg = np.nonzero(self.pos)[0], np.nonzero(self.neg)[0]
            separable = len(ip) and len(ineg) and ip.min() > ineg.max()
            if separable:
                self.fit = fit_threshold(np.array(self.sims), np.array(self.labels))
            else:
                sims = np.concatenate([ip, ineg]) / 1000.0
                labels = np.concatenate([np.ones(len(ip), int), np.zeros(len(ineg), int)])
                weights = np.concatenate([self.pos[ip], self.neg[ineg]]).astype(float)
                self.fit = fit_threshold(sims, labels, weights=weights)
            self.fit_version = self.version
        return self.fit


class VerifiedGlobal(_VerifiedBase):
    """vCache-global: one pool of observations for the whole cache."""
    name = "vcache_global"

    def __init__(self, delta, seed=0):
        super().__init__(delta, seed)
        self.pool = _PooledCounts()

    def on_insert(self, entry, x):
        pass

    def decide(self, entry, s):
        if self.pool.n < MIN_OBSERVATIONS:
            return False
        return self._decide_from_fit(s, self.pool.current_fit())

    def observe(self, entry, s, correct):
        self.pool.add(round(s, 3), int(correct))


class VerifiedCluster(_VerifiedBase):
    """Ours: the verified rule with observations pooled within mixture clusters.

    Each cached prompt belongs to the cluster the online vMF mixture assigned it to when it
    was inserted; an observation about a prompt's neighbour goes to that neighbour's cluster.
    """
    name = "cluster_verified"

    def __init__(self, delta, clusterer, seed=0):
        super().__init__(delta, seed)
        self.clusterer = clusterer
        self.cluster_of = []
        self.pools = {}

    def on_insert(self, entry, x):
        k = self.clusterer.add(x)
        self.cluster_of.append(k)
        if k not in self.pools:
            self.pools[k] = _PooledCounts()

    def decide(self, entry, s):
        pool = self.pools[self.cluster_of[entry]]
        if pool.n < MIN_OBSERVATIONS:
            return False
        return self._decide_from_fit(s, pool.current_fit())

    def observe(self, entry, s, correct):
        self.pools[self.cluster_of[entry]].add(round(s, 3), int(correct))


class BetaCluster(VerifiedCluster):
    """Ours: conjugate Beta-Bernoulli model of correctness per cluster and similarity band.

    For a prompt at similarity s whose neighbour is in cluster k, the success probability of
    reusing the answer, rho, gets a Beta(a0 + c, b0 + w) posterior, where c and w count correct
    and wrong past reuses in cluster k at similarities in [s - band, s]. Using only
    observations at or below s is conservative if correctness rises with similarity. With
    rho_L the gamma-quantile of the posterior, the cache serves with probability
    min(1, eps / (1 - rho_L)), so that P(serve and wrong) <= eps under the posterior bound.
    Like vCache, it never serves before it has MIN_OBSERVATIONS relevant observations.
    """
    name = "cluster_beta"

    def __init__(self, epsilon, clusterer, band=0.05, a0=1.0, b0=1.0, quantile=0.05, seed=0):
        super().__init__(epsilon, clusterer, seed)
        self.band_bins = int(round(band * 1000))
        self.a0, self.b0, self.quantile = a0, b0, quantile

    def decide(self, entry, s):
        pool = self.pools[self.cluster_of[entry]]
        hi = _sim_bin(s)
        lo = max(0, hi - self.band_bins)
        correct = pool.pos[lo:hi + 1].sum() - (hi == N_SIM_BINS - 1)  # drop the seed (1.0, 1)
        wrong = pool.neg[lo:hi + 1].sum() - (lo == 0)                   # drop the seed (0.0, 0)
        if correct + wrong < MIN_OBSERVATIONS:
            return False
        rho_lower = beta_dist.ppf(self.quantile, self.a0 + correct, self.b0 + wrong)
        serve_prob = min(1.0, self.delta / max(1.0 - rho_lower, 1e-12))
        return self.rng.uniform(0, 1) < serve_prob


class HierBeta(VerifiedCluster):
    """Ours: hierarchical (empirical-Bayes) Beta-Bernoulli model of answer reuse.

    Level 1 (pool): for the pool k of the neighbour (a vMF cluster, or the whole cache when
    lam < -1 makes one cluster), the rate of correct reuse at similarities in [s - band, s] is
    p_k = (c_k + 1) / (n_k + 2).
    Level 2 (prompt): the neighbour's own success rate rho ~ Beta(m p_k, m (1 - p_k)), updated
    with its own past observations at similarities <= s (conservative if correctness rises
    with similarity): rho | data ~ Beta(m p_k + c_e, m (1 - p_k) + w_e).
    The cache serves with probability min(1, eps / (1 - rho_L)), rho_L the gamma-quantile.
    m sets how strongly a prompt borrows from its pool: m -> 0 trusts only the prompt's own
    record (like vCache), m -> infinity only the pool (like BetaCluster).
    """
    name = "hier_beta"

    def __init__(self, epsilon, clusterer, m=4.0, band=0.02, quantile=0.05, seed=0):
        super().__init__(epsilon, clusterer, seed)
        self.m, self.quantile = m, quantile
        self.band_bins = int(round(band * 1000))
        self.entry_bins, self.entry_labels = [], []

    def on_insert(self, entry, x):
        super().on_insert(entry, x)
        self.entry_bins.append([])
        self.entry_labels.append([])

    def observe(self, entry, s, correct):
        super().observe(entry, s, correct)
        self.entry_bins[entry].append(_sim_bin(s))
        self.entry_labels[entry].append(int(correct))

    def decide(self, entry, s):
        pool = self.pools[self.cluster_of[entry]]
        hi = _sim_bin(s)
        lo = max(0, hi - self.band_bins)
        c_k = pool.pos[lo:hi + 1].sum() - (hi == N_SIM_BINS - 1)
        w_k = pool.neg[lo:hi + 1].sum() - (lo == 0)
        bins = self.entry_bins[entry]
        if bins:
            b = np.asarray(bins)
            y = np.asarray(self.entry_labels[entry])[b <= hi]
            c_e, w_e = int(y.sum()), int(len(y) - y.sum())
        else:
            c_e = w_e = 0
        if c_k + w_k + c_e + w_e < MIN_OBSERVATIONS:
            return False
        p_k = (c_k + 1.0) / (c_k + w_k + 2.0)
        rho_lower = beta_dist.ppf(self.quantile, self.m * p_k + c_e, self.m * (1 - p_k) + w_e)
        serve_prob = min(1.0, self.delta / max(1.0 - rho_lower, 1e-12))
        return self.rng.uniform(0, 1) < serve_prob
