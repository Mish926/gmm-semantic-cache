"""von Mises-Fisher mixtures on the unit sphere.

OnlineDPVMF   Sequential clustering of cached prompts as they are inserted: the small-variance
              (kappa -> infinity) limit of a Dirichlet-process mixture of vMF distributions,
              i.e. DP-vMF-means (Straub et al., 2015) run online. A prompt joins the cluster
              with the closest mean direction if its cosine similarity is at least `lam`;
              otherwise it opens a new cluster. Mean directions are updated incrementally
              from the clusters' sufficient statistics (sum of member embeddings).

RandomPartition  Ablation: same interface, but prompts are assigned to clusters at random.

batch_vmf_em  Soft EM for a K-component vMF mixture with per-component concentrations
              (Banerjee et al., 2005), returning the log-likelihood after every iteration.
"""
import numpy as np
from scipy.special import logsumexp


class OnlineDPVMF:
    def __init__(self, lam=0.9, dim=None, capacity=4096):
        self.lam = lam
        self.n_clusters = 0
        self._sums = None if dim is None else np.zeros((capacity, dim), dtype=np.float64)
        self._means = None if dim is None else np.zeros((capacity, dim), dtype=np.float32)
        self.sizes = np.zeros(capacity, dtype=np.int64)

    def _grow(self, dim):
        if self._sums is None:
            cap = len(self.sizes)
            self._sums = np.zeros((cap, dim), dtype=np.float64)
            self._means = np.zeros((cap, dim), dtype=np.float32)
        elif self.n_clusters == len(self.sizes):
            cap = 2 * len(self.sizes)
            self._sums = np.vstack([self._sums, np.zeros_like(self._sums)])
            self._means = np.vstack([self._means, np.zeros_like(self._means)])
            self.sizes = np.concatenate([self.sizes, np.zeros(cap - len(self.sizes), dtype=np.int64)])

    def add(self, x):
        """Assign a newly cached embedding (unit vector) to a cluster; return the cluster id."""
        self._grow(len(x))
        k = -1
        if self.n_clusters:
            cos = self._means[:self.n_clusters] @ x
            j = int(np.argmax(cos))
            if cos[j] >= self.lam:
                k = j
        if k < 0:
            k = self.n_clusters
            self.n_clusters += 1
        self._sums[k] += x
        self.sizes[k] += 1
        norm = np.linalg.norm(self._sums[k])
        self._means[k] = self._sums[k] / max(norm, 1e-12)
        return k

    @property
    def means(self):
        return self._means[:self.n_clusters]


class RandomPartition:
    """Ablation: assign each cached prompt to one of n_clusters clusters uniformly at random."""

    def __init__(self, n_clusters, seed=0):
        self.n_target = n_clusters
        self.rng = np.random.default_rng(seed)
        self.sizes = np.zeros(n_clusters, dtype=np.int64)

    def add(self, x):
        k = int(self.rng.integers(self.n_target))
        self.sizes[k] += 1
        return k

    @property
    def n_clusters(self):
        return int((self.sizes > 0).sum())


# ---------------------------------------------------------------- batch soft EM

def log_bessel_iv(v, x):
    """log I_v(x) via the uniform asymptotic (Debye) expansion; accurate for large v."""
    z = x / v
    root = np.sqrt(1 + z * z)
    eta = root + np.log(z / (1 + root))
    return -0.5 * np.log(2 * np.pi * v) + v * eta - 0.5 * np.log(root)


def vmf_log_normalizer(kappa, dim):
    """log C_d(kappa) for the vMF density C_d(kappa) exp(kappa mu^T x)."""
    v = dim / 2 - 1
    return v * np.log(kappa) - (dim / 2) * np.log(2 * np.pi) - log_bessel_iv(v, kappa)


def batch_vmf_em(X, K, n_iter=30, seed=0, init_means=None, max_kappa=1e5, batch=8192):
    """Soft EM for a mixture of K vMF distributions on unit-norm rows of X.

    Returns dict(means, kappas, weights, loglik_history, resp_argmax).
    The M-step uses the Banerjee et al. (2005) approximation for kappa.
    """
    rng = np.random.default_rng(seed)
    N, d = X.shape
    X = X.astype(np.float32)
    if init_means is None:
        means = X[rng.choice(N, K, replace=False)].astype(np.float64)
    else:
        means = np.asarray(init_means, dtype=np.float64)[:K]
    kappas = np.full(K, 50.0)
    weights = np.full(K, 1.0 / K)
    history = []
    for _ in range(n_iter):
        # E-step, in batches to bound memory
        sum_r = np.zeros(K)
        sum_rx = np.zeros((K, d))
        total = 0.0
        log_c = vmf_log_normalizer(kappas, d)
        for i in range(0, N, batch):
            Xb = X[i:i + batch]
            lj = np.log(weights) + log_c + (Xb @ means.T.astype(np.float32)) * kappas
            lse = logsumexp(lj, axis=1)
            total += lse.sum()
            R = np.exp(lj - lse[:, None])
            sum_r += R.sum(0)
            sum_rx += R.T @ Xb
        history.append(total / N)
        # M-step
        sum_r = np.maximum(sum_r, 1e-10)
        weights = sum_r / N
        norms = np.linalg.norm(sum_rx, axis=1)
        means = sum_rx / np.maximum(norms, 1e-12)[:, None]
        rbar = np.clip(norms / sum_r, 1e-6, 1 - 1e-6)
        kappas = np.clip(rbar * (d - rbar ** 2) / (1 - rbar ** 2), 1e-3, max_kappa)
    assign = np.concatenate([np.argmax(X[i:i + batch] @ means.T.astype(np.float32) * kappas
                                       + np.log(weights) + vmf_log_normalizer(kappas, d), axis=1)
                             for i in range(0, N, batch)])
    return dict(means=means, kappas=kappas, weights=weights,
                loglik_history=history, resp_argmax=assign)
