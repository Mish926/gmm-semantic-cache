import numpy as np

from semcache.online.mixture import OnlineDPVMF, batch_vmf_em
from semcache.online.policies import StaticThreshold, VerifiedCluster, VerifiedLocal
from semcache.online.simulator import simulate


def stream(n=1500, d=32, classes=150, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(classes, d))
    y = rng.integers(0, classes, n)
    X = centers[y] + noise * rng.normal(size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float32), y


class Recorder(StaticThreshold):
    def __init__(self, t):
        super().__init__(t)
        self.calls = []

    def decide(self, entry, s):
        self.calls.append((entry, round(s, 5)))
        return super().decide(entry, s)


def test_blocked_search_equals_one_at_a_time():
    X, y = stream()
    order = np.arange(len(y))
    a, b = Recorder(0.9), Recorder(0.9)
    simulate(X, y, order, a, block=256)
    simulate(X, y, order, b, block=1)
    assert [e for e, _ in a.calls] == [e for e, _ in b.calls]          # same neighbour
    assert np.allclose([s for _, s in a.calls], [s for _, s in b.calls], atol=1e-4)


def test_singleton_clusters_reduce_to_vcache_local():
    # lambda > 1 puts every cached prompt in its own cluster: pooling = per-prompt
    X, y = stream()
    order = np.arange(len(y))
    local = simulate(X, y, order, VerifiedLocal(0.03, seed=7))
    clus = simulate(X, y, order, VerifiedCluster(0.03, OnlineDPVMF(1.01), seed=7))
    assert np.array_equal(local.hit, clus.hit) and np.array_equal(local.error, clus.error)


def test_online_dpvmf_groups_by_similarity():
    X, y = stream(n=600, classes=10, noise=0.2)
    m = OnlineDPVMF(0.8)
    assign = np.array([m.add(x) for x in X])
    purity = sum(np.bincount(y[assign == k]).max() for k in np.unique(assign)) / len(y)
    assert purity > 0.95 and m.n_clusters < 60


def test_batch_vmf_em_objective_increases():
    X, _ = stream(n=1500, d=32, classes=20, noise=0.3)
    hist = np.array(batch_vmf_em(X, 20, n_iter=15, seed=0)["loglik_history"])
    assert hist[-1] > hist[0]
    assert np.diff(hist).min() > -1e-3 * abs(hist).max()
