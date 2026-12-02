"""Check that our reimplementation of vCache's verified rule makes the same decisions as the
authors' original code.

The original repository is cloned (read-only, never copied into this project) and its
decision algorithm is driven side by side with ours over a stream of prompts. Both use the
same random seed, so every serve/explore decision must match exactly. Heavy optional
dependencies of the vCache package (LLM clients, vector databases) are replaced by empty
stand-ins because the decision algorithm does not use them.

Usage:
    python -m pip install statsmodels
    python scripts/validate_vcache_port.py --data data/processed/lmarena_e5.npz --n 3000
    python scripts/validate_vcache_port.py --synthetic           # no data needed
"""
import argparse
import importlib.abc
import importlib.machinery
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

REPO = "https://github.com/vcache-project/vCache.git"


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        stub = type(name, (object,), {"__init__": lambda self, *a, **k: None})
        setattr(self, name, stub)
        return stub


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Provide empty modules for packages vCache imports but the decision rule never uses."""
    STUBBED = ("langchain", "langchain_community", "langchain_openai", "langchain_anthropic",
               "langchain_huggingface", "langchain_google_genai", "openai", "anthropic",
               "faiss", "hnswlib", "chromadb", "sentence_transformers", "accelerate", "vllm",
               "torch", "transformers", "psutil", "pynvml", "datasets", "google")

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.STUBBED:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = _StubModule(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass


def load_original(vcache_dir):
    vcache_dir = Path(vcache_dir)
    if not (vcache_dir / "vcache").exists():
        print(f"cloning {REPO} into {vcache_dir} ...")
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(vcache_dir)], check=True)
    sys.meta_path.insert(0, _StubFinder())
    sys.path.insert(0, str(vcache_dir))
    from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import EmbeddingMetadataObj
    from vcache.vcache_policy.strategies.verified import _Action, _Algorithm
    from vcache.vcache_policy.strategies import benchmark_verified_global as glob
    return _Algorithm, _Action, EmbeddingMetadataObj, glob._Algorithm, glob._Action


class SideBySide:
    """Runs one of our policies and the original algorithm on identical inputs."""

    def __init__(self, ours, original_cls, action_cls, meta_cls, delta, seed, is_global=False):
        self.is_global = is_global
        self.ours = ours
        self.orig = original_cls(delta=delta)
        self.Action = action_cls
        self.Meta = meta_cls
        self.meta = []
        self.decisions = 0
        self.mismatches = 0
        self.seed = seed

    def on_insert(self, entry, x):
        self.ours.on_insert(entry, x)
        self.meta.append(self.Meta(embedding_id=entry, response=""))

    def decide(self, entry, s):
        state = self.ours.rng.getstate()
        mine = self.ours.decide(entry, s)
        after = self.ours.rng.getstate()
        random.setstate(state)                     # the original draws from global `random`
        theirs = self.orig.select_action(similarity_score=s, metadata=self.meta[entry])
        theirs = theirs == self.Action.EXPLOIT
        if random.getstate() != after:             # both must consume the same random numbers
            self.mismatches += 1
        self.decisions += 1
        if mine != theirs:
            self.mismatches += 1
        return mine

    def observe(self, entry, s, correct):
        self.ours.observe(entry, s, correct)
        update = self.orig.update_metadata if self.is_global else self.orig.add_observation_to_metadata
        update(similarity_score=s, is_correct=correct, metadata=self.meta[entry])

    def insert_on_miss(self, correct):
        return self.ours.insert_on_miss(correct)


def synthetic(n=3000, d=64, classes=300, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(classes, d))
    y = rng.integers(0, classes, n)
    X = centers[y] + 0.35 * rng.normal(size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float32), y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--deltas", type=float, nargs="+", default=[0.01, 0.03, 0.07])
    p.add_argument("--vcache-dir", default=str(Path.home() / ".cache" / "vcache_original"))
    args = p.parse_args()

    from semcache.online.policies import VerifiedGlobal, VerifiedLocal
    from semcache.online.simulator import simulate
    from semcache.vcache_data import load_prepared
    from semcache.embed import l2_normalize

    Algorithm, Action, Meta, GAlgorithm, GAction = load_original(args.vcache_dir)

    if args.synthetic or args.data is None:
        X, y = synthetic(args.n)
    else:
        X, y, _ = load_prepared(args.data)
        X = l2_normalize(X[:args.n]).astype(np.float32)
        y = y[:args.n]
    order = np.arange(len(y))

    ok = True
    print("vCache local (per-prompt thresholds): decisions must match exactly")
    for delta in args.deltas:
        both = SideBySide(VerifiedLocal(delta, seed=123), Algorithm, Action, Meta, delta, 123)
        s = simulate(X, y, order, both).summary()
        print(f"  delta {delta}: {both.decisions:,} decisions, {both.mismatches} mismatches  |  "
              f"hit rate {s['hit_rate']:.3f}  error rate {s['error_rate']:.4f}")
        ok &= both.mismatches == 0
    print("vCache global (one threshold): we fit on aggregated counts when the MLE is unique,")
    print("so a rare decision can differ through optimizer round-off; expect well under 0.5%")
    for delta in args.deltas:
        both = SideBySide(VerifiedGlobal(delta, seed=123), GAlgorithm, GAction, Meta, delta, 123,
                          is_global=True)
        s = simulate(X, y, order, both).summary()
        rate = both.mismatches / max(both.decisions, 1)
        print(f"  delta {delta}: {both.decisions:,} decisions, {both.mismatches} mismatches "
              f"({rate:.2%})  |  hit rate {s['hit_rate']:.3f}  error rate {s['error_rate']:.4f}")
        ok &= rate < 0.005
    print("\nRESULT:", "PASS" if ok else "MISMATCH - do not trust the port")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
