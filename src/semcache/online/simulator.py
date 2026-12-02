"""The online caching protocol of vCache's benchmark, simulated exactly and fast.

Prompts arrive one at a time. The cache starts empty.
  * Empty cache: the LLM is called and the prompt is stored.
  * Otherwise the nearest cached prompt (cosine similarity) is found and the policy decides:
      hit  -> the cached answer is served; it is an error if its class differs.
      miss -> the LLM is called; the policy learns whether reusing the neighbour's answer
              would have been correct, and decides whether to store the new prompt.
Error rate = wrong answers served / all prompts; hit rate = answers served / all prompts.

Nearest neighbours are exact. For speed, prompts are processed in blocks: similarities to the
cache as it stood at the start of the block come from one matrix product, and prompts stored
during the block are checked individually, so the result equals one-at-a-time search.
"""
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class StreamResult:
    hit: np.ndarray            # (n,) bool, answer served from cache
    error: np.ndarray          # (n,) bool, served answer was wrong
    nn_sim: np.ndarray         # (n,) float32, similarity to nearest cached prompt (nan if empty)
    nn_correct: np.ndarray     # (n,) bool, reusing the nearest neighbour would be correct
    prior_same_class: np.ndarray  # (n,) int, earlier prompts in the stream with the same class
    entry_query: np.ndarray    # (cache_size,) dataset row of each cached prompt
    cache_size: int
    seconds: float

    def summary(self):
        n = len(self.hit)
        return {
            "n": int(n),
            "hit_rate": float(self.hit.mean()),
            "error_rate": float(self.error.mean()),
            "precision": float(1 - self.error.sum() / max(self.hit.sum(), 1)),
            "cache_size": int(self.cache_size),
            "seconds": round(self.seconds, 1),
        }


def simulate(X, labels, order, policy, block=256, progress=False):
    """Run one policy over the stream X[order]. X rows must be L2-normalised float32."""
    t0 = time.time()
    n = len(order)
    d = X.shape[1]
    store = np.empty((n, d), dtype=np.float32)
    store_labels = np.empty(n, dtype=labels.dtype)
    entry_query = np.empty(n, dtype=np.int64)
    size = 0

    hit = np.zeros(n, dtype=bool)
    error = np.zeros(n, dtype=bool)
    nn_sim = np.full(n, np.nan, dtype=np.float32)
    nn_correct = np.zeros(n, dtype=bool)

    seen = {}
    prior_same = np.empty(n, dtype=np.int64)
    for t, q in enumerate(order):
        c = labels[q]
        prior_same[t] = seen.get(c, 0)
        seen[c] = prior_same[t] + 1

    def insert(q):
        nonlocal size
        store[size] = X[q]
        store_labels[size] = labels[q]
        entry_query[size] = q
        policy.on_insert(size, X[q])
        size += 1

    for b0 in range(0, n, block):
        idx = order[b0:b0 + block]
        Q = X[idx]
        base = size
        if base:
            S = Q @ store[:base].T
            best_j = S.argmax(1)
            best_s = S[np.arange(len(idx)), best_j]
        for i, q in enumerate(idx):
            t = b0 + i
            if size == 0:
                insert(q)
                continue
            j, s = (int(best_j[i]), float(best_s[i])) if base else (-1, -np.inf)
            if size > base:  # prompts stored during this block
                s_new = store[base:size] @ Q[i]
                k = int(np.argmax(s_new))
                if s_new[k] > s:
                    j, s = base + k, float(s_new[k])
            correct = bool(store_labels[j] == labels[q])
            nn_sim[t] = s
            nn_correct[t] = correct
            if policy.decide(j, s):
                hit[t] = True
                error[t] = not correct
            else:
                policy.observe(j, s, correct)
                if policy.insert_on_miss(correct):
                    insert(q)
        if progress and (b0 // block) % 40 == 0:
            print(f"    {min(b0 + block, n):,}/{n:,}  hit {hit[:b0 + block].mean():.3f}  "
                  f"err {error[:b0 + block].mean():.4f}  cache {size:,}  ({time.time() - t0:.0f}s)",
                  flush=True)

    return StreamResult(hit, error, nn_sim, nn_correct, prior_same, entry_query[:size].copy(),
                        size, time.time() - t0)
