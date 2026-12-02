"""The verified decision rule of vCache (Schroeder et al., ICLR 2026), reimplemented.

Written from the paper's description and checked for identical decisions against the
authors' released code by scripts/validate_vcache_port.py (their code is not copied here;
its licence does not allow redistributing modified copies).

Model. For a cached prompt, the probability that reusing its answer is correct when a new
prompt has similarity s is sigmoid(gamma * (s - t)). (t, gamma) are fit by maximum
likelihood logistic regression on past (similarity, correct) observations; Var(t) comes from
the delta method (or an empirical table when the data are perfectly separable).

Decision. Given a target error rate delta, the rule computes the smallest exploration
probability tau such that serving the cached answer with probability 1 - tau keeps the
probability of an error at or below delta, using an upper confidence bound on t.
"""
import warnings

import numpy as np
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

MIN_OBSERVATIONS = 6
EPSILON_GRID = np.linspace(1e-6, 1 - 1e-6, 50)
_Z = norm.ppf(1 - EPSILON_GRID)

# Empirical Var(t) used when observations are perfectly separable, keyed by the number of
# observations (values published with vCache's reference implementation).
SEPARABLE_VARIANCE = {
    6: 0.035445, 7: 0.028285, 8: 0.026436, 9: 0.021349, 10: 0.019371, 11: 0.012615,
    12: 0.011433, 13: 0.010228, 14: 0.009963, 15: 0.009253, 16: 0.011674, 17: 0.013015,
    18: 0.010897, 19: 0.011841, 20: 0.013081, 21: 0.010585, 22: 0.014255, 23: 0.012058,
    24: 0.013002, 25: 0.011715, 26: 0.00839, 27: 0.008839, 28: 0.010628, 29: 0.009899,
    30: 0.008033, 31: 0.00457, 32: 0.007335, 33: 0.008932, 34: 0.00729, 35: 0.007445,
    36: 0.00761, 37: 0.011423, 38: 0.011233, 39: 0.006783, 40: 0.005233, 41: 0.00872,
    42: 0.010005, 43: 0.01199, 44: 0.00977, 45: 0.01891, 46: 0.01513, 47: 0.02109,
    48: 0.01531,
}
_MAX_SEP_KEY = max(SEPARABLE_VARIANCE)

# Every new pool of observations starts with these two pseudo-observations.
SEED_OBSERVATIONS = [(0.0, 0), (1.0, 1)]


def fit_threshold(sims, labels, weights=None):
    """Fit the logistic threshold model.

    sims, labels: arrays of observed similarities (rounded to 3 decimals) and 0/1 outcomes.
    weights: optional counts, for aggregated observations (identical likelihood).
    Returns (t_hat, gamma, var_t) or None if the fit fails (then the caller explores).
    """
    sims = np.asarray(sims, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_obs = int(weights.sum()) if weights is not None else len(sims)
    X = np.column_stack([np.ones(len(sims)), sims])
    model = LogisticRegression(penalty=None, solver="lbfgs", tol=1e-8, max_iter=1000,
                               fit_intercept=False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # sklearn >= 1.8 warns that penalty=None is deprecated
            model.fit(X, labels, sample_weight=weights)
        intercept, gamma = model.coef_[0]
        gamma = max(gamma, 1e-6)
        t_hat = float(np.clip(-intercept / gamma, 0.0, 1.0))
        separable = sims[labels == 1].min() > sims[labels == 0].max()
        if separable:
            var_t = SEPARABLE_VARIANCE.get(n_obs, SEPARABLE_VARIANCE[_MAX_SEP_KEY])
        else:
            p = model.predict_proba(X)[:, 1]
            w = p * (1 - p) if weights is None else weights * p * (1 - p)
            hessian = X.T @ (w[:, None] * X)
            cov = np.linalg.inv(hessian)
            grad = np.array([-1.0 / gamma, intercept / gamma ** 2])
            var_t = max(0.0, float(grad @ cov @ grad))
        return round(t_hat, 3), round(gamma, 3), var_t
    except Exception:
        return None


def exploration_probability(s, t_hat, gamma, var_t, delta):
    """tau: probability of exploring (calling the LLM) for a prompt at similarity s."""
    t_primes = np.clip(t_hat + _Z * np.sqrt(var_t), 0.0, 1.0)
    likelihood = expit(gamma * (s - t_primes))
    alpha_lower = (1 - EPSILON_GRID) * likelihood
    with np.errstate(divide="ignore"):
        taus = 1 - delta / (1 - alpha_lower)
    return round(float(np.min(taus)), 5)
