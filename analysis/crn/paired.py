import numpy as np
from scipy.stats import rankdata

def exact_pratt_p(difference):
    """Exact sign-permutation distribution via integer rank-sum dynamic programming."""
    d = np.asarray(difference, dtype=float)
    if not np.isfinite(d).all() or len(d) > 50:
        raise ValueError("This exact endpoint test supports at most 50 finite pairs")
    # Pratt ranks include zeros, whose signs have no effect. Average ranks are half-integers.
    ranks = np.rint(2 * rankdata(abs(d))).astype(int)
    nonzero = ranks[d != 0]
    if not len(nonzero):
        return 1.
    distribution = np.zeros(int(nonzero.sum()) + 1, dtype=np.int64)
    distribution[0] = 1
    for rank in nonzero:
        distribution[rank:] += distribution[:-rank].copy()
    positive = int(ranks[d > 0].sum())
    tail = min(positive, int(nonzero.sum()) - positive)
    return min(1., 2 * int(distribution[:tail+1].sum()) / 2**len(nonzero))
def holm(pvalues):
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted.tolist()
