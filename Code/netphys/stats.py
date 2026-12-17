"""Univariate statistics (Table 1 and Supplementary Fig. S2).

config.TEST_CONVENTION selects "scipy" (default; scipy.stats defaults, as in
the manuscript) or "R". With "R" the helpers follow R's wilcox.test:
  * Wilcoxon signed-rank and rank-sum tests are exact when n < 50 and there are
    no ties (or zero differences); otherwise a normal approximation with
    continuity correction is used;
  * quartiles use R's default (type 7), i.e. numpy's "linear" method.
"""
import numpy as np
from scipy import stats

import config as C


def quartiles(x):
    return np.percentile(np.asarray(x, float), [25, 50, 75], method="linear")


def wilcoxon_signed_rank(x, y):
    """Two-sided paired Wilcoxon signed-rank test (convention: config.TEST_CONVENTION)."""
    if C.TEST_CONVENTION == "scipy":
        return float(stats.wilcoxon(np.asarray(x, float), np.asarray(y, float)).pvalue)
    d = np.asarray(y, float) - np.asarray(x, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    ties = len(np.unique(np.abs(d))) < n
    zeros = len(d) < len(x)
    if n < 50 and not ties and not zeros:
        return float(stats.wilcoxon(d, method="exact").pvalue)
    # normal approximation with continuity correction (R: correct = TRUE)
    r = stats.rankdata(np.abs(d))
    V = r[d > 0].sum()
    mu = n * (n + 1) / 4
    _, counts = np.unique(r, return_counts=True)
    sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24 - (counts ** 3 - counts).sum() / 48)
    z = V - mu
    z = (z - np.sign(z) * 0.5) / sigma
    return float(min(1.0, 2 * stats.norm.sf(abs(z))))


def wilcoxon_rank_sum(x, y):
    """Two-sided Wilcoxon rank-sum (Mann-Whitney U) test (convention: config.TEST_CONVENTION)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if C.TEST_CONVENTION == "scipy":
        return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
    ties = len(np.unique(np.concatenate([x, y]))) < len(x) + len(y)
    if len(x) < 50 and len(y) < 50 and not ties:
        return float(stats.mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue)
    return float(stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic",
                                    use_continuity=True).pvalue)


def bonferroni(p, k):
    return min(1.0, p * k)


# --------------------------------------------------------------------------
# Group x time interaction (last column of Table 1)
# --------------------------------------------------------------------------
def _interaction_F(Y, groups):
    """F statistic of the group x time interaction in a split-plot ANOVA.
    Y: subjects x times; groups: array of group labels per subject."""
    Y = np.asarray(Y, float)
    labels = np.unique(groups)
    subj_mean = Y.mean(axis=1, keepdims=True)
    time_mean = Y.mean(axis=0)
    grand = Y.mean()
    N, T = Y.shape
    ss_time = N * ((time_mean - grand) ** 2).sum()
    ss_cells = 0.0
    ss_err = 0.0
    for g in labels:
        Yg = Y[groups == g]
        cell = Yg.mean(axis=0)
        ss_cells += len(Yg) * ((cell - Yg.mean()) ** 2).sum()
        ss_err += ((Yg - Yg.mean(axis=1, keepdims=True) - cell + Yg.mean()) ** 2).sum()
    ss_gt = ss_cells - ss_time
    df_gt = (len(labels) - 1) * (T - 1)
    df_err = (N - len(labels)) * (T - 1)
    return (ss_gt / df_gt) / (ss_err / df_err)


def interaction_permutation_test(Y, groups, n_perm, rng):
    """Permutation p-value for the group x time interaction.

    Group labels are permuted among subjects (each subject keeps its three
    measurements). The test makes no assumption of normality.
    """
    groups = np.asarray(groups)
    F0 = _interaction_F(Y, groups)
    count = 1
    for _ in range(n_perm - 1):
        count += _interaction_F(Y, rng.permutation(groups)) >= F0 - 1e-12
    return F0, count / n_perm
