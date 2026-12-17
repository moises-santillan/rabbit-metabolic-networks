"""Construction of multilayer similarity networks and network metrics.

Methods of the manuscript:
  * each variable is expressed as a fold change relative to the animal's own
    day-0 value;
  * optionally, each animal is augmented with N_REPLICATES virtual replicates
    drawn uniformly in [0.95 x, 1.05 x] (before normalisation to baseline);
  * in each layer (one per variable) two records are linked if
    |x_i - x_j| <= gamma * SD;
  * metrics: number of links, Jaccard index between layers, von Neumann entropy.
"""
import itertools

import numpy as np
import pandas as pd

import config as C
from netphys import data as D


# --------------------------------------------------------------------------
# Records (nodes) and fold changes
# --------------------------------------------------------------------------
def make_records(df, ids, augment, rng=None):
    """Raw values of the nodes, per time point.

    Returns {time: DataFrame (records x variables)}. Without augmentation each
    animal is one record; with augmentation each animal gives 1 + N_REPLICATES
    records (the measured one and the virtual replicates). Replicates are drawn
    independently for every animal, variable and time point.
    """
    out = {}
    for t in C.TIMES:
        X = D.values(df, t).loc[ids]
        if not augment:
            X.index = [f"{i}" for i in X.index]
            out[t] = X
            continue
        blocks = []
        for k in range(C.N_REPLICATES + 1):
            if k == 0:
                Xk = X.copy()
            else:
                noise = rng.uniform(1 - C.AUGMENT_AMPLITUDE, 1 + C.AUGMENT_AMPLITUDE, size=X.shape)
                Xk = X * noise
            Xk.index = [f"{i}#{k}" for i in X.index]
            blocks.append(Xk)
        R = pd.concat(blocks)
        # order records animal by animal: 32#0, 32#1, ..., 37#0, ...
        order = [f"{i}#{k}" for i in X.index for k in range(C.N_REPLICATES + 1)]
        out[t] = R.loc[order]
    return out


def fold_changes(records):
    """{time: records x variables} of fold changes delta_t / delta_0 for t = 30d, 60d."""
    return {t: records[t] / records["0d"].to_numpy() for t in C.POST_TIMES}


def fold_by_group(records, ids_by_group):
    """Split per-time record tables into groups of animals and convert to fold changes.
    Returns {group: {time: fold-change table}}."""
    out = {}
    for g, ids in ids_by_group.items():
        wanted = {str(i) for i in ids}
        keep = {t: R[[r.split("#")[0] in wanted for r in R.index]] for t, R in records.items()}
        out[g] = fold_changes(keep)
    return out


def standardize(F):
    """Variance-equalization null model: z-score each variable within the group."""
    return (F - F.mean()) / F.std(ddof=C.SD_DDOF)


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------
def threshold_sd(F_by_group, time):
    """SD per variable used in the link rule (see config.SD_SCOPE)."""
    if C.SD_SCOPE == "pooled":
        pooled = pd.concat([F_by_group[g][time] for g in F_by_group])
        sd = pooled.std(ddof=C.SD_DDOF)
        return {g: sd for g in F_by_group}
    if C.SD_SCOPE == "within":
        return {g: F_by_group[g][time].std(ddof=C.SD_DDOF) for g in F_by_group}
    raise ValueError(C.SD_SCOPE)


def layer_adjacency(x, sd, gamma=C.GAMMA):
    """Adjacency matrix of one layer: |x_i - x_j| <= gamma*SD, no self-loops."""
    x = np.asarray(x, float)
    A = np.abs(x[:, None] - x[None, :]) <= gamma * sd
    np.fill_diagonal(A, False)
    return A


def multilayer(F, sd, gamma=C.GAMMA):
    """Array (M, N, N) of boolean adjacency matrices, one layer per variable."""
    return np.stack([layer_adjacency(F[v].to_numpy(), sd[v], gamma) for v in C.VARIABLES])


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def n_links(A):
    """Number of links of each layer (A has shape (..., N, N))."""
    return np.triu(A, 1).sum(axis=(-2, -1))


def von_neumann_entropy(A):
    """Von Neumann entropy (log2) of each layer. A: (..., N, N) adjacency matrices.

    rho = L / Tr(D), with L = D - A the combinatorial Laplacian;
    S = -sum_i lambda_i log lambda_i (0 log 0 = 0), with the logarithm base set
    by config.LOG_BASE. Layers without links: S = 0.
    """
    log = np.log if C.LOG_BASE == "e" else np.log2
    A = np.asarray(A, float)
    deg = A.sum(axis=-1)
    L = -A.copy()
    idx = np.arange(A.shape[-1])
    L[..., idx, idx] = deg
    total = deg.sum(axis=-1)
    safe = np.where(total > 0, total, 1.0)
    lam = np.linalg.eigvalsh(L / safe[..., None, None])
    lam = np.clip(lam, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(lam > 1e-12, -lam * log(lam), 0.0)
    S = terms.sum(axis=-1)
    return np.where(total > 0, S, 0.0)


def jaccard_matrix(A):
    """Jaccard index between the edge sets of every pair of layers. A: (M, N, N)."""
    M = A.shape[0]
    iu = np.triu_indices(A.shape[1], 1)
    E = A[:, iu[0], iu[1]].astype(float)          # (M, n_pairs)
    inter = E @ E.T
    size = E.sum(axis=1)
    union = size[:, None] + size[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(union > 0, inter / union, np.nan)
    np.fill_diagonal(J, 1.0)
    return J


def jaccard_average(J):
    """Mean Jaccard index over pairs of distinct layers (Eq. 5)."""
    vals = J[np.triu_indices(J.shape[0], 1)]
    if C.JACCARD_EMPTY is None:
        return float(np.nanmean(vals))
    return float(np.nan_to_num(vals, nan=C.JACCARD_EMPTY).mean())


# --------------------------------------------------------------------------
# Running one condition (observed / null model, with or without augmentation)
# --------------------------------------------------------------------------
def analyse(F_by_group, gamma=C.GAMMA):
    """Build the multilayer networks of every group and time point and compute
    all metrics. F_by_group: {group: {time: fold-change table}}.

    Returns {(group, time): dict(links, vne, jaccard, j_avg, n_nodes, sd, A)}.
    """
    res = {}
    for t in C.POST_TIMES:
        sds = threshold_sd(F_by_group, t)
        for g, F in F_by_group.items():
            A = multilayer(F[t], sds[g], gamma)
            # links and Jaccard index: optionally only between records of different animals
            animal = np.array([str(r).split("#")[0] for r in F[t].index])
            between = animal[:, None] != animal[None, :]
            augmented = not between[np.triu_indices(len(animal), 1)].all()
            mask = between if (augmented and C.BETWEEN_ANIMALS_ONLY) else np.ones_like(between)
            Ab = A & mask
            J = jaccard_matrix(Ab)
            res[(g, t)] = dict(A=A, sd=sds[g], n_nodes=A.shape[1],
                               possible_pairs=int(mask[np.triu_indices(len(animal), 1)].sum()),
                               links=pd.Series(n_links(Ab), index=list(C.VARIABLES)),
                               vne=pd.Series(von_neumann_entropy(A), index=list(C.VARIABLES)),
                               jaccard=pd.DataFrame(J, index=list(C.VARIABLES), columns=list(C.VARIABLES)),
                               j_avg=jaccard_average(J))
    return res


def entropy_bands(F_by_group, res, n_sim, rng, gamma=C.GAMMA):
    """Confidence bands of the entropy of each layer (Methods).

    For each group, time point and variable, n_sim synthetic samples with the
    size of the observed network are drawn from a normal distribution with the
    mean and SD of the observed fold changes of that group; each sample is turned
    into a layer with the same threshold (same gamma*SD as the observed layer)
    and its entropy is computed.
    Returns {(group, time): DataFrame(index=variables, columns=[low, high, sim_mean, sim_sd])}.
    """
    out = {}
    for (g, t), r in res.items():
        F = F_by_group[g][t]
        n = len(F)
        rows = {}
        for v in C.VARIABLES:
            mu, s = F[v].mean(), F[v].std(ddof=C.SD_DDOF)
            x = rng.normal(mu, s, size=(n_sim, n))
            A = np.abs(x[:, :, None] - x[:, None, :]) <= gamma * r["sd"][v]
            idx = np.arange(n)
            A[:, idx, idx] = False
            S = von_neumann_entropy(A)
            m, sd = S.mean(), S.std(ddof=1)
            if C.CI_MODE == "paper":
                half = 1.96 * sd / np.sqrt(C.CI_N)
                lo, hi = r["vne"][v] - half, r["vne"][v] + half
            else:
                lo, hi = np.percentile(S, [2.5, 97.5])
            rows[v] = dict(low=lo, high=hi, sim_mean=m, sim_sd=sd)
        out[(g, t)] = pd.DataFrame(rows).T
    return out


def summary_table(res):
    """One row per group and time point with the global metrics."""
    rows = []
    for (g, t), r in res.items():
        N, M = r["n_nodes"], len(C.VARIABLES)
        possible = M * r.get("possible_pairs", N * (N - 1) // 2)
        rows.append(dict(group=g, time=t, n_nodes=N, links=int(r["links"].sum()),
                         possible_links=possible, link_fraction=r["links"].sum() / possible,
                         J_average=r["j_avg"], S_mean=r["vne"].mean(), S_sd=r["vne"].std(ddof=1)))
    return pd.DataFrame(rows)


def block_entropy_table(res):
    """Table 2: mean and SD of the layer entropy within each functional block."""
    rows = []
    for block, vs in C.BLOCKS.items():
        for g in sorted({k[0] for k in res}, key=list(C.GROUPS + ("Group 1", "Group 2")).index):
            row = dict(block=block, group=g)
            for t in C.POST_TIMES:
                s = res[(g, t)]["vne"][vs]
                row[f"S_mean_{t}"] = s.mean()
                row[f"S_sd_{t}"] = s.std(ddof=1) if len(vs) > 1 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)
