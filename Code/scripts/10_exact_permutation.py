"""Exact animal-level permutation tests (main text Table 3; Supplementary Section S5, Table S2).

With 14 animals (one control excluded) there are C(14, 7) = 3432 ways of
splitting them into two groups of seven. Because the SD of the link rule is
pooled over both groups, the layers can be built once for the 14 animals and
each split simply selects two sub-networks. For every split the difference
between the two groups is computed for
  * links: fraction of possible intralayer links,
  * J:     average Jaccard index,
  * S:     mean von Neumann entropy over layers,
and the two-sided exact p-value is the fraction of splits whose absolute
difference is at least as large as the observed one (the observed split is one
of them, so the smallest attainable p-value is 2/3432 = 0.0006: each split and
its mirror image give the same absolute difference).

Three versions of the data:
  measured           measured fold changes, 7 nodes per group (primary analysis)
  augmented          augmented data, all links (as in the current manuscript)
  augmented_between  augmented data; links and Jaccard index computed only on
                     links between records of different animals (links between
                     replicates of the same animal are discarded). Entropy is
                     computed on all links, as in "augmented".

The whole analysis is repeated for each of the eight possible excluded control
animals.

Outputs: exact_permutation_tests.csv, exact_permutation_null.csv (representative
exclusion), fig_exact_permutation.png
"""
import _setup  # noqa: F401
import itertools
import time

import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import networks as N
from netphys.exclusion import representative_id
from netphys.plotting import plt

METRICS = ["links", "J", "S"]


def group_metrics(A, keep_pairs=None):
    """links fraction, average Jaccard and mean entropy of a multilayer (M, n, n)."""
    n = A.shape[1]
    S = N.von_neumann_entropy(A).mean()
    if keep_pairs is not None:
        A = A & keep_pairs
        possible = keep_pairs[np.triu_indices(n, 1)].sum()
    else:
        possible = n * (n - 1) / 2
    links = N.n_links(A).sum() / (A.shape[0] * possible)
    J = N.jaccard_average(N.jaccard_matrix(A))
    return links, J, S


def exact_tests(df, excluded, augment, between, rng_seed=C.SEED_AUGMENTATION):
    ids, _ = D.analysis_groups(df, excluded=excluded)
    animals = ids[C.CONTROL] + ids[C.HFD]
    rec = N.make_records(df, animals, augment=augment, rng=np.random.default_rng(rng_seed))
    F = N.fold_changes(rec)
    reps = C.N_REPLICATES + 1 if augment else 1
    n_an = len(animals)
    splits = list(itertools.combinations(range(n_an), len(ids[C.CONTROL])))
    out, null = [], {}
    for t in C.POST_TIMES:
        sd = F[t].std(ddof=C.SD_DDOF)
        A_all = N.multilayer(F[t], sd)                       # records of all 14 animals
        animal_of = np.repeat(np.arange(n_an), reps)
        D_all = []
        for s in splits:
            vals = []
            for grp in (np.array(s), np.setdiff1d(np.arange(n_an), s)):
                rows = np.where(np.isin(animal_of, grp))[0]
                A = A_all[:, rows][:, :, rows]
                keep = None
                if between:
                    a = animal_of[rows]
                    keep = a[:, None] != a[None, :]
                vals.append(group_metrics(A, keep))
            D_all.append(np.subtract(*vals))                # first group minus second
        D_all = np.array(D_all)
        obs = D_all[0]                                        # split 0 = (0..6) = control animals
        for k, m in enumerate(METRICS):
            p = (np.abs(D_all[:, k]) >= abs(obs[k]) - 1e-12).mean()
            out.append(dict(time=t, metric=m, observed_diff=obs[k], null_sd=D_all[:, k].std(), p_exact=p,
                            rank_of_observed=int((np.abs(D_all[:, k]) > abs(obs[k]) + 1e-12).sum()) + 1))
        null[t] = D_all
    return out, null


def main():
    df = D.load_data()
    rep = representative_id(df)
    rows, nulls = [], {}
    for excl in D.group_ids(df, C.CONTROL):
        for name, augment, between in [("measured", False, False), ("augmented", True, False),
                                       ("augmented_between", True, True)]:
            t0 = time.time()
            res, null = exact_tests(df, excl, augment, between)
            for r in res:
                rows.append(dict(excluded_control=excl, data=name, **r))
            if excl == rep:
                nulls[name] = null
            print(f"excluded {excl:2d}  {name:18s} {time.time() - t0:5.1f} s", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(C.RESULTS_DIR / "exact_permutation_tests.csv", index=False, float_format="%.5f")

    nl = []
    for name, null in nulls.items():
        for t, Dm in null.items():
            for k, m in enumerate(METRICS):
                nl.append(pd.DataFrame(dict(data=name, time=t, metric=m, diff=Dm[:, k])))
    pd.concat(nl).to_csv(C.RESULTS_DIR / "exact_permutation_null.csv", index=False, float_format="%.5f")

    # summary: representative exclusion and range over the eight exclusions
    summ = (R.groupby(["data", "time", "metric"])
            .agg(p_min=("p_exact", "min"), p_max=("p_exact", "max"),
                 diff_min=("observed_diff", "min"), diff_max=("observed_diff", "max"),
                 n_exclusions_p_lt_005=("p_exact", lambda x: int((x < 0.05).sum()))).reset_index())
    rr = R[R.excluded_control == rep][["data", "time", "metric", "observed_diff", "p_exact"]]
    summ = rr.merge(summ, on=["data", "time", "metric"])
    summ.to_csv(C.RESULTS_DIR / "exact_permutation_summary.csv", index=False, float_format="%.4f")
    print(f"\nRepresentative exclusion: rabbit {rep}")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # figure: null distributions, representative exclusion
    labels = {"links": "Δ fraction of links", "J": r"Δ $J_{average}$", "S": r"Δ $\langle S\rangle$"}
    fig, axes = plt.subplots(3, 6, figsize=(20, 9))
    for i, name in enumerate(["measured", "augmented", "augmented_between"]):
        for j, (t, m) in enumerate([(t, m) for m in METRICS for t in C.POST_TIMES]):
            ax = axes[i, j]
            k = METRICS.index(m)
            d = nulls[name][t][:, k]
            ax.hist(d, bins=40, color="lightgrey", edgecolor="grey")
            ax.axvline(d[0], color="red", lw=2)
            p = rr[(rr.data == name) & (rr.time == t) & (rr.metric == m)].p_exact.iloc[0]
            ax.set_title(f"{name}, {t.replace('d', ' days')}\np = {p:.4f}", fontsize=10)
            ax.set_xlabel(labels[m] + " (control − HFD+C)", fontsize=9)
            ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_exact_permutation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
