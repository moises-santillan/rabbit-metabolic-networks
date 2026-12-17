"""Group comparison at every threshold gamma and for the area under the curve (Table 3; Supplementary Fig. S4).

For gamma = 0.05, 0.10, ..., 1.00 the group differences (control - HFD+C) in
links, J_average and mean entropy are computed for every one of the 3432 splits
of the 14 animals (representative control excluded), giving an exact p-value at every gamma.
A threshold-free summary is the area under each metric's curve over gamma
(trapezoidal rule), tested exactly in the same way.

Data: measured fold changes (links, J, S on all links) and augmented data
(links and J on between-animal links, S on all links).

Outputs: gamma_free_tests.csv, figS4_gamma_free.png
"""
import _setup  # noqa: F401
import itertools
import time

import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import networks as N
from netphys.plotting import plt

GAMMAS = np.round(np.arange(0.05, 1.0001, 0.05), 2)
METRICS = ["links", "J", "S"]


def metrics(A, animal_of_rows, between):
    S = N.von_neumann_entropy(A).mean(axis=-1)                       # (G,)
    n = A.shape[-1]
    if between:
        keep = animal_of_rows[:, None] != animal_of_rows[None, :]
        A = A & keep
        possible = keep[np.triu_indices(n, 1)].sum()
    else:
        possible = n * (n - 1) / 2
    links = N.n_links(A).sum(axis=-1) / (A.shape[1] * possible)
    J = np.array([N.jaccard_average(N.jaccard_matrix(A[g])) for g in range(A.shape[0])])
    return np.stack([links, J, S], axis=1)                            # (G, 3)


def main():
    df = D.load_data()
    ids, excluded = D.analysis_groups(df)
    animals = ids[C.CONTROL] + ids[C.HFD]
    n_an = len(animals)
    splits = list(itertools.combinations(range(n_an), len(ids[C.CONTROL])))
    rows, curves = [], {}
    for name, augment, between in [("measured", False, False), ("augmented_between", True, True)]:
        rec = N.make_records(df, animals, augment=augment, rng=np.random.default_rng(C.SEED_AUGMENTATION))
        F = N.fold_changes(rec)
        reps = C.N_REPLICATES + 1 if augment else 1
        animal_of = np.repeat(np.arange(n_an), reps)
        for t in C.POST_TIMES:
            t0 = time.time()
            X = F[t].to_numpy()
            sd = F[t].std(ddof=C.SD_DDOF).to_numpy()
            diff = np.abs(X[:, None, :] - X[None, :, :]) / sd             # records x records x variables
            # adjacency for every gamma: (G, M, R, R)
            A_all = np.stack([np.moveaxis(diff <= g, 2, 0) for g in GAMMAS])
            idx = np.arange(A_all.shape[-1])
            A_all[:, :, idx, idx] = False
            D_all = []
            for s in splits:
                vals = []
                for grp in (np.array(s), np.setdiff1d(np.arange(n_an), s)):
                    r = np.where(np.isin(animal_of, grp))[0]
                    vals.append(metrics(A_all[:, :, r][:, :, :, r], animal_of[r], between))
                D_all.append(vals[0] - vals[1])
            D_all = np.array(D_all)                                         # (splits, G, 3)
            auc = np.trapezoid(D_all, GAMMAS, axis=1)                       # (splits, 3)
            curves[(name, t)] = D_all
            for k, m in enumerate(METRICS):
                for gi, g in enumerate(GAMMAS):
                    obs = D_all[0, gi, k]
                    p = (np.abs(D_all[:, gi, k]) >= abs(obs) - 1e-12).mean()
                    rows.append(dict(data=name, time=t, metric=m, gamma=g, observed_diff=obs, p_exact=p))
                p = (np.abs(auc[:, k]) >= abs(auc[0, k]) - 1e-12).mean()
                rows.append(dict(data=name, time=t, metric=m, gamma="AUC", observed_diff=auc[0, k], p_exact=p))
            print(f"{name} {t}: {time.time() - t0:.0f} s", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(C.RESULTS_DIR / "gamma_free_tests.csv", index=False, float_format="%.5f")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for i, name in enumerate(["measured", "augmented_between"]):
        for j, m in enumerate(METRICS):
            ax = axes[i, j]
            for t, c in zip(C.POST_TIMES, ["tab:blue", "tab:orange"]):
                d = R[(R.data == name) & (R.time == t) & (R.metric == m) & (R.gamma != "AUC")]
                ax.plot(d.gamma.astype(float), d.p_exact, "-o", color=c, ms=4, label=t.replace("d", " days"))
            ax.axhline(0.05, color="grey", ls="--", lw=1)
            ax.axvline(C.GAMMA, color="black", ls=":", lw=1)
            ax.set_yscale("log")
            ax.set_ylim(4e-4, 1.1)
            ax.set_xlabel(r"$\gamma$")
            ax.set_ylabel("exact p-value")
            auc = R[(R.data == name) & (R.metric == m) & (R.gamma == "AUC")]
            ax.set_title(f"{name}: {m}\nAUC p: " + ", ".join(f"{r.time} {r.p_exact:.4f}" for _, r in auc.iterrows()),
                         fontsize=10)
            if i == 0 and j == 0:
                ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS4_gamma_free.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    sig = R[R.gamma != "AUC"].assign(sig=lambda d: d.p_exact < 0.05).groupby(["data", "time", "metric"]).agg(
        gammas_significant=("sig", "sum"), gammas=("sig", "size"))
    auc = R[R.gamma == "AUC"].set_index(["data", "time", "metric"])[["observed_diff", "p_exact"]]
    print(sig.join(auc).to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
