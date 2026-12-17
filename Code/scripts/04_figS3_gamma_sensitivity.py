"""Supplementary Fig. S3: von Neumann entropy and Jaccard index as functions of
the threshold gamma, computed from the measured (non-augmented) fold changes,
(a) for all animals pooled, (b) for the control group and (c) for the HFD+C group.

For each gamma: light symbols = entropy of every layer / Jaccard index of every
pair of layers; error bars = mean +- SD of the Jaccard index of each layer with
all the other layers; solid lines = means over layers (pairs).
The SD of the link rule is computed over all animals (config.SD_SCOPE = "pooled").
"""
import _setup  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import networks as N
from netphys import plotting as P
from netphys.plotting import plt


def main():
    df = D.load_data()
    sets = {"All": df["Rabbit_ID"].to_list(), C.CONTROL: D.group_ids(df, C.CONTROL), C.HFD: D.group_ids(df, C.HFD)}
    rec = N.make_records(df, sets["All"], augment=False)
    F_all = N.fold_changes(rec)
    rows = []
    fig, axes = plt.subplots(3, 1, figsize=(8, 10.5), sharex=True)
    for k, (name, ids) in enumerate(sets.items()):
        ax = axes[k]
        ax2 = ax.twinx()
        mean_S, mean_J = [], []
        for gamma in C.GAMMA_GRID:
            S_all, J_all = [], []
            for t in C.POST_TIMES:
                F = F_all[t]
                sd = F.std(ddof=C.SD_DDOF) if C.SD_SCOPE == "pooled" else F.loc[[str(i) for i in ids]].std(ddof=C.SD_DDOF)
                A = N.multilayer(F.loc[[str(i) for i in ids]], sd, gamma)
                S = N.von_neumann_entropy(A)
                J = N.jaccard_matrix(A)
                J = np.nan_to_num(J, nan=0.0 if C.JACCARD_EMPTY is None else C.JACCARD_EMPTY)
                Jp = J[np.triu_indices(len(J), 1)]
                S_all.extend(S)
                J_all.extend(Jp)
                off = J + np.diag(np.full(len(J), np.nan))
                layer_mean, layer_sd = np.nanmean(off, axis=1), np.nanstd(off, axis=1)
                ax.scatter(np.full(len(S), gamma), S, marker="s", s=12, color="blue", alpha=0.25)
                ax2.errorbar(np.full(len(J), gamma), layer_mean, yerr=layer_sd, fmt="d", ms=4, color="green",
                             alpha=0.25, lw=0.6)
                ax2.scatter(np.full(len(Jp), gamma), Jp, marker="_", s=30, color="green", alpha=0.25)
            mean_S.append(np.mean(S_all))
            mean_J.append(np.mean(J_all))
            rows.append(dict(set=name, gamma=gamma, S_mean=mean_S[-1], J_mean=mean_J[-1]))
        ax.plot(C.GAMMA_GRID, mean_S, "-s", color="blue", ms=4, lw=2.5)
        ax2.plot(C.GAMMA_GRID, mean_J, "-d", color="green", ms=4, lw=2.5)
        ax.set_ylabel("von Neumann Entropy", color="blue")
        ax2.set_ylabel("Jaccard's index", color="green")
        ax2.set_ylim(-0.05, 1.05)
        ax.axvline(C.GAMMA, color="black", ls=":", lw=1)
        P.panel_label(ax, k, x=0.05, y=0.9)
    axes[-1].set_xlabel(r"$\gamma$")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS3_vne_vs_gamma.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "figS3_gamma_sensitivity.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
