"""Supplementary Fig. S5: von Neumann entropy versus network size (Section S3).

For each size N, N node values are drawn from a standard
normal distribution and linked with the same rule as the data
(|x_i - x_j| <= gamma * SD, SD = sample SD of the N values, gamma = 0.3);
the entropy of N_SIZE_REALIZATIONS such networks is computed.
Symbols and error bars: mean +- SD across realizations;
shaded band: 2.5th-97.5th percentiles.
"""
import _setup  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from netphys import networks as N
from netphys.plotting import plt


def main():
    rng = np.random.default_rng(C.SEED_SIZE_SIMULATION)
    rows = []
    for n in C.SIZE_GRID:
        x = rng.standard_normal((C.N_SIZE_REALIZATIONS, n))
        sd = x.std(axis=1, ddof=C.SD_DDOF)
        A = np.abs(x[:, :, None] - x[:, None, :]) <= C.GAMMA * sd[:, None, None]
        A[:, np.arange(n), np.arange(n)] = False
        S = N.von_neumann_entropy(A)
        lo, hi = np.percentile(S, [2.5, 97.5])
        rows.append(dict(size=n, S_mean=S.mean(), S_sd=S.std(ddof=1), p2_5=lo, p97_5=hi))
    r = pd.DataFrame(rows)
    r.to_csv(C.RESULTS_DIR / "figS5_vne_vs_size.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(r["size"], r["p2_5"], r["p97_5"], color="green", alpha=0.3, lw=0)
    ax.errorbar(r["size"], r["S_mean"], yerr=r["S_sd"], fmt="s-", color="green", ms=6, capsize=5, lw=1)
    ax.axvline(42, color="grey", ls=":", lw=1)
    ax.set_xlabel("graph size")
    ax.set_ylabel("von Neumann Entropy")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS5_vne_vs_size.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
