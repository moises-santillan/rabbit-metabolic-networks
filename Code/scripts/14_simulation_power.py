"""Simulations: what the network metrics detect, and how reliably with n = 7 (Supplementary Section S9, Fig. S17).

Simulated data mimic the design of the study: two groups of 7 animals and 22
variables (fold changes). The reference group is drawn from a multivariate
normal distribution with the mean, SD and correlation (shrunk halfway towards
the identity) of the fold changes of the 8 control animals at 30 days.
The second group differs according to the scenario:
  null           identical distribution (type I error)
  heterogeneity  SD multiplied by k in a random fraction f of the variables
  shift          mean shifted by 2 SD in a random fraction f of the variables
                 (no change in dispersion: tests specificity)
  idiosyncratic  every animal of the second group departs by +-4 SD in m
                 variables of its own (chosen at random for each animal):
                 the "each animal departs in its own way" pattern
  outlier        a single animal of the second group departs by +-4 SD in a
                 fraction f of the variables; the other six are unchanged
For every simulated data set, the networks are built exactly as for the
measured data (pooled SD, gamma = 0.3), and five statistics are tested with
N_SIM_PERM random permutations of the group labels (two-sided):
  network:   links (fraction of links), J (average Jaccard), S (mean entropy)
  baselines: mean log SD ratio over variables; mean distance to the group centroid
Power (or type I error) = fraction of simulated data sets with p < 0.05.

Outputs: simulation_power.csv, figS17_simulation_power.png
"""
import _setup  # noqa: F401
import time

import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import networks as N
from netphys.plotting import plt

N_SIM = 500
N_SIM_PERM = 499
N_PER_GROUP = 7
SEED = 2026
STATS = ["links", "J", "S", "log_sd_ratio", "centroid_distance"]


def group_stats(A14, Xs, idx):
    """Statistics of the groups given by idx (P, n) rows. A14: (M, 2n, 2n) bool; Xs: (2n, M) scaled data."""
    A = A14[:, idx[:, :, None], idx[:, None, :]]                     # (M, P, n, n)
    A = np.moveaxis(A, 0, 1)                                          # (P, M, n, n)
    n = idx.shape[1]
    iu = np.triu_indices(n, 1)
    E = A[:, :, iu[0], iu[1]].astype(float)                           # (P, M, pairs)
    links = E.mean(axis=(1, 2))
    inter = E @ np.swapaxes(E, 1, 2)
    size = E.sum(axis=2)
    union = size[:, :, None] + size[:, None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(union > 0, inter / union, 0.0)
    mi = np.triu_indices(A.shape[1], 1)
    Javg = J[:, mi[0], mi[1]].mean(axis=1)
    S = N.von_neumann_entropy(A).mean(axis=1)
    Xg = Xs[idx]                                                      # (P, n, M)
    sd = Xg.std(axis=1, ddof=1)
    cent = np.sqrt(((Xg - Xg.mean(axis=1, keepdims=True)) ** 2).sum(axis=2)).mean(axis=1)
    return links, Javg, S, sd, cent


def test(X, rng):
    """Permutation p-values (two-sided) for the five statistics; first 7 rows = reference group."""
    n2 = X.shape[0]
    sdp = X.std(axis=0, ddof=1)
    Xs = X / sdp
    A14 = (np.abs(Xs[:, None, :] - Xs[None, :, :]) <= C.GAMMA)
    A14 = np.moveaxis(A14, 2, 0)
    A14[:, np.arange(n2), np.arange(n2)] = False
    perms = np.vstack([np.arange(n2)] + [rng.permutation(n2) for _ in range(N_SIM_PERM)])
    g1, g2 = perms[:, :N_PER_GROUP], perms[:, N_PER_GROUP:]
    a, b = group_stats(A14, Xs, g1), group_stats(A14, Xs, g2)
    d = np.stack([a[0] - b[0], a[1] - b[1], a[2] - b[2],
                  np.log(b[3] / a[3]).mean(axis=1), b[4] - a[4]], axis=1)     # reference minus other
    return (np.abs(d) >= np.abs(d[0]) - 1e-12).mean(axis=0)


def main():
    df = D.load_data()
    ctrl = D.group_ids(df, C.CONTROL)
    F = N.fold_changes(N.make_records(df, ctrl, augment=False))["30d"]
    mu, sd = F.mean().to_numpy(), F.std(ddof=1).to_numpy()
    R = np.corrcoef(F.to_numpy().T)
    R = 0.5 * np.nan_to_num(R) + 0.5 * np.eye(len(mu))
    M = len(mu)
    scenarios = [("null", 1.0, 0.0)]
    for f in (0.25, 0.5, 1.0):
        for k in (1.5, 2.0, 3.0):
            scenarios.append(("heterogeneity", k, f))
    for f in (0.25, 0.5, 1.0):
        scenarios.append(("shift", 2.0, f))
    for m in (2, 4, 6):
        scenarios.append(("idiosyncratic", 4.0, m / M))
    for f in (0.25, 0.5):
        scenarios.append(("outlier", 4.0, f))
    rng = np.random.default_rng(SEED)
    rows = []
    for kind, k, f in scenarios:
        t0 = time.time()
        pvals = []
        for _ in range(N_SIM):
            affected = rng.choice(M, int(round(f * M)), replace=False) \
                if kind in ("heterogeneity", "shift") else np.array([], int)
            sd2, mu2 = sd.copy(), mu.copy()
            if kind == "heterogeneity":
                sd2[affected] *= k
            elif kind == "shift":
                mu2[affected] += k * sd[affected]
            X1 = rng.multivariate_normal(mu, np.outer(sd, sd) * R, N_PER_GROUP)
            X2 = rng.multivariate_normal(mu2, np.outer(sd2, sd2) * R, N_PER_GROUP)
            if kind == "idiosyncratic":
                m = int(round(f * M))
                for a in range(N_PER_GROUP):
                    v = rng.choice(M, m, replace=False)
                    X2[a, v] += k * sd[v] * rng.choice([-1, 1], m)
            elif kind == "outlier":
                v = rng.choice(M, int(round(f * M)), replace=False)
                X2[0, v] += k * sd[v] * rng.choice([-1, 1], len(v))
            pvals.append(test(np.vstack([X1, X2]), rng))
        pvals = np.array(pvals)
        row = dict(scenario=kind, factor=k, fraction_of_variables=f)
        row.update({s: float((pvals[:, i] < 0.05).mean()) for i, s in enumerate(STATS)})
        rows.append(row)
        print(f"{kind:13s} k={k:.2f} f={f:.2f}: " + "  ".join(f"{s}={row[s]:.2f}" for s in STATS)
              + f"   ({time.time() - t0:.0f} s)", flush=True)
    P = pd.DataFrame(rows)
    P.to_csv(C.RESULTS_DIR / "simulation_power.csv", index=False, float_format="%.3f")

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5), sharey=True)
    labels = {"links": "links (network)", "J": "Jaccard (network)", "S": "entropy (network)",
              "log_sd_ratio": "mean log SD ratio", "centroid_distance": "distance to centroid"}
    styles = {"links": ("tab:blue", "-o"), "J": ("tab:green", "-s"), "S": ("tab:red", "-^"),
              "log_sd_ratio": ("black", "--o"), "centroid_distance": ("grey", "--s")}
    for ax, f in zip(axes[:3], (0.25, 0.5, 1.0)):
        d = pd.concat([P[P.scenario == "null"], P[(P.scenario == "heterogeneity") & (P.fraction_of_variables == f)]])
        for s in STATS:
            c, ls = styles[s]
            ax.plot(d.factor, d[s], ls, color=c, label=labels[s])
        ax.axhline(0.05, color="grey", lw=0.8, ls=":")
        ax.set_xlabel("SD inflation factor k in the second group")
        ax.set_title(f"Heterogeneity in {int(f * 100)}% of variables", fontsize=11)
    axes[0].set_ylabel("Fraction of data sets with p < 0.05")
    axes[0].legend(fontsize=8)
    d = P[P.scenario == "shift"]
    x = np.arange(len(d))
    for i, s in enumerate(STATS):
        axes[3].bar(x + (i - 2) * 0.16, d[s], width=0.16, color=styles[s][0], label=labels[s])
    axes[3].axhline(0.05, color="grey", lw=0.8, ls=":")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels([f"{int(f * 100)}%" for f in d.fraction_of_variables])
    axes[3].set_xlabel("Variables with a 2-SD mean shift (no change in SD)")
    axes[3].set_title("Specificity: pure mean shift", fontsize=11)
    d = P[P.scenario.isin(["idiosyncratic", "outlier"])]
    x = np.arange(len(d))
    for i, s_ in enumerate(STATS):
        axes[4].bar(x + (i - 2) * 0.16, d[s_], width=0.16, color=styles[s_][0], label=labels[s_])
    axes[4].axhline(0.05, color="grey", lw=0.8, ls=":")
    axes[4].set_xticks(x)
    axes[4].set_xticklabels([f"each animal,\n{int(round(r.fraction_of_variables * M))} variables"
                             if r.scenario == "idiosyncratic" else
                             f"one animal,\n{int(round(r.fraction_of_variables * M))} variables"
                             for _, r in d.iterrows()], fontsize=8)
    axes[4].set_title("Departures of 4 SD", fontsize=11)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS17_simulation_power.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
