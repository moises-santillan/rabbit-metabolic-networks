"""Network metrics vs conventional dispersion measures (Supplementary Section S8, Fig. S16).

Compares, layer by layer and globally, the network metrics with conventional
measures of inter-individual dispersion of the fold changes.

Per layer (variable) and time point:
  * network: fraction of links and entropy of each group (augmented data, as in
    the manuscript, and measured data);
  * dispersion: SD and MAD of the fold changes in each group, their log ratio
    (HFD+C / control) and the Brown-Forsythe test of equal dispersion.
Global, measured data (representative control excluded, 7 vs 7):
  * network connectivity difference (fraction of links, control - HFD+C);
  * multivariate dispersion: mean distance of each animal to its group centroid
    in the space of the 22 fold changes scaled by the pooled SD (PERMDISP-like);
  * both tested exactly over all 3432 ways of splitting the 14 animals into two
    groups of seven.
Per animal: number of links of the animal (summed over layers) versus its
distance to the group centroid.

Outputs: dispersion_vs_network_layers.csv, dispersion_vs_network_global.csv,
dispersion_vs_network_animals.csv, figS16_dispersion_vs_network.png
"""
import _setup  # noqa: F401
import itertools

import numpy as np
import pandas as pd
from scipy import stats

import config as C
from netphys import data as D
from netphys import networks as N
from netphys import plotting as P
from netphys.plotting import plt


def mad(x):
    return np.median(np.abs(x - np.median(x)))


def centroid_distances(Z):
    return np.sqrt(((Z - Z.mean(axis=0)) ** 2).sum(axis=1))


def main():
    df = D.load_data()
    ids, excluded = D.analysis_groups(df)
    animals = ids[C.CONTROL] + ids[C.HFD]
    rec_raw = N.make_records(df, animals, augment=False)
    rec_aug = N.make_records(df, animals, augment=True, rng=np.random.default_rng(C.SEED_AUGMENTATION))
    F_raw = N.fold_by_group(rec_raw, ids)
    res_raw = N.analyse(F_raw)
    res_aug = N.analyse(N.fold_by_group(rec_aug, ids))
    names = list(C.VARIABLES)

    # ---------------- per layer ----------------
    rows = []
    for t in C.POST_TIMES:
        for v in names:
            xc, xh = F_raw[C.CONTROL][t][v].to_numpy(), F_raw[C.HFD][t][v].to_numpy()
            row = dict(time=t, variable=C.VARIABLES[v],
                       sd_control=xc.std(ddof=1), sd_hfd=xh.std(ddof=1),
                       log_sd_ratio=np.log(xh.std(ddof=1) / xc.std(ddof=1)),
                       log_mad_ratio=np.log(max(mad(xh), 1e-12) / max(mad(xc), 1e-12)),
                       brown_forsythe_p=stats.levene(xc, xh, center="median").pvalue)
            for lab, res in [("aug", res_aug), ("raw", res_raw)]:
                for g, gl in [(C.CONTROL, "control"), (C.HFD, "hfd")]:
                    r = res[(g, t)]
                    n = r["n_nodes"]
                    row[f"density_{lab}_{gl}"] = r["links"][v] / (n * (n - 1) / 2)
                    row[f"entropy_{lab}_{gl}"] = r["vne"][v]
                row[f"delta_density_{lab}"] = row[f"density_{lab}_control"] - row[f"density_{lab}_hfd"]
                row[f"delta_entropy_{lab}"] = row[f"entropy_{lab}_control"] - row[f"entropy_{lab}_hfd"]
            rows.append(row)
    L = pd.DataFrame(rows)
    L.to_csv(C.RESULTS_DIR / "dispersion_vs_network_layers.csv", index=False, float_format="%.4f")

    corr = []
    for y in ["delta_density_aug", "delta_entropy_aug", "delta_density_raw", "delta_entropy_raw"]:
        for x in ["log_sd_ratio", "log_mad_ratio"]:
            rho, p = stats.spearmanr(L[x], L[y])
            corr.append(dict(network_metric=y, dispersion_metric=x, spearman_rho=rho, p=p))
    corr = pd.DataFrame(corr)

    # ---------------- global, exact permutation ----------------
    Fall = {t: pd.concat([F_raw[C.CONTROL][t], F_raw[C.HFD][t]]) for t in C.POST_TIMES}
    labels = np.array([str(i) for i in animals])
    sd_pooled = {t: Fall[t].std(ddof=C.SD_DDOF) for t in C.POST_TIMES}
    Z = {t: (Fall[t] / sd_pooled[t]).to_numpy() for t in C.POST_TIMES}
    # adjacency of every layer over the 14 animals (the link rule does not depend on the split,
    # because the SD is pooled over both groups)
    A14 = {t: N.multilayer(Fall[t], sd_pooled[t]) for t in C.POST_TIMES}
    n1 = len(ids[C.CONTROL])
    obs_idx = np.arange(n1)
    splits = list(itertools.combinations(range(len(animals)), n1))
    glob = []
    for t in C.POST_TIMES:
        stats_all = []
        for s in splits:
            g1 = np.array(s)
            g2 = np.setdiff1d(np.arange(len(animals)), g1)
            dens = [N.n_links(A14[t][:, g][:, :, g]).sum() / (22 * len(g) * (len(g) - 1) / 2) for g in (g1, g2)]
            disp = [centroid_distances(Z[t][g]).mean() for g in (g1, g2)]
            pair = [np.mean([np.linalg.norm(Z[t][a] - Z[t][b]) for a, b in itertools.combinations(g, 2)])
                    for g in (g1, g2)]
            X = Fall[t].to_numpy()
            sd_ratio = np.mean(np.log(X[g2].std(axis=0, ddof=1) / X[g1].std(axis=0, ddof=1)))
            mads = [np.median(np.abs(X[g] - np.median(X[g], axis=0)), axis=0) for g in (g1, g2)]
            mad_ratio = np.mean(np.log(np.maximum(mads[1], 1e-12) / np.maximum(mads[0], 1e-12)))
            bf = np.mean([stats.levene(X[g1, j], X[g2, j], center="median").statistic for j in range(X.shape[1])])
            stats_all.append((dens[0] - dens[1], disp[1] - disp[0], pair[1] - pair[0], sd_ratio, mad_ratio, bf))
        S = np.array(stats_all)
        obs = S[splits.index(tuple(obs_idx))]
        for k, name in enumerate(["connectivity (control - HFD+C)",
                                  "distance to centroid (HFD+C - control)",
                                  "mean pairwise distance (HFD+C - control)",
                                  "mean log SD ratio over variables (HFD+C / control)",
                                  "mean log MAD ratio over variables (HFD+C / control)",
                                  "mean Brown-Forsythe statistic over variables"]):
            if k == 5:   # one-sided by construction (statistic >= 0): larger = more different
                p = (S[:, k] >= obs[k] - 1e-12).mean()
                glob.append(dict(time=t, statistic=name, observed=obs[k], p_exact=p, n_splits=len(splits)))
                continue
            p = (np.abs(S[:, k]) >= abs(obs[k]) - 1e-12).mean()
            glob.append(dict(time=t, statistic=name, observed=obs[k], p_exact=p, n_splits=len(splits)))
        # do the two statistics rank the 3432 splits the same way?
        glob.append(dict(time=t, statistic="spearman(connectivity diff, centroid-distance diff) over splits",
                         observed=stats.spearmanr(S[:, 0], S[:, 1])[0], p_exact=np.nan, n_splits=len(splits)))
    G = pd.DataFrame(glob)
    G.to_csv(C.RESULTS_DIR / "dispersion_vs_network_global.csv", index=False, float_format="%.4f")

    # ---------------- per animal ----------------
    an_rows = []
    for t in C.POST_TIMES:
        for g in C.GROUPS:
            idx = np.array([np.where(labels == str(i))[0][0] for i in ids[g]])
            A = A14[t][:, idx][:, :, idx]
            deg = A.sum(axis=(0, 2))                      # links of each animal, summed over layers
            dist = centroid_distances(Z[t][idx])
            for i, a in enumerate(ids[g]):
                an_rows.append(dict(time=t, group=g, rabbit=a, links=int(deg[i]), centroid_distance=dist[i]))
    Aa = pd.DataFrame(an_rows)
    Aa.to_csv(C.RESULTS_DIR / "dispersion_vs_network_animals.csv", index=False, float_format="%.4f")
    an_corr = stats.spearmanr(Aa["links"], Aa["centroid_distance"])

    # ---------------- figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, y, lab in [(axes[0], "delta_density_aug", "Δ fraction of links (control − HFD+C)"),
                       (axes[1], "delta_entropy_aug", "Δ entropy (control − HFD+C)")]:
        for t, mk in [("30d", "o"), ("60d", "^")]:
            d = L[L.time == t]
            ax.scatter(d["log_sd_ratio"], d[y], marker=mk, s=40, label=t.replace("d", " days"),
                       color="tab:blue" if t == "30d" else "tab:orange")
        for _, r in L.iterrows():
            if r["log_sd_ratio"] * r[y] < 0:
                ax.annotate(r["variable"], (r["log_sd_ratio"], r[y]), fontsize=8, xytext=(3, 3),
                            textcoords="offset points")
        ax.axhline(0, color="grey", lw=0.8)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("log(SD HFD+C / SD control), fold changes")
        ax.set_ylabel(lab)
        rho = corr[(corr.network_metric == y) & (corr.dispersion_metric == "log_sd_ratio")].spearman_rho.iloc[0]
        ax.set_title(f"Spearman ρ = {rho:.2f}", fontsize=11)
        ax.legend(fontsize=9)
    ax = axes[2]
    for g in C.GROUPS:
        d = Aa[Aa.group == g]
        ax.scatter(d["centroid_distance"], d["links"], color=P.STYLE[g]["color"], marker=P.STYLE[g]["marker"],
                   label=g, s=40)
    ax.set_xlabel("Distance to group centroid (pooled-SD units)")
    ax.set_ylabel("Links of the animal (sum over layers)")
    ax.set_title(f"Spearman ρ = {an_corr[0]:.2f}", fontsize=11)
    ax.legend(fontsize=9)
    for k, a in enumerate(axes):
        P.panel_label(a, k, x=0.06, y=0.92, size=13)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS16_dispersion_vs_network.png", dpi=200)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(corr.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(G.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"per animal: spearman(links, centroid distance) = {an_corr[0]:.3f}, p = {an_corr[1]:.4f}")
    dis = L[(np.sign(L.log_sd_ratio) != np.sign(L.delta_density_aug)) & (L.log_sd_ratio.abs() > 0.1)]
    print("layers where SD and network disagree in direction:")
    print(dis[["time", "variable", "log_sd_ratio", "log_mad_ratio", "delta_density_aug", "delta_entropy_aug",
               "brown_forsythe_p"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("Brown-Forsythe p<0.05:", list(zip(L[L.brown_forsythe_p < 0.05].time, L[L.brown_forsythe_p < 0.05].variable)))


if __name__ == "__main__":
    main()
