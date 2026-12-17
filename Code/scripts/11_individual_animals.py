"""Individual animals: leave-one-out influence, departures, isolation (Supplementary Sections S5 and S10, Fig. S7).

Part A - Leave-one-out influence.
  One control and one HFD+C animal are removed at a time (7 x 7 = 49
  combinations, 6 vs 6 animals; the representative control already excluded). For each
  combination the group differences in links, J_average and mean entropy are
  recomputed and tested exactly over all C(12, 6) = 924 splits, with the
  measured data and with augmented data (links and Jaccard on between-animal
  links, entropy on all links).

Part B - Individual departure profiles.
  For every animal, variable and time point, the fold change is expressed as a
  z-score relative to the control animals (for a control animal, relative to
  the other seven controls). A "departure" is |z| > Z_DEPARTURE.
  * shared core: variables in which at least 6 of the 7 HFD+C animals depart;
  * breadth: number of variables in which at least one HFD+C animal departs;
  * overlap: mean pairwise Jaccard index of the departure sets of the HFD+C
    animals (signed: a rise and a fall in the same variable are different
    departures), outside the shared core, compared with two nulls:
      - "uniform": each animal keeps its number of departures but they are
        placed at random among the non-core variables (and signs at random);
      - "margins": both the number of departures per animal and per variable
        are kept (random swaps of the animal x variable matrix).
Part C - Network view of the same question.
  In the measured 14-animal network, an animal is "isolated" in a layer when it
  has no link to any animal of its own group. Isolation sets are compared among
  HFD+C animals as in Part B.

Part D - Similarity within and between batches of animals.
  Rabbits 1-18 and 32-43 arrived on different dates and their blood samples
  were analysed in separate runs (config.BATCH_1_MAX_ID). For each group and time point, the mean number of
  layers in which two animals are linked is compared between pairs from the
  same batch and pairs from different batches (one-sided permutation test of
  the ID-range labels within the group, 5000 permutations).

Outputs: individual_batch_check.csv, individual_leave_one_out.csv, individual_zscores.csv,
individual_departures_summary.csv, individual_isolation.csv,
fig_individual_profiles.png, figS7_leave_one_out.png
"""
import _setup  # noqa: F401
import itertools

import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import networks as N
from netphys import plotting as P
from netphys.plotting import plt

Z_DEPARTURE = 3.0
CORE_MIN = 6
N_NULL = 5000


# ---------------------------------------------------------------- helpers
def group_metrics(A, animal_of_rows, between):
    S = N.von_neumann_entropy(A).mean()
    n = A.shape[1]
    if between:
        keep = animal_of_rows[:, None] != animal_of_rows[None, :]
        A = A & keep
        possible = keep[np.triu_indices(n, 1)].sum()
    else:
        possible = n * (n - 1) / 2
    return N.n_links(A).sum() / (A.shape[0] * possible), N.jaccard_average(N.jaccard_matrix(A)), S


def exact_test(A_all, animal_of, members_1, members_2, between):
    """Exact two-sided permutation test of group differences over all splits of members_1 + members_2."""
    pool = np.array(members_1 + members_2)
    k = len(members_1)
    diffs = []
    for s in itertools.combinations(range(len(pool)), k):
        g1 = pool[list(s)]
        g2 = np.setdiff1d(pool, g1)
        vals = []
        for g in (g1, g2):
            rows = np.where(np.isin(animal_of, g))[0]
            vals.append(group_metrics(A_all[:, rows][:, :, rows], animal_of[rows], between))
        diffs.append(np.subtract(*vals))
    diffs = np.array(diffs)
    obs = diffs[0]
    p = (np.abs(diffs) >= np.abs(obs) - 1e-12).mean(axis=0)
    return obs, p


def pairwise_jaccard(sets):
    vals = []
    for a, b in itertools.combinations(sets, 2):
        u = a | b
        vals.append(len(a & b) / len(u) if u else np.nan)
    return np.nanmean(vals)


def margin_swaps(M, rng, n_swaps):
    """Randomize a binary matrix keeping row and column sums (checkerboard swaps)."""
    M = M.copy()
    r, c = M.shape
    for _ in range(n_swaps):
        i1, i2 = rng.choice(r, 2, replace=False)
        j1, j2 = rng.choice(c, 2, replace=False)
        if M[i1, j1] == M[i2, j2] == 1 and M[i1, j2] == M[i2, j1] == 0:
            M[i1, j1] = M[i2, j2] = 0
            M[i1, j2] = M[i2, j1] = 1
        elif M[i1, j1] == M[i2, j2] == 0 and M[i1, j2] == M[i2, j1] == 1:
            M[i1, j1] = M[i2, j2] = 1
            M[i1, j2] = M[i2, j1] = 0
    return M


def overlap_tests(D_mat, signs, variables, rng):
    """D_mat: animals x variables boolean departures; signs: same shape (+1/-1).
    Returns observed mean pairwise Jaccard (signed departures) and the two null p-values
    (probability that random placement gives an overlap at least as large / as small)."""
    sets = [{(v, int(signs[i, j])) for j, v in enumerate(variables) if D_mat[i, j]} for i in range(len(D_mat))]
    obs = pairwise_jaccard(sets)
    n_var = len(variables)
    uni, mar = [], []
    for _ in range(N_NULL):
        s_u = []
        for i in range(len(D_mat)):
            cols = rng.choice(n_var, D_mat[i].sum(), replace=False)
            s_u.append({(variables[j], int(rng.choice([-1, 1]))) for j in cols})
        uni.append(pairwise_jaccard(s_u))
    for _ in range(N_NULL // 5):
        M = margin_swaps(D_mat.astype(int), rng, 200)
        # keep each variable's sign pattern: signs drawn from the observed signs of that variable
        s_m = []
        for i in range(len(M)):
            s = set()
            for j in np.where(M[i])[0]:
                obs_signs = signs[D_mat[:, j], j]
                s.add((variables[j], int(rng.choice(obs_signs)) if len(obs_signs) else 1))
            s_m.append(s)
        mar.append(pairwise_jaccard(s_m))
    uni, mar = np.array(uni), np.array(mar)
    return dict(overlap_observed=obs, overlap_uniform_mean=np.nanmean(uni),
                p_more_overlap_uniform=(np.sum(uni >= obs - 1e-12) + 1) / (len(uni) + 1),
                p_less_overlap_uniform=(np.sum(uni <= obs + 1e-12) + 1) / (len(uni) + 1),
                overlap_margins_mean=np.nanmean(mar),
                p_more_overlap_margins=(np.sum(mar >= obs - 1e-12) + 1) / (len(mar) + 1),
                p_less_overlap_margins=(np.sum(mar <= obs + 1e-12) + 1) / (len(mar) + 1))


# ---------------------------------------------------------------- main
def main():
    df = D.load_data()
    rng = np.random.default_rng(C.SEED_PERMUTATION + 20)
    names = list(C.VARIABLES)
    labels = [C.VARIABLES[v] for v in names]
    ctrl_all, hfd = D.group_ids(df, C.CONTROL), D.group_ids(df, C.HFD)
    ids, excluded = D.analysis_groups(df)
    ctrl = ids[C.CONTROL]

    # ---------------- Part A: leave-one-out ----------------
    animals = ctrl + hfd
    rows = []
    for name, augment, between in [("measured", False, False), ("augmented_between", True, True)]:
        rec = N.make_records(df, animals, augment=augment, rng=np.random.default_rng(C.SEED_AUGMENTATION))
        F = N.fold_changes(rec)
        reps = C.N_REPLICATES + 1 if augment else 1
        animal_of = np.repeat(np.array(animals), reps)
        for t in C.POST_TIMES:
            A_all = N.multilayer(F[t], F[t].std(ddof=C.SD_DDOF))
            for rc in ctrl:
                for rh in hfd:
                    m1 = [a for a in ctrl if a != rc]
                    m2 = [a for a in hfd if a != rh]
                    obs, p = exact_test(A_all, animal_of, m1, m2, between)
                    rows.append(dict(data=name, time=t, removed_control=rc, removed_hfd=rh,
                                     d_links=obs[0], p_links=p[0], d_J=obs[1], p_J=p[1], d_S=obs[2], p_S=p[2]))
            print(f"leave-one-out {name} {t} done", flush=True)
    LOO = pd.DataFrame(rows)
    LOO.to_csv(C.RESULTS_DIR / "individual_leave_one_out.csv", index=False, float_format="%.5f")

    # ---------------- Part B: departure profiles ----------------
    allids = df["Rabbit_ID"].to_list()
    F_all = N.fold_changes(N.make_records(df, allids, augment=False))
    zrows, summ = [], []
    Zt = {}
    for t in C.POST_TIMES:
        X = F_all[t].copy()
        X.index = X.index.astype(int)
        Z = {}
        for a in allids:
            ref = [c for c in ctrl_all if c != a]
            Z[a] = (X.loc[a] - X.loc[ref].mean()) / X.loc[ref].std(ddof=1)
        Z = pd.DataFrame(Z).T[names]
        Zt[t] = Z
        for a in allids:
            for v in names:
                zrows.append(dict(time=t, rabbit=a, group=C.CONTROL if a in ctrl_all else C.HFD,
                                  variable=C.VARIABLES[v], z=Z.loc[a, v]))
        for g, members in [(C.HFD, hfd), (C.CONTROL, ctrl_all)]:
            Dm = (Z.loc[members].abs() > Z_DEPARTURE).to_numpy()
            Sg = np.sign(Z.loc[members]).to_numpy()
            per_var = Dm.sum(axis=0)
            core = [labels[j] for j in np.where(per_var >= CORE_MIN)[0]] if g == C.HFD else []
            noncore = np.array([labels[j] not in core for j in range(len(names))])
            row = dict(time=t, group=g, n_animals=len(members), threshold=Z_DEPARTURE,
                       departures_per_animal=";".join(map(str, Dm.sum(axis=1))),
                       shared_core=";".join(core), n_core=len(core),
                       variables_with_any_departure=int((per_var > 0).sum()),
                       noncore_variables_with_any_departure=int(((per_var > 0) & noncore).sum()),
                       noncore_departures=int(Dm[:, noncore].sum()),
                       noncore_departures_unique_to_one_animal=int(((per_var == 1) & noncore).sum()),
                       noncore_departures_shared_by_le2=int(Dm[:, (per_var <= 2) & noncore].sum()))
            if Dm[:, noncore].sum() > 0:
                row.update(overlap_tests(Dm[:, noncore], Sg[:, noncore],
                                         [labels[j] for j in np.where(noncore)[0]], rng))
            summ.append(row)
    pd.DataFrame(zrows).to_csv(C.RESULTS_DIR / "individual_zscores.csv", index=False, float_format="%.3f")
    SUM = pd.DataFrame(summ)
    SUM.to_csv(C.RESULTS_DIR / "individual_departures_summary.csv", index=False, float_format="%.4f")

    # ---------------- Part C: isolation in the network ----------------
    rec = N.make_records(df, animals, augment=False)
    F = N.fold_changes(rec)
    iso_rows = []
    iso_sets = {}
    for t in C.POST_TIMES:
        A = N.multilayer(F[t], F[t].std(ddof=C.SD_DDOF))
        lab = np.array(animals)
        for g, members in [(C.CONTROL, ctrl), (C.HFD, hfd)]:
            idx = np.where(np.isin(lab, members))[0]
            Ag = A[:, idx][:, :, idx]
            deg = Ag.sum(axis=2)                                  # layers x animals
            for k, a in enumerate(lab[idx]):
                iso = [labels[j] for j in np.where(deg[:, k] == 0)[0]]
                iso_sets[(t, g, a)] = set(iso)
                iso_rows.append(dict(time=t, group=g, rabbit=int(a), n_isolated_layers=len(iso),
                                     isolated_layers=";".join(iso), total_links=int(deg[:, k].sum())))
    ISO = pd.DataFrame(iso_rows)
    ISO.to_csv(C.RESULTS_DIR / "individual_isolation.csv", index=False)
    iso_summary = []
    for t in C.POST_TIMES:
        for g, members in [(C.CONTROL, ctrl), (C.HFD, hfd)]:
            sets = [iso_sets[(t, g, a)] for a in members]
            cnt = pd.Series([v for s in sets for v in s]).value_counts()
            iso_summary.append(dict(time=t, group=g, total_isolations=sum(len(s) for s in sets),
                                    layers_with_any_isolation=len(cnt),
                                    isolations_in_layers_shared_by_le2=int(cnt[cnt <= 2].sum()) if len(cnt) else 0,
                                    mean_pairwise_jaccard=pairwise_jaccard(sets)))
    ISOS = pd.DataFrame(iso_summary)
    ISOS.to_csv(C.RESULTS_DIR / "individual_isolation_summary.csv", index=False, float_format="%.3f")

    # ---------------- Part D: similarity within and between batches ----------------
    coh = []
    F15 = N.fold_changes(N.make_records(df, allids, augment=False))
    for t in C.POST_TIMES:
        X = F15[t]
        A = N.multilayer(X, X.std(ddof=C.SD_DDOF))
        for g in C.GROUPS:
            mem = D.group_ids(df, g)
            idx = [allids.index(a) for a in mem]
            low = np.array([a <= C.BATCH_1_MAX_ID for a in mem])
            Ag = A[:, idx][:, :, idx].sum(axis=0)
            pr = list(itertools.combinations(range(len(mem)), 2))

            def stat(lab):
                w = [Ag[i, j] for i, j in pr if lab[i] == lab[j]]
                b = [Ag[i, j] for i, j in pr if lab[i] != lab[j]]
                return np.mean(w), np.mean(b)
            w, b = stat(low)
            null = np.array([np.subtract(*stat(rng.permutation(low))) for _ in range(5000)])
            coh.append(dict(time=t, group=g, shared_layers_same_batch=w, shared_layers_different_batch=b,
                            p_one_sided=(np.sum(null >= w - b - 1e-12) + 1) / (len(null) + 1)))
    COH = pd.DataFrame(coh)
    COH.to_csv(C.RESULTS_DIR / "individual_batch_check.csv", index=False, float_format="%.4f")

    # ---------------- figures ----------------
    order = ctrl_all + hfd
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), sharey=True)
    for ax, t in zip(axes, C.POST_TIMES):
        Z = Zt[t].loc[order]
        M = np.clip(Z.to_numpy(), -6, 6)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if abs(Z.iloc[i, j]) > Z_DEPARTURE:
                    ax.plot(j, i, marker="o", ms=4, mfc="none", mec="black", mew=1)
        ax.axhline(len(ctrl_all) - 0.5, color="black", lw=2)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f"{'C' if a in ctrl_all else 'H'} {a}" for a in order])
        ax.tick_params(top=False, right=False)
        ax.set_title(t.replace("d", " days"), fontsize=14)
    fig.colorbar(im, ax=axes, shrink=0.6, label="z-score of the fold change relative to controls (clipped at ±6)")
    fig.savefig(C.FIGURES_DIR / "fig_individual_profiles.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for i, name in enumerate(["measured", "augmented_between"]):
        for j, (m, lab) in enumerate([("links", "Δ fraction of links"), ("J", r"Δ $J_{average}$"),
                                      ("S", r"Δ $\langle S\rangle$")]):
            ax = axes[i, j]
            for k, t in enumerate(C.POST_TIMES):
                d = LOO[(LOO.data == name) & (LOO.time == t)]
                x = k + np.linspace(-0.3, 0.3, len(d))
                sig = d[f"p_{m}"] < 0.05
                ax.scatter(x[sig], d[f"d_{m}"][sig], s=14, color="tab:blue", label="p < 0.05" if k == 0 else None)
                ax.scatter(x[~sig], d[f"d_{m}"][~sig], s=14, color="tab:red", label="p ≥ 0.05" if k == 0 else None)
                r34 = d.removed_hfd == 34
                ax.scatter(x[r34], d[f"d_{m}"][r34], s=40, facecolor="none", edgecolor="black",
                           label="rabbit 34 removed" if k == 0 else None)
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["30 days", "60 days"])
            ax.set_ylabel(lab + " (control − HFD+C)")
            ax.set_title(name, fontsize=11)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
            P.panel_label(ax, 3 * i + j, x=0.06, y=0.9, size=12)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS7_leave_one_out.png", dpi=170)
    plt.close(fig)

    # ---------------- report ----------------
    pd.set_option("display.width", 250)
    agg = LOO.groupby(["data", "time"]).agg(
        **{f"{m}_n_sig": (f"p_{m}", lambda x: int((x < 0.05).sum())) for m in ["links", "J", "S"]},
        **{f"{m}_dmin": (f"d_{m}", "min") for m in ["links", "J", "S"]})
    print(agg.to_string(float_format=lambda x: f"{x:.3f}"))
    r34 = LOO[LOO.removed_hfd == 34].groupby(["data", "time"])[["p_links", "p_J", "p_S"]].agg(["min", "max"])
    print("\nrabbit 34 removed:\n", r34.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n", SUM.drop(columns=["threshold"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n", ISOS.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n", COH.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n", ISO[ISO.group == C.HFD][["time", "rabbit", "n_isolated_layers", "isolated_layers"]].to_string(index=False))


if __name__ == "__main__":
    main()
