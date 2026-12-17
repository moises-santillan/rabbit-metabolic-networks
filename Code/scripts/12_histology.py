"""Response types and liver histology at 60 days (main text Fig. 4; Supplementary Section S10).

Histology at 60 days (steatosis and lobular inflammation 0-3, hepatocellular
ballooning 0-2, fibrosis 0-4, atherosclerosis 0-6) is read from Data/histology.csv.
All control animals score 0, so the analysis is done within the HFD+C group
(7 animals; atherosclerosis is missing for rabbit 10).

Part A - Per-animal predictors at 30 days (measured fold changes; layers built
over all 15 animals with the pooled-SD rule):
  network
    links_to_controls     fraction of possible links (22 layers x 8 controls) to control animals
    normal_layers         layers in which the animal is linked to at least one control
    links_within_hfd      fraction of possible links to the other HFD+C animals
  conventional (baseline)
    distance_to_controls  Euclidean distance to the control mean, in pooled-SD units
    n_departures          number of variables with |z| > 3 relative to the controls
    fc_total_cholesterol, fc_ldl, fc_triglycerides   fold changes of the lipids
Each predictor is correlated (Spearman) with each histological score and with
a liver composite (steatosis + inflammation + ballooning + fibrosis); exact
p-values over all permutations of the animals (5040, or 720 with n = 6).

Part B - Response types at 60 days (step 2).
  Types are obtained by average-linkage clustering of the signed departure sets
  outside the shared core (distance = 1 - Jaccard, cut at 0.75). The histology
  of the types is compared, and it is tested whether animals of the same type
  were already more similar at 30 days (layers shared per pair, exact test over
  all assignments of the type labels).

Also draws Fig. 4 of the manuscript: z-scores of every animal relative to the
controls at 30 and 60 days, HFD+C animals ordered by response type and
labelled with their steatosis score.

Outputs: fig4_individual_profiles.png, histology.csv, histology_predictors.csv, histology_correlations.csv,
histology_types.csv, fig_histology.png
"""
import _setup  # noqa: F401
import itertools

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import config as C
from netphys import data as D
from netphys import networks as N
from netphys.plotting import plt

HISTO_COLUMNS = {"Atherosclerosis_60d": "atherosclerosis", "Steatosis_60d": "steatosis",
                 "Inflammation_60d": "inflammation", "Ballooning_60d": "ballooning", "Fibrosis_60d": "fibrosis"}
OUTCOMES = ["steatosis", "fibrosis", "atherosclerosis", "liver_composite"]
Z_DEPARTURE = 3.0
CORE_MIN = 6
TYPE_CUT = 0.75


def load_histology():
    x = pd.read_csv(C.HISTOLOGY_FILE)
    h = x[["Rabbit_ID"] + list(HISTO_COLUMNS)].rename(columns={"Rabbit_ID": "rabbit", **HISTO_COLUMNS})
    h["rabbit"] = h["rabbit"].astype(int)
    h["liver_composite"] = h[["steatosis", "inflammation", "ballooning", "fibrosis"]].sum(axis=1, min_count=4)
    return h.set_index("rabbit")


def exact_spearman(x, y):
    """Spearman rho and exact two-sided permutation p-value (all permutations of y)."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    rho = stats.spearmanr(x, y)[0]
    if np.isnan(rho):
        return rho, np.nan, int(ok.sum())
    null = np.array([stats.spearmanr(x, np.array(p))[0] for p in itertools.permutations(y)])
    null = np.nan_to_num(null)
    return rho, float((np.abs(null) >= abs(rho) - 1e-12).mean()), int(ok.sum())


def main():
    df = D.load_data()
    H = load_histology()
    H.to_csv(C.RESULTS_DIR / "histology.csv", float_format="%.0f")
    allids = df["Rabbit_ID"].to_list()
    ctrl, hfd = D.group_ids(df, C.CONTROL), D.group_ids(df, C.HFD)
    F = N.fold_changes(N.make_records(df, allids, augment=False))
    for t in F:
        F[t].index = F[t].index.astype(int)
    names = list(C.VARIABLES)

    # ---------------- Part A: predictors at 30 days ----------------
    t = "30d"
    X = F[t]
    sd = X.std(ddof=C.SD_DDOF)
    A = N.multilayer(X, sd)                                   # 22 x 15 x 15
    pos = {a: i for i, a in enumerate(allids)}
    ci = [pos[a] for a in ctrl]
    preds = []
    for a in hfd:
        i = pos[a]
        others = [pos[b] for b in hfd if b != a]
        z = (X.loc[a] - X.loc[ctrl].mean()) / X.loc[ctrl].std(ddof=1)
        preds.append(dict(
            rabbit=a,
            links_to_controls=A[:, i, ci].sum() / (A.shape[0] * len(ci)),
            normal_layers=int((A[:, i, ci].sum(axis=1) > 0).sum()),
            links_within_hfd=A[:, i, others].sum() / (A.shape[0] * len(others)),
            distance_to_controls=float(np.sqrt((((X.loc[a] - X.loc[ctrl].mean()) / sd) ** 2).sum())),
            n_departures=int((z.abs() > Z_DEPARTURE).sum()),
            fc_total_cholesterol=X.loc[a, "Total_cholesterol"], fc_ldl=X.loc[a, "LDL_C"],
            fc_triglycerides=X.loc[a, "Triglycerides"]))
    Pr = pd.DataFrame(preds).set_index("rabbit")
    Pr.to_csv(C.RESULTS_DIR / "histology_predictors.csv", float_format="%.4f")

    rows = []
    for p in Pr.columns:
        for o in OUTCOMES:
            rho, pv, n = exact_spearman(Pr[p].to_numpy(float), H.loc[hfd, o].to_numpy(float))
            rows.append(dict(predictor=p, kind="network" if p in ("links_to_controls", "normal_layers",
                                                                  "links_within_hfd") else "conventional",
                             outcome=o, n=n, spearman_rho=rho, p_exact=pv))
    R = pd.DataFrame(rows)
    R.to_csv(C.RESULTS_DIR / "histology_correlations.csv", index=False, float_format="%.4f")

    # ---------------- Part B: response types at 60 days ----------------
    t = "60d"
    X60 = F[t]
    Z = pd.DataFrame({a: (X60.loc[a] - X60.loc[ctrl].mean()) / X60.loc[ctrl].std(ddof=1) for a in hfd}).T[names]
    dep = Z.abs() > Z_DEPARTURE
    core = dep.columns[dep.sum() >= CORE_MIN]
    sets = {a: {(v, int(np.sign(Z.loc[a, v]))) for v in names if dep.loc[a, v] and v not in core} for a in hfd}
    Dm = np.zeros((len(hfd), len(hfd)))
    for i, j in itertools.combinations(range(len(hfd)), 2):
        u = sets[hfd[i]] | sets[hfd[j]]
        Dm[i, j] = Dm[j, i] = 1 - (len(sets[hfd[i]] & sets[hfd[j]]) / len(u) if u else 0)
    cl = fcluster(linkage(squareform(Dm), method="average"), t=TYPE_CUT, criterion="distance")
    types = pd.Series(cl, index=hfd, name="type")
    T = H.loc[hfd].join(types)
    T.to_csv(C.RESULTS_DIR / "histology_types.csv", float_format="%.0f")

    # histology of the largest type vs the rest (exact Mann-Whitney)
    type_tests = []
    sizes = types.value_counts()
    for ty in sizes[sizes >= 2].index:
        inn, out = T[T.type == ty], T[T.type != ty]
        for o in OUTCOMES:
            a, b = inn[o].dropna(), out[o].dropna()
            p = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue \
                if len(a) and len(b) else np.nan
            type_tests.append(dict(type=int(ty), members=";".join(map(str, inn.index)), outcome=o,
                                   median_in=a.median(), median_out=b.median(), p_exact=p))
    # exact probability that the animals with the highest steatosis score are exactly one type
    top = set(T.index[T.steatosis == T.steatosis.max()])
    match = [ty for ty in sizes.index if set(types.index[types == ty]) == top]
    p_top = 1 / len(list(itertools.combinations(hfd, len(top)))) if match else np.nan

    # were animals of the same 60-day type already more similar at 30 days?
    A30 = N.multilayer(F["30d"], F["30d"].std(ddof=C.SD_DDOF))
    hi = [pos[a] for a in hfd]
    shared = A30[:, hi][:, :, hi].sum(axis=0)

    def same_minus_diff(lab):
        s = [shared[i, j] for i, j in itertools.combinations(range(len(hfd)), 2) if lab[i] == lab[j]]
        d = [shared[i, j] for i, j in itertools.combinations(range(len(hfd)), 2) if lab[i] != lab[j]]
        return np.mean(s) - np.mean(d), np.mean(s), np.mean(d)
    obs, s_mean, d_mean = same_minus_diff(types.to_numpy())
    null = np.array([same_minus_diff(np.array(p))[0] for p in set(itertools.permutations(types.to_numpy()))])
    p_early = float((null >= obs - 1e-12).mean())
    early = dict(shared_layers_30d_same_type=s_mean, shared_layers_30d_different_type=d_mean,
                 p_exact_one_sided=p_early, n_assignments=len(null))
    pd.DataFrame(type_tests).to_csv(C.RESULTS_DIR / "histology_type_tests.csv", index=False, float_format="%.4f")
    pd.DataFrame([early]).to_csv(C.RESULTS_DIR / "histology_types_early_signal.csv", index=False,
                                 float_format="%.4f")

    # ---------------- figure ----------------
    show = ["links_to_controls", "normal_layers", "distance_to_controls", "fc_total_cholesterol"]
    fig, axes = plt.subplots(len(OUTCOMES), len(show), figsize=(15, 13))
    colours = {ty: c for ty, c in zip(sorted(types.unique()), ["tab:blue", "tab:orange", "tab:green", "tab:purple"])}
    for i, o in enumerate(OUTCOMES):
        for j, p in enumerate(show):
            ax = axes[i, j]
            for a in hfd:
                ax.scatter(Pr.loc[a, p], H.loc[a, o], color=colours[types[a]], s=50)
                ax.annotate(str(a), (Pr.loc[a, p], H.loc[a, o]), fontsize=8, xytext=(3, 3),
                            textcoords="offset points")
            r = R[(R.predictor == p) & (R.outcome == o)].iloc[0]
            ax.set_title(f"ρ = {r.spearman_rho:.2f}, p = {r.p_exact:.3f}", fontsize=10)
            if i == len(OUTCOMES) - 1:
                ax.set_xlabel(p.replace("_", " ") + " (30 days)")
            if j == 0:
                ax.set_ylabel(o.replace("_", " ") + " (60 days)")
    fig.suptitle("HFD+C animals; colours: response types at 60 days", fontsize=12)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_histology.png", dpi=150)
    plt.close(fig)

    # ---------------- Fig. 4: individual profiles ----------------
    type_names = {}
    for ty in types.unique():
        mem = list(types.index[types == ty])
        if len(mem) == 1:
            type_names[ty] = "singular"
        else:
            lipid = {"Triglycerides", "LDL_C", "HDL_C"}
            hits = sum(dep.loc[a, v] for a in mem for v in lipid)
            type_names[ty] = "lipid" if hits >= len(mem) else "protein/renal"
    order_h = sorted(hfd, key=lambda a: (["lipid", "protein/renal", "singular"].index(type_names[types[a]]), a))
    order = ctrl + order_h
    labels = [C.VARIABLES[v] for v in names]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), sharey=True)
    for k, (ax, t) in enumerate(zip(axes, C.POST_TIMES)):
        Xt = F[t]
        Zt = {}
        for a in allids:
            ref = [c for c in ctrl if c != a]
            Zt[a] = (Xt.loc[a] - Xt.loc[ref].mean()) / Xt.loc[ref].std(ddof=1)
        Zt = pd.DataFrame(Zt).T.loc[order, names]
        im = ax.imshow(np.clip(Zt.to_numpy(), -6, 6), cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
        for i in range(Zt.shape[0]):
            for j in range(Zt.shape[1]):
                if abs(Zt.iloc[i, j]) > Z_DEPARTURE:
                    ax.plot(j, i, marker="o", ms=4, mfc="none", mec="black", mew=1)
        ax.axhline(len(ctrl) - 0.5, color="black", lw=2)
        b = len(ctrl)
        for ty in ["lipid", "protein/renal"]:
            b += sum(type_names[types[a]] == ty for a in order_h)
            ax.axhline(b - 0.5, color="black", lw=0.8, ls="--")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f"Control {a}" if a in ctrl else
                            f"HFD+C {a} ({type_names[types[a]]}; steatosis {int(H.loc[a, 'steatosis'])})"
                            for a in order], fontsize=10)
        ax.tick_params(top=False, right=False)
        ax.set_title(t.replace("d", " days"), fontsize=14)
        ax.text(-0.02, 1.03, "ab"[k], transform=ax.transAxes, fontsize=16, fontweight="bold")
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, label="z-score relative to the controls (clipped at ±6)")
    fig.savefig(C.FIGURES_DIR / "fig4_individual_profiles.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(H.to_string())
    print("\n", Pr.round(3).to_string())
    print("\n", R.pivot(index="predictor", columns="outcome", values="spearman_rho").round(2).to_string())
    print("\n", R.pivot(index="predictor", columns="outcome", values="p_exact").round(3).to_string())
    print("\ntypes:", types.to_dict(), " core:", list(core))
    print(pd.DataFrame(type_tests).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"highest steatosis animals {sorted(top)} form one type: {bool(match)}; exact p = {p_top:.4f}")
    print("early signal:", {k: round(v, 3) if isinstance(v, float) else v for k, v in early.items()})


if __name__ == "__main__":
    main()
