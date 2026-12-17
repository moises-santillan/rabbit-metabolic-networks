"""Batches of animals (Supplementary Section S11).

Rabbits with ID <= config.BATCH_1_MAX_ID arrived on one date and their blood
samples were analysed in one run; the other rabbits arrived on another date
and were analysed in a second run. Arrival date and analytical run are thus
confounded and together define the batch. Both diet groups contain animals of
both batches (control 4 + 4, HFD+C 3 + 4).

Part A - Size of the batch effect.
  Batch 1 versus batch 2 (two-sided exact Mann-Whitney test per variable):
  raw values at day 0 (all 15 animals, before the diet), raw values and fold
  changes of the control animals at 30 and 60 days.

Part B - Group comparison stratified by batch.
  The exact permutation tests of the network metrics are repeated with the
  group labels permuted only within each batch, so that every split keeps the
  batch composition of the two groups. This is done for every excluded control
  animal, with the measured and with the augmented data (links and Jaccard on
  between-animal links). A batch-centred variant divides each fold change by
  the mean fold change of the control animals of the same batch before the
  networks are built.

Part C - Response types after removing the batch effect.
  The 60-day departure profiles are recomputed with z-scores relative to the
  control animals of the same batch (batch-specific mean, SD pooled within batches),
  and the HFD+C animals are clustered as in scripts/12_histology.py.

Part D - Size of the batch effect relative to the type differences.
  For each variable, the difference between the batch means of the control
  fold changes is compared with the difference between the mean fold changes
  of the two HFD+C response types (both in units of the control SD).

Outputs: batches_effect_per_variable.csv, batches_stratified_tests.csv,
batches_adjusted_types.csv, batches_effect_vs_types.csv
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
from netphys.exclusion import representative_id

Z_DEPARTURE = 3.0
CORE_MIN = 6
TYPE_CUT = 0.75
METRICS = ["links", "J", "S"]
LIPID_TYPE = [2, 8, 10]          # response types reported in the manuscript (script 12)
PROTEIN_TYPE = [34, 42, 43]


def batch_of(a):
    return 1 if a <= C.BATCH_1_MAX_ID else 2


def group_metrics(A, keep_pairs=None):
    n = A.shape[1]
    S = N.von_neumann_entropy(A).mean()
    if keep_pairs is not None:
        A = A & keep_pairs
        possible = keep_pairs[np.triu_indices(n, 1)].sum()
    else:
        possible = n * (n - 1) / 2
    links = N.n_links(A).sum() / (A.shape[0] * possible)
    J = N.jaccard_average(N.jaccard_matrix(A))
    return np.array([links, J, S])


def stratified_splits(animals, controls):
    """All assignments of the control label that keep the number of controls in each batch."""
    per_run = {}
    for r in (1, 2):
        members = [i for i, a in enumerate(animals) if batch_of(a) == r]
        k = sum(batch_of(a) == r for a in controls)
        per_run[r] = list(itertools.combinations(members, k))
    return [tuple(sorted(a + b)) for a in per_run[1] for b in per_run[2]]


def batch_centre(F, animals_of_rows, controls):
    """Divide fold changes by the mean control fold change of the same batch."""
    G = F.copy()
    batches = np.array([batch_of(a) for a in animals_of_rows])
    is_ctrl = np.isin(animals_of_rows, controls)
    for r in (1, 2):
        G.loc[batches == r] = F.loc[batches == r] / F.loc[(batches == r) & is_ctrl].mean()
    return G


def stratified_test(df, excluded, augment, between, centred):
    ids, _ = D.analysis_groups(df, excluded=excluded)
    animals = ids[C.CONTROL] + ids[C.HFD]
    rec = N.make_records(df, animals, augment=augment, rng=np.random.default_rng(C.SEED_AUGMENTATION))
    F = N.fold_changes(rec)
    reps = C.N_REPLICATES + 1 if augment else 1
    animal_of = np.repeat(np.arange(len(animals)), reps)
    animal_id = np.repeat(np.array(animals), reps)
    splits = stratified_splits(animals, ids[C.CONTROL])
    obs_split = tuple(range(len(ids[C.CONTROL])))
    out = []
    for t in C.POST_TIMES:
        X = batch_centre(F[t], animal_id, ids[C.CONTROL]) if centred else F[t]
        A_all = N.multilayer(X, X.std(ddof=C.SD_DDOF))
        diffs = []
        for s in splits:
            vals = []
            for grp in (np.array(s), np.setdiff1d(np.arange(len(animals)), s)):
                rows = np.where(np.isin(animal_of, grp))[0]
                A = A_all[:, rows][:, :, rows]
                keep = None
                if between:
                    a = animal_of[rows]
                    keep = a[:, None] != a[None, :]
                vals.append(group_metrics(A, keep))
            diffs.append(vals[0] - vals[1])
        diffs = np.array(diffs)
        obs = diffs[splits.index(obs_split)]
        for k, m in enumerate(METRICS):
            p = (np.abs(diffs[:, k]) >= abs(obs[k]) - 1e-12).mean()
            out.append(dict(time=t, metric=m, observed_diff=obs[k], p_stratified=p, n_splits=len(splits)))
    return out


def cluster_types(Z, hfd, names):
    dep = Z.abs() > Z_DEPARTURE
    core = list(dep.columns[dep.sum() >= CORE_MIN])
    sets = {a: {(v, int(np.sign(Z.loc[a, v]))) for v in names if dep.loc[a, v] and v not in core} for a in hfd}
    Dm = np.zeros((len(hfd), len(hfd)))
    for i, j in itertools.combinations(range(len(hfd)), 2):
        u = sets[hfd[i]] | sets[hfd[j]]
        Dm[i, j] = Dm[j, i] = 1 - (len(sets[hfd[i]] & sets[hfd[j]]) / len(u) if u else 0)
    cl = fcluster(linkage(squareform(Dm), method="average"), t=TYPE_CUT, criterion="distance")
    return pd.Series(cl, index=hfd), core, sets


def main():
    df = D.load_data()
    names = list(C.VARIABLES)
    allids = df["Rabbit_ID"].to_list()
    ctrl, hfd = D.group_ids(df, C.CONTROL), D.group_ids(df, C.HFD)
    rec = N.make_records(df, allids, augment=False)
    for t in rec:
        rec[t].index = rec[t].index.astype(int)
    F = N.fold_changes(rec)

    # ---------------- Part A ----------------
    rows = []
    sets_A = [("raw", "0d", allids)] + [(kind, t, ctrl) for t in C.POST_TIMES for kind in ("raw", "fold_change")]
    for kind, t, members in sets_A:
        X = rec[t] if kind == "raw" else F[t]
        r1 = [a for a in members if batch_of(a) == 1]
        r2 = [a for a in members if batch_of(a) == 2]
        for v in names:
            x1, x2 = X.loc[r1, v].to_numpy(float), X.loc[r2, v].to_numpy(float)
            p = stats.mannwhitneyu(x1, x2, alternative="two-sided", method="exact").pvalue
            rows.append(dict(data=kind, time=t, animals="all" if members is allids else "controls",
                             variable=C.VARIABLES[v], median_batch1=np.median(x1), median_batch2=np.median(x2),
                             p_exact=p))
    RA = pd.DataFrame(rows)
    RA.to_csv(C.RESULTS_DIR / "batches_effect_per_variable.csv", index=False, float_format="%.4f")
    sumA = RA.groupby(["data", "time", "animals"]).agg(
        n_variables=("p_exact", "size"), n_p_lt_005=("p_exact", lambda x: int((x < 0.05).sum())),
        variables_p_lt_005=("variable", lambda s: ";".join(s[RA.loc[s.index, "p_exact"] < 0.05])))
    print("Part A - batch 1 vs batch 2\n", sumA.to_string(), "\n", flush=True)

    # ---------------- Part B ----------------
    rep = representative_id(df)
    out = []
    for excl in ctrl:
        for name, augment, between, centred in [("measured", False, False, False),
                                                ("augmented_between", True, True, False),
                                                ("measured_batch_centred", False, False, True),
                                                ("augmented_between_batch_centred", True, True, True)]:
            for r in stratified_test(df, excl, augment, between, centred):
                out.append(dict(excluded_control=excl, data=name, **r))
        print(f"  stratified tests, control {excl} excluded: done", flush=True)
    RB = pd.DataFrame(out)
    RB.to_csv(C.RESULTS_DIR / "batches_stratified_tests.csv", index=False, float_format="%.5f")
    sumB = RB.groupby(["data", "time", "metric"]).agg(
        p_min=("p_stratified", "min"), p_max=("p_stratified", "max"),
        n_exclusions_p_lt_005=("p_stratified", lambda x: int((x < 0.05).sum())))
    repB = RB[RB.excluded_control == rep].set_index(["data", "time", "metric"])[
        ["observed_diff", "p_stratified", "n_splits"]]
    print(f"Part B - stratified exact tests (representative exclusion: rabbit {rep})\n",
          repB.join(sumB).to_string(float_format=lambda x: f"{x:.4f}"), "\n", flush=True)

    # ---------------- Part C ----------------
    X60 = F["60d"]
    ctrl_run = {r: [a for a in ctrl if batch_of(a) == r] for r in (1, 2)}
    resid = pd.concat([X60.loc[ctrl_run[r]] - X60.loc[ctrl_run[r]].mean() for r in (1, 2)])
    sd_within = np.sqrt((resid ** 2).sum() / (len(ctrl) - 2))
    Z_adj = pd.DataFrame({a: (X60.loc[a] - X60.loc[ctrl_run[batch_of(a)]].mean()) / sd_within
                          for a in hfd}).T[names]
    Z_orig = pd.DataFrame({a: (X60.loc[a] - X60.loc[ctrl].mean()) / X60.loc[ctrl].std(ddof=1)
                           for a in hfd}).T[names]
    rc = []
    for label, Z in [("all controls (as in the manuscript)", Z_orig), ("same-batch controls", Z_adj)]:
        types, core, sets = cluster_types(Z, hfd, names)
        groups = [sorted(types.index[types == k]) for k in sorted(types.unique())]
        for a in hfd:
            rc.append(dict(reference=label, rabbit=a, batch=batch_of(a), type=int(types[a]),
                           type_members=";".join("-".join(map(str, g)) for g in groups),
                           core=";".join(C.VARIABLES[v] for v in core),
                           departures=";".join(f"{C.VARIABLES[v]}{'+' if s > 0 else '-'}"
                                               for v, s in sorted(sets[a]))))
    RC = pd.DataFrame(rc)
    RC.to_csv(C.RESULTS_DIR / "batches_adjusted_types.csv", index=False)
    print("Part C - response types\n", RC.drop(columns=["type_members"]).to_string(index=False), "\n", flush=True)
    for label in RC.reference.unique():
        print(f"  {label}: types {RC[RC.reference == label].type_members.iloc[0]}")

    # ---------------- Part D ----------------
    sd_c = X60.loc[ctrl].std(ddof=1)
    run_gap = (X60.loc[ctrl_run[1]].mean() - X60.loc[ctrl_run[2]].mean()) / sd_c
    type_gap = (X60.loc[LIPID_TYPE].mean() - X60.loc[PROTEIN_TYPE].mean()) / sd_c
    RD = pd.DataFrame({"batch1_minus_batch2_controls_sd": run_gap, "lipid_minus_protein_type_sd": type_gap})
    RD.index = [C.VARIABLES[v] for v in RD.index]
    RD["ratio_abs"] = RD.lipid_minus_protein_type_sd.abs() / RD.batch1_minus_batch2_controls_sd.abs()
    RD.to_csv(C.RESULTS_DIR / "batches_effect_vs_types.csv", float_format="%.3f")
    print("\nPart D - 60-day gaps in control-SD units\n", RD.round(2).to_string())


if __name__ == "__main__":
    main()
