"""Degree-preserving rewiring null model (Supplementary Section S7.3, Table S4).

For the observed networks (augmented and measured data; representative
excluded control animal), every layer is rewired independently by double-edge
swaps (N_SWAPS_PER_EDGE swaps attempted per link) N_REWIRINGS times. For each
realization the average Jaccard index and the mean entropy are recomputed.

Three data sets are analysed:
  measured           measured data only (7 nodes per network)
  augmented          augmented data, all links
  augmented_between  augmented data, links between records of different animals
                     only: links between replicates of the same animal (which
                     appear in almost every layer and therefore inflate the
                     Jaccard index) are removed before computing the Jaccard
                     index, and they are kept out of the rewiring.

Outputs
  rewiring_summary.csv     observed vs rewired metrics per data set, group and time
  rewiring_pairs.csv       Jaccard index of every pair of layers: observed, rewired mean, z
  figS_rewiring_jaccard.png  Jaccard heat maps of one rewired realization (augmented data)
"""
import _setup  # noqa: F401
import time

import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import networks as N
from netphys import plotting as P
from netphys import rewiring as RW


def main():
    df = D.load_data()
    ids, excluded = D.analysis_groups(df)
    animals = ids[C.CONTROL] + ids[C.HFD]
    print(f"Excluded control animal: rabbit {excluded}")
    rec_aug = N.make_records(df, animals, augment=True, rng=np.random.default_rng(C.SEED_AUGMENTATION))
    rec = {"measured": N.make_records(df, animals, augment=False), "augmented": rec_aug,
           "augmented_between": rec_aug}
    rng = np.random.default_rng(C.SEED_REWIRING)
    summary, pairs, example = [], [], {}
    iu = np.triu_indices(len(C.VARIABLES), 1)
    for name, R in rec.items():
        res = N.analyse(N.fold_by_group(R, ids))
        for (g, t), r in res.items():
            t0 = time.time()
            A = r["A"]
            fixed = None
            within = 0.0
            if name != "measured":
                animal = np.array([lab.split("#")[0] for lab in N.fold_by_group(R, ids)[g][t].index])
                same = animal[:, None] == animal[None, :]
                within = N.n_links(A & same).sum() / N.n_links(A).sum()
            if name == "augmented":
                # all links, including those between replicates of the same animal
                J = N.jaccard_matrix(A)
                r = dict(r, j_avg=N.jaccard_average(J), jaccard=pd.DataFrame(J))
            if name == "augmented_between":
                fixed = same
                A = A & ~fixed
                J = N.jaccard_matrix(A)
                r = dict(r, A=A, j_avg=N.jaccard_average(J), jaccard=pd.DataFrame(J),
                         vne=pd.Series(N.von_neumann_entropy(A)))
            density = N.n_links(A) / (A.shape[1] * (A.shape[1] - 1) / 2)
            J_indep = np.mean([RW.expected_jaccard_independent(density[a], density[b]) for a, b in zip(*iu)])
            J_obs_pairs = r["jaccard"].to_numpy()[iu]
            J_sims, S_sims, rates, pair_sims = [], [], [], []
            for k in range(C.N_REWIRINGS):
                Ar, rate = RW.rewire_multilayer(res[(g, t)]["A"], C.N_SWAPS_PER_EDGE, rng, fixed)
                if fixed is not None:
                    Ar = Ar & ~fixed
                Jr = N.jaccard_matrix(Ar)
                J_sims.append(N.jaccard_average(Jr))
                S_sims.append(N.von_neumann_entropy(Ar).mean())
                pair_sims.append(np.nan_to_num(Jr[iu], nan=0.0))
                rates.append(rate)
                if k == 0 and name == "augmented":
                    example[(g, t)] = dict(jaccard=pd.DataFrame(Jr, index=list(C.VARIABLES), columns=list(C.VARIABLES)),
                                           j_avg=J_sims[-1])
            J_sims, S_sims, pair_sims = np.array(J_sims), np.array(S_sims), np.array(pair_sims)
            summary.append(dict(data=name, group=g, time=t, J_observed=r["j_avg"], J_rewired_mean=J_sims.mean(),
                                J_rewired_sd=J_sims.std(ddof=1), J_excess=r["j_avg"] - J_sims.mean(),
                                J_z=(r["j_avg"] - J_sims.mean()) / J_sims.std(ddof=1),
                                J_p_greater=(1 + (J_sims >= r["j_avg"]).sum()) / (len(J_sims) + 1),
                                J_independent_layers=J_indep,
                                S_observed=r["vne"].mean(), S_rewired_mean=S_sims.mean(), S_rewired_sd=S_sims.std(ddof=1),
                                swap_acceptance=np.mean(rates), within_animal_link_share=within))
            names = list(C.VARIABLES.values())
            pm, ps = pair_sims.mean(axis=0), pair_sims.std(axis=0, ddof=1)
            for k, (a, b) in enumerate(zip(*iu)):
                pairs.append(dict(data=name, group=g, time=t, layer_1=names[a], layer_2=names[b],
                                  J_observed=np.nan_to_num(J_obs_pairs[k]), J_rewired_mean=pm[k], J_rewired_sd=ps[k],
                                  z=(np.nan_to_num(J_obs_pairs[k]) - pm[k]) / ps[k] if ps[k] > 0 else np.nan))
            print(f"  {name:9s} {g:7s} {t}: done in {time.time() - t0:.0f} s")
    s = pd.DataFrame(summary)
    s.to_csv(C.RESULTS_DIR / "rewiring_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(pairs).to_csv(C.RESULTS_DIR / "rewiring_pairs.csv", index=False, float_format="%.4f")
    P.jaccard_figure(example, C.GROUPS, C.FIGURES_DIR / "figS_rewiring_jaccard_augmented.png")
    cols = ["data", "group", "time", "J_observed", "J_rewired_mean", "J_excess", "J_z", "J_p_greater",
            "S_observed", "S_rewired_mean", "within_animal_link_share"]
    print(s[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
