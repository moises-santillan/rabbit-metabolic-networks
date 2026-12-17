"""Multilayer similarity networks: observed networks and null models.

Reproduces
  * main text: connectivity (number of links), average Jaccard index,
    mean entropy (Results), Fig. 2, Fig. 3 and Table 2;
  * Supplementary Figs. S8-S15 and Supplementary Table S3.

Conditions
  observed_raw      measured data only (7 animals per group)
  observed_aug      augmented data (7 animals x 6 records = 42 nodes)
  shuffled_raw      group labels permuted among the 14 animals, measured data
  shuffled_aug      same permutation, augmented data
  zrescaled_aug     variance equalization (z-score within group), augmented data
"""
import _setup  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import networks as N
from netphys import plotting as P

OUT, FIG = C.RESULTS_DIR, C.FIGURES_DIR


def main():
    df = D.load_data()
    ids, excluded = D.analysis_groups(df)
    animals = ids[C.CONTROL] + ids[C.HFD]
    print(f"Excluded control animal: rabbit {excluded}")

    # Records: measured only, and augmented (one draw used for every condition)
    rec_raw = N.make_records(df, animals, augment=False)
    rec_aug = N.make_records(df, animals, augment=True, rng=np.random.default_rng(C.SEED_AUGMENTATION))

    # Group-label permutation among the 14 animals (pseudo-groups of 7 and 7)
    perm = np.random.default_rng(C.SEED_PERMUTATION).permutation(animals)
    n1 = len(ids[C.CONTROL])
    pseudo = {"Group 1": [int(i) for i in perm[:n1]], "Group 2": [int(i) for i in perm[n1:]]}

    conditions = {
        "observed_raw": N.fold_by_group(rec_raw, ids),
        "observed_aug": N.fold_by_group(rec_aug, ids),
        "shuffled_raw": N.fold_by_group(rec_raw, pseudo),
        "shuffled_aug": N.fold_by_group(rec_aug, pseudo),
    }
    conditions["zrescaled_aug"] = {g: {t: N.standardize(F) for t, F in Ft.items()}
                                   for g, Ft in conditions["observed_aug"].items()}

    rng_ci = np.random.default_rng(C.SEED_CI)
    results, bands, summaries, layers = {}, {}, [], []
    for name, F in conditions.items():
        res = N.analyse(F)
        results[name] = res
        bands[name] = N.entropy_bands(F, res, C.N_CI_SIMULATIONS, rng_ci)
        s = N.summary_table(res)
        s.insert(0, "condition", name)
        summaries.append(s)
        for (g, t), r in res.items():
            b = bands[name][(g, t)]
            for v in C.VARIABLES:
                layers.append(dict(condition=name, group=g, time=t, variable=C.VARIABLES[v],
                                   links=int(r["links"][v]), entropy=r["vne"][v],
                                   band_low=b.loc[v, "low"], band_high=b.loc[v, "high"]))
            r["jaccard"].rename(index=C.VARIABLES, columns=C.VARIABLES).to_csv(
                OUT / f"jaccard_{name}_{g.replace('+', '').replace(' ', '')}_{t}.csv", float_format="%.4f")

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(OUT / "network_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(layers).to_csv(OUT / "layer_entropy.csv", index=False, float_format="%.4f")

    # Table 2: entropy by functional block (augmented, observed)
    N.block_entropy_table(results["observed_aug"]).to_csv(OUT / "table2_entropy_by_block.csv",
                                                           index=False, float_format="%.3f")

    # Supplementary Table S3: average Jaccard index under every condition
    rows = []
    for name in ["observed_aug", "observed_raw", "shuffled_raw", "shuffled_aug", "zrescaled_aug"]:
        gs = [k[0] for k in results[name] if k[1] == "30d"]
        row = dict(condition=name, first_group=gs[0], second_group=gs[1])
        for t in C.POST_TIMES:
            a, b = (results[name][(g, t)]["j_avg"] for g in gs)
            row.update({f"J_first_{t}": a, f"J_second_{t}": b, f"deltaJ_{t}": a - b})
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "tableS3_jaccard_null_models.csv", index=False, float_format="%.3f")

    with open(OUT / "run_info.txt", "w") as f:
        f.write(f"excluded control animal: {excluded}\n")
        f.write(f"pseudo-groups: Group 1 = {pseudo['Group 1']}, Group 2 = {pseudo['Group 2']}\n")
        f.write(f"gamma = {C.GAMMA}, SD scope = {C.SD_SCOPE}, CI mode = {C.CI_MODE}\n")
        f.write(f"seeds: exclusion {C.SEED_EXCLUSION}, augmentation {C.SEED_AUGMENTATION}, "
                f"permutation {C.SEED_PERMUTATION}, CI {C.SEED_CI}\n")

    # ---------------- Figures ----------------
    obs, sh = (C.CONTROL, C.HFD), ("Group 1", "Group 2")
    ra = results["observed_aug"]
    # Fig. 3: observed (a, b) and permuted labels (c, d), augmented data
    P.vne_figure(None, None, None, FIG / "fig3_vne_augmented.png", ylim=(3.25, 3.92),
                 rows=[(ra, bands["observed_aug"], obs, P.STYLE),
                       (results["shuffled_aug"], bands["shuffled_aug"], sh, P.STYLE)])
    # Fig. 2: Jaccard, augmented data
    P.jaccard_figure(ra, obs, FIG / "fig2_jaccard_index_augmented.png")
    # Supplementary figures
    P.vne_figure(results["observed_raw"], bands["observed_raw"], obs, FIG / "figS8_vne_raw.png")
    P.jaccard_figure(results["observed_raw"], obs, FIG / "figS9_jaccard_index_raw.png")
    P.vne_figure(results["shuffled_raw"], bands["shuffled_raw"], sh, FIG / "figS10_vne_shuffled_raw.png")
    P.jaccard_figure(results["shuffled_raw"], sh, FIG / "figS11_jaccard_index_shuffled_raw.png")
    P.vne_figure(results["shuffled_aug"], bands["shuffled_aug"], sh, FIG / "figS12_vne_shuffled_augmented.png")
    P.jaccard_figure(results["shuffled_aug"], sh, FIG / "figS13_jaccard_index_shuffled_augmented.png")
    P.vne_figure(results["zrescaled_aug"], bands["zrescaled_aug"], obs, FIG / "figS14_vne_zrescaled_augmented.png",
                 style=P.STYLE_RESCALED)
    P.jaccard_figure(results["zrescaled_aug"], obs, FIG / "figS15_jaccard_index_zrescaled_augmented.png")

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
