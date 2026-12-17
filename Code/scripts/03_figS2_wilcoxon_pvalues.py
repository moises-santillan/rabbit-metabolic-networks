"""Supplementary Fig. S2: univariate p-values.
(a) all animals, (b) control, (c) HFD+C: Wilcoxon signed-rank between time points;
(d) control vs HFD+C at each time point: Wilcoxon rank-sum (Mann-Whitney U).
Cells are red when p < 0.05/3 (Bonferroni threshold for three comparisons)."""
import _setup  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

import config as C
from netphys import data as D
from netphys import plotting as P
from netphys import stats as S
from netphys.plotting import plt

PAIRS = [("0d", "30d"), ("0d", "60d"), ("30d", "60d")]
ORDER = ["Urea", "HDL_C", "Glucose", "Ca", "Triglycerides", "Globulins", "Body_weight", "K", "CK", "Creatinine",
         "P", "Anion_gap", "SID", "Total_protein", "AP", "Na", "Total_cholesterol", "ALT", "AST", "LDL_C",
         "Albumin", "Cl"]


def main():
    df = D.load_data()
    threshold = C.ALPHA / 3
    panels, rows = {}, []
    for name, sub in [("All", df), (C.CONTROL, df[df.Group == C.CONTROL]), (C.HFD, df[df.Group == C.HFD])]:
        P_ = pd.DataFrame(index=ORDER, columns=[f"{a} vs {b}" for a, b in PAIRS], dtype=float)
        for v in ORDER:
            for a, b in PAIRS:
                P_.loc[v, f"{a} vs {b}"] = S.wilcoxon_signed_rank(sub[D.column(df, v, a)], sub[D.column(df, v, b)])
        panels[name] = P_
    Pd = pd.DataFrame(index=ORDER, columns=list(C.TIMES), dtype=float)
    for v in ORDER:
        for t in C.TIMES:
            Pd.loc[v, t] = S.wilcoxon_rank_sum(df.loc[df.Group == C.CONTROL, D.column(df, v, t)],
                                               df.loc[df.Group == C.HFD, D.column(df, v, t)])
    panels["Control vs HFD+C"] = Pd
    for name, P_ in panels.items():
        for v in ORDER:
            for c in P_.columns:
                rows.append(dict(panel=name, variable=C.VARIABLES[v], comparison=c, p=P_.loc[v, c]))
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "figS2_wilcoxon_pvalues.csv", index=False, float_format="%.4f")

    titles = ["All individuals at\ndifferent period", "Control individuals at\ndifferent period",
              "HFD+C individuals at\ndifferent period", "Control vs HFD+C at\nthe same period"]
    cmap = ListedColormap(["red", "green"])
    fig, axes = plt.subplots(1, 4, figsize=(16, 13), sharey=True)
    for k, (ax, (name, P_)) in enumerate(zip(axes, panels.items())):
        M = P_.to_numpy(float)
        ax.imshow((M >= threshold).astype(int), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.4f}", ha="center", va="center", fontsize=11)
        ax.set_xticks(range(M.shape[1]))
        labels = ["00d" if c == "0d" else c.replace("0d vs", "00d vs", 1) if c.startswith("0d") else c
                  for c in P_.columns]
        ax.set_xticklabels(labels, rotation=90 if k < 3 else 0)
        ax.set_yticks(range(len(ORDER)))
        ax.set_yticklabels([C.VARIABLES[v] for v in ORDER])
        ax.set_title(titles[k], fontsize=14)
        ax.tick_params(top=False, right=False)
        P.panel_label(ax, k, x=0.03, y=1.0, size=14)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS2_wilcoxon_pvalues.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
