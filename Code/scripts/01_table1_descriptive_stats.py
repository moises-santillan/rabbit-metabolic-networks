"""Table 1: medians and quartiles of every variable, within-group Wilcoxon
signed-rank tests between time points (Bonferroni, 3 comparisons) and the
group x time interaction of a permutation repeated-measures ANOVA.

Outputs
  outputs/results/table1_descriptive_stats.csv
  outputs/results/table1_rows.tex   (rows ready to paste into main.tex)
"""
import _setup  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import stats as S

PAIRS = [("0d", "30d", "a"), ("0d", "60d", "b"), ("30d", "60d", "c")]


def fmt(x):
    return f"{x:.2f}" if abs(x) < 10 else (f"{x:.1f}" if abs(x) < 1000 else f"{x:.0f}")


def main():
    df = D.load_data()
    rng = np.random.default_rng(C.SEED_PERMUTATION)
    rows, tex = [], []
    for v, label in C.VARIABLES.items():
        row = dict(variable=label, unit=D.unit(df, v))
        cells = []
        for g in C.GROUPS:
            sub = df[df["Group"] == g]
            x = {t: sub[D.column(df, v, t)].to_numpy(float) for t in C.TIMES}
            marks = {t: "" for t in C.TIMES}
            for t1, t2, letter in PAIRS:
                p = S.bonferroni(S.wilcoxon_signed_rank(x[t1], x[t2]), len(PAIRS))
                row[f"{g}_p_{t1}_vs_{t2}_bonf"] = p
                if p < C.ALPHA:
                    marks[t2] += letter
            for t in C.TIMES:
                q1, med, q3 = S.quartiles(x[t])
                row.update({f"{g}_{t}_median": med, f"{g}_{t}_q1": q1, f"{g}_{t}_q3": q3,
                            f"{g}_{t}_mark": marks[t]})
                sup = f" $^{{{','.join(marks[t])}}}$" if marks[t] else ""
                cells.append(f"\\makecell{{{fmt(med)}{sup}\\\\({fmt(q1)}--{fmt(q3)})}}")
        Y = df[[D.column(df, v, t) for t in C.TIMES]].to_numpy(float)
        F, p = S.interaction_permutation_test(Y, df["Group"].to_numpy(), C.N_INTERACTION_PERMUTATIONS, rng)
        row.update(interaction_F=F, interaction_p=p)
        p_txt = "n.s." if p >= C.ALPHA else (f"{p:.4f}" if p >= 1e-4 else "<0.0001")
        rows.append(row)
        tex.append(f"{label} ({row['unit']}) & " + " & ".join(cells) + f" & \\makecell{{{p_txt}}}\\\\")

    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS_DIR / "table1_descriptive_stats.csv", index=False, float_format="%.4g")
    (C.RESULTS_DIR / "table1_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    show = out[["variable"] + [f"{g}_{t}_median" for g in C.GROUPS for t in C.TIMES] + ["interaction_p"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
