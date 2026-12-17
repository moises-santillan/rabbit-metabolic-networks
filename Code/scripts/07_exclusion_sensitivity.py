"""Every possible exclusion of one control animal (Supplementary Section S4).

For each of the eight control animals, that animal is excluded, the augmented
networks of both groups are rebuilt (same augmentation seed) and all metrics
are recomputed. Outputs:
  exclusion_sensitivity.csv          global metrics per exclusion, group and time
  exclusion_layer_entropy.csv        entropy of every layer per exclusion
  exclusion_representative.csv       distance of each exclusion to the median
  exclusion_table_rows.tex           rows for the supplementary table
  figS6_exclusion_vne.png             entropy of each layer for all exclusions
"""
import _setup  # noqa: F401
import numpy as np

import config as C
from netphys import data as D
from netphys import exclusion as E
from netphys import plotting as P
from netphys.plotting import plt


def main():
    df = D.load_data()
    summary, layers = E.scan(df)
    rep, dist = E.representative(summary)
    summary.to_csv(C.RESULTS_DIR / "exclusion_sensitivity.csv", index=False, float_format="%.4f")
    layers.to_csv(C.RESULTS_DIR / "exclusion_layer_entropy.csv", index=False, float_format="%.4f")
    dist.rename("distance_to_median").to_csv(C.RESULTS_DIR / "exclusion_representative.csv", float_format="%.3f")
    print(f"Representative exclusion: rabbit {rep}")
    print(dist.round(3).to_string())

    # LaTeX rows: excluded ID, then for each time: links % C / H, J C / H, <S> C / H
    rows = []
    for excl in D.group_ids(df, C.CONTROL):
        s = summary[summary.excluded_control == excl].set_index(["group", "time"])
        cells = []
        for t in C.POST_TIMES:
            for m, f in [("link_fraction", lambda x: f"{100 * x:.1f}"), ("J_average", lambda x: f"{x:.3f}"),
                         ("S_mean", lambda x: f"{x:.3f}")]:
                cells += [f(s.loc[(C.CONTROL, t), m]), f(s.loc[(C.HFD, t), m])]
        mark = "$^{*}$" if excl == rep else ""
        rows.append(f"{excl}{mark} & " + " & ".join(cells) + " \\\\")
    (C.RESULTS_DIR / "exclusion_table_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Figure: entropy of each layer, all exclusions (thin) and representative (thick)
    x = np.arange(len(C.VARIABLES))
    labels = list(C.VARIABLES.values())
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)
    for k, (ax, t) in enumerate(zip(axes, C.POST_TIMES)):
        P.shade_blocks(ax)
        for g in C.GROUPS:
            st = P.STYLE[g]
            L = layers[(layers.group == g) & (layers.time == t)].pivot(index="variable", columns="excluded_control",
                                                                       values="entropy").loc[labels]
            ax.fill_between(x, L.min(axis=1), L.max(axis=1), color=st["color"], alpha=0.25, lw=0)
            for excl in L.columns:
                if excl != rep:
                    ax.plot(x, L[excl], color=st["color"], lw=0.7, alpha=0.6)
            ax.plot(x, L[rep], color=st["color"], marker=st["marker"], ms=7, lw=2,
                    label=f"{st['label']} (rabbit {rep} excluded)" if g == C.CONTROL else st["label"])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=90)
        ax.set_xlim(-0.6, len(x) - 0.4)
        ax.legend(title=t.replace("d", " days"), loc="upper right", fontsize=10, title_fontsize=11, framealpha=0.9)
        if k == 0:
            ax.set_ylabel("von Neumann entropy")
        P.panel_label(ax, k)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS6_exclusion_vne.png", dpi=200)
    plt.close(fig)

    rng_summary = summary.groupby(["group", "time"])[["link_fraction", "J_average", "S_mean"]].agg(["min", "max"])
    rng_summary.to_csv(C.RESULTS_DIR / "exclusion_ranges.csv", float_format="%.4f")
    print(rng_summary.round(3).to_string())


if __name__ == "__main__":
    main()
