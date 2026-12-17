"""Supplementary Fig. S1: distribution of every variable at 0, 30 and 60 days
(raw values) for the control group, the HFD+C group and all animals pooled."""
import _setup  # noqa: F401
import numpy as np

import config as C
from netphys import data as D
from netphys import plotting as P
from netphys.plotting import plt

COLOURS = {C.CONTROL: ("green", "#00bfbf"), C.HFD: ("blue", "red"), "All": ("black", "black")}
ORDER = ["HDL_C", "Triglycerides", "Globulins", "Albumin", "Total_cholesterol", "Cl", "Body_weight", "AP",
         "Na", "AST", "Total_protein", "Urea", "K", "Creatinine", "SID", "Ca", "P", "ALT", "Glucose", "CK",
         "LDL_C", "Anion_gap"]


def main():
    df = D.load_data()
    rng = np.random.default_rng(0)            # horizontal jitter of the points only
    fig, axes = plt.subplots(11, 2, figsize=(8, 16), sharex=True)
    width = 0.25
    for k, v in enumerate(ORDER):
        ax = axes[k % 11, k // 11]
        for j, t in enumerate(C.TIMES):
            for i, g in enumerate([C.CONTROL, C.HFD, "All"]):
                sub = df if g == "All" else df[df["Group"] == g]
                x = sub[D.column(df, v, t)].to_numpy(float)
                pos = j + (i - 1) * (width + 0.03)
                box, pts = COLOURS[g]
                ax.boxplot(x, positions=[pos], widths=width, showfliers=True, patch_artist=False,
                           boxprops=dict(color=box, lw=1.5), whiskerprops=dict(color=box, lw=1.5),
                           capprops=dict(color=box, lw=1.5), medianprops=dict(color="purple"),
                           flierprops=dict(marker="o", mfc=pts, mec="black", ms=6))
                ax.scatter(pos + rng.uniform(-0.03, 0.03, len(x)), x, s=10, color=pts, zorder=3)
        ax.set_ylabel(C.VARIABLES[v])
        P.panel_label(ax, k, x=0.05, y=0.85, size=10)
    for ax in axes[-1]:
        ax.set_xticks(range(3))
        ax.set_xticklabels(["00d", "30d", "60d"])
    handles = [plt.Line2D([], [], color=COLOURS[g][0], lw=2) for g in (C.CONTROL, C.HFD, "All")]
    axes[0, 0].legend(handles, ["Control", "HFD+C", "All"], ncol=3, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "figS1_boxplots.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
