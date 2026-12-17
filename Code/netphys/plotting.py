"""Figure helpers shared by the scripts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

STYLE = {
    C.CONTROL: dict(color="green", marker="^", label="Control"),
    C.HFD: dict(color="red", marker="o", label="HFD+C"),
    "Group 1": dict(color="grey", marker="^", label="Group 1"),
    "Group 2": dict(color="olive", marker="o", label="Group 2"),
}
# Variance-equalization figure: same pseudo-group colours, original group names
STYLE_RESCALED = {
    C.CONTROL: dict(color="grey", marker="^", label="Control"),
    C.HFD: dict(color="olive", marker="o", label="HFD+C"),
}

PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def panel_label(ax, k, x=0.04, y=0.93, size=18):
    ax.text(x, y, PANEL_LETTERS[k], transform=ax.transAxes, fontsize=size, ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="black"))


def shade_blocks(ax):
    """Background colours grouping the variables by physiological function."""
    names = list(C.VARIABLES)
    for block, vs in C.BLOCKS.items():
        i0, i1 = names.index(vs[0]), names.index(vs[-1])
        ax.axvspan(i0 - 0.45, i1 + 0.45, color=C.BLOCK_COLOURS[block], zorder=0)


def vne_profile(ax, res, bands, groups, time, style=STYLE, title=None, ylim=None):
    """Entropy of each layer for two groups at one time point (Fig. 3 style)."""
    x = np.arange(len(C.VARIABLES))
    shade_blocks(ax)
    for g in groups:
        st = style[g]
        y = res[(g, time)]["vne"].to_numpy()
        if bands is not None:
            b = bands[(g, time)]
            ax.fill_between(x, b["low"].to_numpy(float), b["high"].to_numpy(float), color=st["color"],
                            alpha=0.45, lw=0, zorder=1)
        ax.plot(x, y, color=st["color"], marker=st["marker"], ms=7, lw=2, label=st["label"], zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(C.VARIABLES.values(), rotation=90)
    ax.set_xlim(-0.6, len(x) - 0.4)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(title=title or time.replace("d", " days"), ncol=2, loc="upper right", fontsize=10,
              title_fontsize=11, framealpha=0.9)


def vne_figure(res, bands, groups, path, style=STYLE, rows=None, ylim=None):
    """One row per (groups, res, bands) set; columns = 30 and 60 days."""
    rows = rows or [(res, bands, groups, style)]
    fig, axes = plt.subplots(len(rows), 2, figsize=(16, 5.2 * len(rows)), sharey=True, squeeze=False)
    k = 0
    for i, (r, b, gs, stl) in enumerate(rows):
        for j, t in enumerate(C.POST_TIMES):
            ax = axes[i, j]
            vne_profile(ax, r, b, gs, t, style=stl, ylim=ylim)
            if i < len(rows) - 1:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel("von Neumann entropy")
            panel_label(ax, k)
            k += 1
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def jaccard_figure(res, groups, path, order=C.JACCARD_ORDER):
    """2 x 2 heat maps (rows: groups; columns: 30 and 60 days), lower triangle."""
    labels = [C.VARIABLES[v] for v in order]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12.5))
    k = 0
    for i, g in enumerate(groups):
        for j, t in enumerate(C.POST_TIMES):
            ax = axes[i, j]
            J = res[(g, t)]["jaccard"].loc[order, order].to_numpy()
            J = np.nan_to_num(J, nan=0.0 if C.JACCARD_EMPTY is None else C.JACCARD_EMPTY)
            M = np.ma.masked_where(np.triu(np.ones_like(J, bool), 1), J)
            im = ax.imshow(M, cmap="inferno", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=90, fontsize=10)
            ax.set_yticklabels(labels, fontsize=10)
            ax.tick_params(top=False, right=False, direction="out")
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.68, 0.92, f"{g} {t.replace('d', ' days')}", transform=ax.transAxes, ha="center",
                    fontsize=13)
            ax.text(0.68, 0.80, rf"$J_{{average}}(\mathbf{{G}})$ = {res[(g, t)]['j_avg']:.3f}",
                    transform=ax.transAxes, ha="center", fontsize=13)
            panel_label(ax, k, x=-0.25, y=1.0)
            k += 1
    fig.subplots_adjust(right=0.88, hspace=0.45, wspace=0.45)
    cax = fig.add_axes([0.91, 0.3, 0.015, 0.4])
    fig.colorbar(im, cax=cax, label="Jaccard's coefficient")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
