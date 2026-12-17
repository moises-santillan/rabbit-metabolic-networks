"""Exclusion of one control animal (Methods; Supplementary Section S4).

To compare networks of equal size (42 nodes), one of the eight control animals
is excluded. Rather than choosing it arbitrarily, the analysis is repeated for
every possible exclusion. The case shown in the main text is the
"representative" exclusion: the one whose control-group metrics (fraction of
links, average Jaccard index and mean entropy, at 30 and 60 days) lie closest
to the median over the eight exclusions. Each metric is scaled by its standard
deviation across exclusions before computing the Euclidean distance.
"""
import numpy as np
import pandas as pd

import config as C
from netphys import data as D
from netphys import networks as N

METRICS = ["link_fraction", "J_average", "S_mean"]


def scan(df):
    """Augmented networks for every possible excluded control animal.

    Returns (summary, layers): summary has one row per exclusion, group and time;
    layers has the entropy of every layer. The same augmentation seed is used in
    every run, so the runs differ only in the excluded animal.
    """
    summaries, layers = [], []
    for excl in D.group_ids(df, C.CONTROL):
        ids, _ = D.analysis_groups(df, excluded=excl)
        animals = ids[C.CONTROL] + ids[C.HFD]
        rec = N.make_records(df, animals, augment=True, rng=np.random.default_rng(C.SEED_AUGMENTATION))
        res = N.analyse(N.fold_by_group(rec, ids))
        s = N.summary_table(res)
        s.insert(0, "excluded_control", excl)
        summaries.append(s)
        for (g, t), r in res.items():
            for v in C.VARIABLES:
                layers.append(dict(excluded_control=excl, group=g, time=t, variable=C.VARIABLES[v],
                                   entropy=r["vne"][v]))
    return pd.concat(summaries, ignore_index=True), pd.DataFrame(layers)


def representative(summary):
    """ID of the exclusion closest to the median of the control-group metrics."""
    ctrl = summary[summary.group == C.CONTROL]
    X = ctrl.pivot(index="excluded_control", columns="time", values=METRICS)
    Z = (X - X.median()) / X.std(ddof=1).replace(0, 1)
    dist = np.sqrt((Z ** 2).sum(axis=1))
    return int(dist.idxmin()), dist.sort_values()


_CACHE = {}


def representative_id(df):
    if "id" not in _CACHE:
        _CACHE["id"] = representative(scan(df)[0])[0]
    return _CACHE["id"]
