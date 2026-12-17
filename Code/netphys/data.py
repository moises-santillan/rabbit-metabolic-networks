"""Loading the experimental data and preparing animal-level tables."""
import numpy as np
import pandas as pd

import config as C


def load_data(path=C.DATA_FILE):
    """Read the data file. Returns a DataFrame with one row per rabbit."""
    df = pd.read_csv(path)
    missing = [f"{v}_{t}" for v in C.VARIABLES for t in C.TIMES
               if not any(c.startswith(f"{v}_{t} ") for c in df.columns)]
    if missing:
        raise ValueError(f"Columns not found in {path}: {missing}")
    return df


def column(df, var, time):
    """Name of the column for variable `var` at time `time` (e.g. 'Glucose_30d (mmol/L)')."""
    return next(c for c in df.columns if c.startswith(f"{var}_{time} "))


def unit(df, var):
    """Unit string of a variable, taken from its column name."""
    c = column(df, var, "0d")
    return c[c.index("(") + 1:c.rindex(")")]


def values(df, time, rows=None):
    """Animals x variables table of raw values at one time point."""
    sub = df if rows is None else df.loc[rows]
    return pd.DataFrame({v: sub[column(df, v, time)].to_numpy(float) for v in C.VARIABLES},
                        index=sub["Rabbit_ID"].to_numpy())


def group_ids(df, group):
    return df.loc[df["Group"] == group, "Rabbit_ID"].to_list()


def choose_excluded_control(df):
    """Control animal excluded so that both groups have the same size (Methods)."""
    if C.EXCLUDED_CONTROL_ID == "representative":
        from netphys.exclusion import representative_id
        return representative_id(df)
    if C.EXCLUDED_CONTROL_ID is not None:
        return C.EXCLUDED_CONTROL_ID
    rng = np.random.default_rng(C.SEED_EXCLUSION)
    return int(rng.choice(group_ids(df, C.CONTROL)))


def analysis_groups(df, excluded=None):
    """Rabbit IDs per group after excluding one control animal."""
    excluded = choose_excluded_control(df) if excluded is None else excluded
    ids = {g: group_ids(df, g) for g in C.GROUPS}
    ids[C.CONTROL] = [i for i in ids[C.CONTROL] if i != excluded]
    return ids, excluded
