#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd


def calc_stats(other_df, standardize_dates):
    standardize_ix = pd.date_range(*standardize_dates)
    stats = other_df.dropna(axis=1).reindex(standardize_ix)
    stats = stats.agg(["mean", "std"])
    return stats


def standardize(other_df, std_dates=None, std_stats=None, clip=None) -> pd.DataFrame:
    if std_stats is None:
        std_stats = calc_stats(other_df, std_dates)
    otherstd = other_df.copy()

    std_stats = std_stats[otherstd.columns].copy()

    # cannot divide by zero
    std_stats.loc["std", std_stats.loc['std'] == 0] = 1
    otherstd = (otherstd - std_stats.loc['mean']) / (std_stats.loc["std"])

    if clip is not None:
        otherstd = otherstd.clip(-1 * clip, clip)

    return otherstd

def apply_weights(df, weights):
    cols = weights.index.intersection(df.columns)
    weights = np.array([weights[c] for c in cols])
    weights = weights / weights.sum()
    tmp = df[cols].copy()
    for c, w in zip(cols, weights):
        tmp[c] = tmp[c] * w
    return tmp


def w_avg(df, weights):
    return apply_weights(df, weights).sum(axis=1, skipna=False)
