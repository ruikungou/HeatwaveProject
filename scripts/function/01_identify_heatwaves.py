"""Heatwave identification from daily Tmax during warm season.

References
----------
- Perkins, S. E. & Alexander, L. V. On the measurement of heat waves.
  Journal of Climate 26, 4500-4517 (2013). https://doi.org/10.1175/JCLI-D-12-00383.1
- Perkins-Kirkpatrick, S. E. & Lewis, S. C. Increasing trends in regional heatwaves.
  Nature Communications 11, 3357 (2020). https://doi.org/10.1038/s41467-020-16970-7
- Yin, J. et al. Future socio-ecosystem productivity threatened by compound drought-heatwave events.
  Nature Sustainability 6, 259-272 (2023). https://doi.org/10.1038/s41893-022-01024-1
- Brunner, L. & Voigt, A. Pitfalls in diagnosing temperature extremes.
  Nature Communications 15, 2087 (2024). https://doi.org/10.1038/s41467-024-46349-x
"""

import numpy as np
import pandas as pd


def warm_season_start(ref_tmax):
    """Return start month (1-12) of the warmest 5 consecutive months."""
    # Perkins-Kirkpatrick & Lewis (2020): 5-month warm season
    monthly = ref_tmax.groupby(ref_tmax.index.month).mean().reindex(range(1, 13)).to_numpy()
    means = [monthly.take(range(m, m + 5), mode="wrap").mean() for m in range(12)]
    return int(np.argmax(means)) + 1


def daily_threshold(ref_tmax):
    """Compute calendar-day Tmax P90 (°C) over the 30-yr reference period."""
    # Brunner & Voigt (2024): demean by calendar day, pool +/-15d residuals, then add back
    s = ref_tmax.sort_index().astype(float)
    s = s[~((s.index.month == 2) & (s.index.day == 29))]
    arr = s.to_numpy().reshape(-1, 365)
    clim = arr.mean(axis=0)
    resid = arr - clim

    p90 = np.empty(365, dtype=float)
    for d in range(365):
        win = np.arange(d - 15, d + 16) % 365
        p90[d] = np.percentile(resid[:, win], 90, method="linear")

    mmdd = s.index[:365].strftime("%m-%d")
    return pd.Series(clim + p90, index=mmdd, name="threshold_c")


def identify_events(season_tmax, threshold, season_year):
    """Identify heatwave events in one warm season."""
    s = season_tmax.sort_index()
    s = s[~((s.index.month == 2) & (s.index.day == 29))]
    tmax = s.to_numpy()
    excess = tmax - threshold.loc[s.index.strftime("%m-%d")].to_numpy()

    # Perkins & Alexander (2013): >=3 consecutive days at or above P90
    hot_idx = np.flatnonzero(excess >= 0)
    splits = np.flatnonzero(np.diff(hot_idx) > 1) + 1
    spells = np.split(hot_idx, splits)

    # Merge qualifying spells separated by a single cooler day (Yin et al., 2023)
    bounds = []
    for sp in spells:
        if len(sp) < 3:
            continue
        i0, i1 = sp[0], sp[-1]
        if bounds and i0 - bounds[-1][1] == 2:
            bounds[-1] = (bounds[-1][0], i1)
        else:
            bounds.append((i0, i1))

    rows = []
    for i0, i1 in bounds:
        ev_exc = excess[i0:i1 + 1]
        hot_exc = ev_exc[ev_exc >= 0]
        rows.append((
            season_year,
            s.index[i0],
            s.index[i1],
            len(ev_exc),
            len(hot_exc),
            len(ev_exc) - len(hot_exc),
            tmax[i0:i1 + 1].max(),
            hot_exc.mean(),
            hot_exc.sum(),
        ))

    cols = [
        "season_year", "start_date", "end_date",
        "duration_days", "heatwave_days", "bridge_days",
        "peak_tmax_c", "mean_intensity_c", "cumulative_heat_c_days",
    ]
    return pd.DataFrame(rows, columns=cols)
