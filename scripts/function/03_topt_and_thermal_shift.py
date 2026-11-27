"""Estimate photosynthetic Topt and thermal shift.

References
----------
- Huang, M. et al. Air temperature optima of vegetation productivity across global biomes.
  Nature Ecology & Evolution (2019). https://doi.org/10.1038/s41559-019-0838-x
- Pan, L. et al. Site-specific apparent optimum air temperature for vegetation
  photosynthesis across the globe. Scientific Data 11, 758 (2024).
  https://doi.org/10.1038/s41597-024-03603-7
"""

import numpy as np
import pandas as pd


def annual_optimum(season):
    """Estimate warm-season Topt (°C) from binned daytime temperature and GPP."""
    # Daytime T = (Tmax + Tmean) / 2; 1-deg binning + 3-bin smooth (Huang et al., 2019; Pan et al., 2024)
    mask = (
        np.isfinite(season["gpp_observed"])
        & (season["gpp_observed"] > 0)
        & (season["daytime_c"] >= -30)
        & (season["daytime_c"] < 50)
    )
    gpp = season.loc[mask, "gpp_observed"].astype(float)
    tbins = np.floor(season.loc[mask, "daytime_c"]).astype(int)
    bin_mean = gpp.groupby(tbins).mean().reindex(range(-30, 50))
    smooth = bin_mean.rolling(3, center=True, min_periods=3).mean()

    # Require >=60 valid days and >=8 occupied 1-deg bins for a reliable curve
    if len(gpp) < 60 or bin_mean.count() < 8 or smooth.isna().all():
        return np.nan

    peak = smooth.idxmax()
    # Require an interior maximum
    if peak in (smooth.first_valid_index(), smooth.last_valid_index()):
        return np.nan

    # Midpoint of contiguous bins >= 95% of peak (Pan et al., 2024)
    thresh = 0.95 * smooth.loc[peak]
    lo = hi = peak
    while lo > smooth.index[0] and smooth.loc[lo - 1] >= thresh:
        lo -= 1
    while hi < smooth.index[-1] and smooth.loc[hi + 1] >= thresh:
        hi += 1
    return ((lo + 0.5) + (hi + 0.5)) / 2.0


def forest_optimum(seasons):
    """Median annual Topt across warm seasons (requires >=3 valid years)."""
    # Require >=3 valid warm seasons per cell (Pan et al., 2024)
    vals = pd.Series([annual_optimum(s) for s in seasons], dtype=float).dropna()
    return vals.median() if len(vals) >= 3 else np.nan


def event_thermal_shift(observed, expected, topt):
    """Cumulative reduction in |T - Topt| over an event (°C days; >0 = closer to Topt)."""
    daily_shift = (expected - topt).abs() - (observed - topt).abs()
    return daily_shift.astype(float).sum(skipna=False)
