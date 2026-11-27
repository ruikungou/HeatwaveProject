"""Match heatwaves to non-heatwave control windows.

References
----------
- Xu, H., Xiao, J. & Zhang, Z. Heatwave effects on gross primary production of
  northern mid-latitude ecosystems. Environmental Research Letters 15, 074027 (2020).
  https://doi.org/10.1088/1748-9326/ab8760
- Qiu, J. et al. Large contribution of antecedent climate to ecosystem productivity
  anomalies during extreme events. Nature Geoscience 19, 25-32 (2026).
  https://doi.org/10.1038/s41561-025-01856-4
"""

import numpy as np
import pandas as pd


def _pre_state(df, start_idx, pre_days, min_pre_days):
    """Summarize antecedent GPP, soil moisture, coverage, and recent heatwave lag."""
    if start_idx < pre_days:
        return None
    pre = df.iloc[start_idx - pre_days:start_idx]
    n_gpp = int(pre["gpp_anom"].notna().sum())
    n_sm = int(pre["rzsm_m3_m3"].notna().sum())
    if n_gpp < min_pre_days or n_sm < min_pre_days:
        return None

    gpp_z = pre["gpp_z"].mean()
    sm = pre["rzsm_m3_m3"].mean()
    if not (np.isfinite(gpp_z) and np.isfinite(sm)):
        return None

    hw_pos = np.flatnonzero(pre["heatwave_day"].to_numpy() == 1)
    hw_lag = int(pre_days - hw_pos[-1]) if len(hw_pos) else None
    return gpp_z, sm, n_gpp / pre_days, hw_lag


def match_gpp_controls(
    daily,
    event_start,
    event_end,
    season_starts,
    window_days=8,
    pre_days=7,
    min_pre_days=6,
    max_gpp_diff=1.0,
    max_sm_diff=0.05,
    sm_scale=0.03,
    max_cov_diff=0.10,
):
    """Compare a heatwave's GPP anomaly with matched non-heatwave controls (g C m-2).

    Follows local seasonal referencing (Xu et al., 2020) combined with
    antecedent-state matching (Qiu et al., 2026) across other warm seasons of
    the same 4-yr period. Expects daily records with missing dates retained as
    NaN (missing days are reindexed onto a 365-day calendar).
    """
    df = daily.sort_index().copy()
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D")
    full_idx = full_idx[~((full_idx.month == 2) & (full_idx.day == 29))]
    df = df.reindex(full_idx)
    df["gpp_anom"] = df["gpp_observed"] - df["gpp_expected"]
    dates = df.index

    t0, t1 = pd.Timestamp(event_start), pd.Timestamp(event_end)
    i0, i1 = dates.get_loc(t0), dates.get_loc(t1)
    ev_len = i1 - i0 + 1
    ev_win = df["gpp_anom"].iloc[i0:i1 + 1]
    if ev_win.isna().any():
        return np.nan
    ev_total = ev_win.sum()

    ev_pre = _pre_state(df, i0, pre_days, min_pre_days)
    if ev_pre is None:
        return np.nan
    ev_gpp, ev_sm, ev_cov, ev_hw_lag = ev_pre

    # Search +/-window_days around the event anniversary in other 5-month warm seasons
    controls = []
    for s_start in sorted(set(pd.to_datetime(season_starts))):
        s_stop = s_start + pd.DateOffset(months=5)
        if s_start <= t0 < s_stop:
            continue
        yr = s_start.year + int((t0.month, t0.day) < (s_start.month, s_start.day))
        anniv = t0.replace(year=yr)
        if anniv not in dates:
            continue

        center = dates.get_loc(anniv)
        best_dist, best_key, best_val = np.inf, (np.inf, np.inf), np.nan
        for off in range(-window_days, window_days + 1):
            c0, c1 = center + off, center + off + ev_len - 1
            if c0 < pre_days or c1 >= len(dates) or dates[c0] < s_start or dates[c1] >= s_stop:
                continue
            win = df.iloc[c0:c1 + 1]
            if not win["heatwave_day"].eq(0).all() or win["gpp_anom"].isna().any():
                continue

            # Require matching antecedent completeness, recent heatwave lag, and calipers
            cand_pre = _pre_state(df, c0, pre_days, min_pre_days)
            if cand_pre is None:
                continue
            c_gpp, c_sm, c_cov, c_hw_lag = cand_pre
            if c_hw_lag != ev_hw_lag:
                continue

            dg = c_gpp - ev_gpp
            dw = c_sm - ev_sm
            dc = c_cov - ev_cov
            if abs(dg) > max_gpp_diff or abs(dw) > max_sm_diff or abs(dc) > max_cov_diff:
                continue

            # Distance scaling (0.03 SM scale vs 0.05 caliper); tie-break by anniversary proximity, then earlier start
            dist = np.sqrt((dg / max_gpp_diff) ** 2 + (dw / sm_scale) ** 2 + (dc / max_cov_diff) ** 2)
            key = (abs(off), c0)
            if (best_dist - dist > 1e-12) or (abs(dist - best_dist) <= 1e-12 and key < best_key):
                best_dist, best_key, best_val = dist, key, win["gpp_anom"].sum()

        if np.isfinite(best_val):
            controls.append(best_val)

    return ev_total - np.mean(controls) if controls else np.nan
