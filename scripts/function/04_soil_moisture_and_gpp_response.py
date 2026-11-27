"""Soil moisture modification of heatwave GPP response.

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
import statsmodels.formula.api as smf

DEFAULT_COVARIATES = (
    "season_sin",
    "season_cos",
    "np.log1p(heatwave_days)",
    "np.log1p(cumulative_heat_c_days)",
    "mean_intensity_c",
    "event_tmax_c",
    "event_vpd_kpa",
    "event_radiation_anom",
)


def fit_soil_moisture_slopes(events, covariates=DEFAULT_COVARIATES):
    """Estimate toward/away thermal-shift slopes and their tanh(water_z) interactions.

    Standardizes pre7_rzsm_m3_m3 within each cell across all matched events
    before dropping rows with missing covariates; pass precomputed water_z if
    events has already been filtered. Returns point estimates; spatial-block
    cluster SEs are computed separately.
    """
    df = events.reset_index(drop=True).copy()
    # Split thermal shift into toward/away branches (per 10 C days)
    df["toward_10"] = df["thermal_shift_c_days"].clip(lower=0) / 10.0
    df["away_10"] = (-df["thermal_shift_c_days"]).clip(lower=0) / 10.0

    # Within-cell standardized antecedent soil moisture before covariate filtering
    if "water_z" not in df.columns:
        g = df.groupby("cell_id")["pre7_rzsm_m3_m3"]
        df["water_z"] = ((df["pre7_rzsm_m3_m3"] - g.transform("mean")) / g.transform("std")).fillna(0.0)
    # Saturating tanh(z) moisture interaction (k = 1)
    df["water_sat"] = np.tanh(df["water_z"])

    terms = [
        "C(cell_id)",
        "C(season_year)",
        "pre7_rzsm_m3_m3",
        "water_z",
        "toward_10",
        "away_10",
        "toward_10:water_sat",
        "away_10:water_sat",
    ]
    if covariates:
        terms.extend(covariates)
    formula = "gpp_response_g_c_m2_event ~ " + " + ".join(terms)

    # Filter to complete regression rows before assigning equal total forest-area weight per cell
    fit_idx = smf.wls(formula, data=df).data.row_labels
    fit_df = df.loc[fit_idx]
    w = fit_df["forest_area_m2"] / fit_df.groupby("cell_id")["cell_id"].transform("size")
    res = smf.wls(formula, data=fit_df, weights=w).fit()
    return res.params[["toward_10", "away_10", "toward_10:water_sat", "away_10:water_sat"]]
