"""Heatwave GPP carbon accounting.

References
----------
- Zscheischler, J. et al. Impact of large-scale climate extremes on biospheric
  carbon fluxes: An intercomparison based on MsTMIP data. Global Biogeochemical
  Cycles (2014). https://doi.org/10.1002/2014GB004826
"""

import numpy as np


def event_carbon_anomaly(observed, expected, forest_area_m2):
    """Return event GPP anomaly (g C m-2) and carbon anomaly (tonnes C)."""
    # Convert g C m-2 * m2 to tonnes C (1 t = 1e6 g); return NaN if any day is missing
    diff = np.asarray(observed, dtype=float) - np.asarray(expected, dtype=float)
    anom = diff.sum() if diff.size else np.nan
    return anom, anom * forest_area_m2 / 1e6


def carbon_balance(event_carbon_t):
    """Split event carbon anomalies into gross gain, gross loss (>0), and net (t C)."""
    c = np.asarray(event_carbon_t, dtype=float)
    # Split gross gain and loss after summing over each complete event
    gain = c[c > 0].sum()
    loss = -c[c < 0].sum()
    return gain, loss, gain - loss
