# HeatwaveProject

This repository contains five Python scripts (.py), one for each of the five main figures in the following manuscript, along with the data used to draw them. It also includes selected functions from the analysis.

Gou, R., Zohner, C. M., Crowther, T. W., Zou, Y., Ma, H., Sun, Y., Xu, J. & Mo, L. Tropical forest productivity losses outweigh northern forest gains during heatwaves. In review (2026).


## Repository structure

- `scripts/function/`: Core analysis functions
  - `01_identify_heatwaves.py`: Heatwave identification from daily Tmax during warm season
  - `02_match_gpp_controls.py`: Match heatwaves to non-heatwave control windows
  - `03_topt_and_thermal_shift.py`: Estimate photosynthetic Topt and thermal shift
  - `04_soil_moisture_and_gpp_response.py`: Soil moisture modification of heatwave GPP response
  - `05_heatwave_gpp_accounting.py`: Heatwave GPP carbon accounting
- `scripts/figure_01.py` – `figure_05.py`: Scripts to reproduce Figures 1–5
- `data/`: Processed CSV tables organized under `fig1/`–`fig5/`, plus `natural_earth_110m_coastline.geojson`
- `outputs/figures/`: Output directory for generated figures (`png`, `pdf`, `svg`)

## Requirements

Python 3 with `numpy`, `pandas`, `matplotlib`, `cartopy`, `shapely`, and `statsmodels`.

## Usage

Run any figure script from the repository root:

```bash
python scripts/figure_01.py
```
