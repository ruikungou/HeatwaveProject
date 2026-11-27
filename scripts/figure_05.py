"""Figure 5: forest heatwave GPP carbon balance."""

import json
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = DATA_DIR / "fig5"
OUT_DIR = ROOT / "outputs" / "figures"

PG_TO_MT = 1000.0
BLUE = "#0072B2"
ORANGE = "#D55E00"
GPP_CMAP = LinearSegmentedColormap.from_list(
    "GPP",
    [(0.0, ORANGE), (0.47, "#FBE8DD"), (0.50, "white"), (0.53, "#E4F1F8"), (1.0, BLUE)],
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 9,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def load_coastline():
    raw = json.loads((DATA_DIR / "natural_earth_110m_coastline.geojson").read_text(encoding="utf-8"))
    return [shape(f["geometry"]) for f in raw["features"]]


def draw_map_and_zonal(fig, ax_map, ax_cb, ax_prof):
    cells = pd.read_csv(FIG_DIR / "figure5_map.csv")
    mt_c = cells["net_PgC"] * PG_TO_MT
    # Round 98.5th percentile up to an even integer for integer colorbar ticks
    vmax = max(2.0, 2.0 * np.ceil(np.quantile(np.abs(mt_c), 0.985) / 2.0))

    proj = ccrs.PlateCarree()
    ax_map.set_extent([-180, 180, -60, 80], crs=proj)
    ax_map.add_geometries(load_coastline(), proj, facecolor="none", edgecolor="0.35", linewidth=0.4, zorder=1.5)
    ax_map.spines["geo"].set(color="0.15", linewidth=0.8)

    sc = ax_map.scatter(
        cells["lon"], cells["lat"],
        c=mt_c.clip(-vmax, vmax), cmap=GPP_CMAP, vmin=-vmax, vmax=vmax,
        s=17, marker="s", edgecolor="none", transform=proj, rasterized=True,
    )
    ax_map.set_xticks([-120, -60, 0, 60, 120], crs=proj)
    ax_map.set_yticks([-30, 0, 30, 60], crs=proj)
    ax_map.xaxis.set_major_formatter(LongitudeFormatter(number_format=".0f"))
    ax_map.yaxis.set_major_formatter(LatitudeFormatter(number_format=".0f"))
    ax_map.tick_params(length=2, pad=1.5)

    cb = fig.colorbar(sc, cax=ax_cb, orientation="horizontal", ticks=np.linspace(-vmax, vmax, 5), format=FormatStrFormatter("%.0f"))
    cb.set_label("Cumulative GPP anomaly (Mt C per 5° cell)")
    cb.ax.tick_params(length=2, pad=3.5)

    # Zonal integral (unclipped)
    zonal = cells.groupby("lat")["net_PgC"].sum() * PG_TO_MT
    ax_prof.axvline(0, color="0.55", lw=0.55, zorder=0)
    ax_prof.fill_betweenx(zonal.index, 0, zonal, where=zonal >= 0, color=BLUE, alpha=0.22, lw=0)
    ax_prof.fill_betweenx(zonal.index, 0, zonal, where=zonal < 0, color=ORANGE, alpha=0.22, lw=0)
    ax_prof.plot(zonal, zonal.index, color="0.15", lw=0.95)
    ax_prof.set_ylim(-60, 80)
    ax_prof.set_yticks([-30, 0, 30, 60])
    ax_prof.set_xlabel("Zonal GPP anomaly\n(Mt C)")
    ax_prof.locator_params(axis="x", nbins=2)
    ax_prof.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax_prof.tick_params(axis="y", labelleft=False)


def draw_regional_exposure(ax_exp, ax_rate, reg_df, ypos):
    exp = reg_df["exposure_million_km2_days"]
    ax_exp.barh(ypos, exp, height=0.45, color="0.72", edgecolor="none")
    for y, v in zip(ypos, exp):
        ax_exp.text(v + 60, y, f"{v:,.0f}", va="center", fontsize=8, color="0.3")
    ax_exp.set_yticks(ypos, ["NTB", "NST", "TRO", "SET", "GLB"])
    ax_exp.set_xlim(0, 1.35 * exp.max())
    ax_exp.set_xticks([0, 3000, 6000])
    ax_exp.set_xlabel("Exposure\n(million km$^2$ days)")

    ax_rate.axvline(0, color="0.55", lw=0.55, zorder=0)
    for y, v in zip(ypos, reg_df["gpp_gC_m2_day"]):
        col = BLUE if v >= 0 else ORANGE
        ax_rate.plot([0, v], [y, y], color=col, lw=1.25)
        ax_rate.scatter(v, y, s=19, facecolor="white", edgecolor=col, linewidth=0.85, zorder=3)
        ax_rate.text(0.48, y, f"{v:+.2f}".replace("-", "−"), va="center", ha="right", fontsize=8, color=col)
    ax_rate.set_xlim(-0.15, 0.5)
    ax_rate.set_xticks([-0.1, 0.2])
    ax_rate.set_yticks(ypos)
    ax_rate.set_xlabel("Mean GPP anomaly\n(g C m$^{-2}$ day$^{-1}$)")
    ax_rate.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace("-", "−"))
    ax_rate.tick_params(axis="y", labelleft=False, length=0)


def draw_regional_balance(ax, reg_df, ypos):
    gains = reg_df["gain_PgC"] * PG_TO_MT
    losses = reg_df["loss_PgC"] * PG_TO_MT
    net = reg_df["net_PgC"] * PG_TO_MT

    ax.barh(ypos, gains, height=0.45, color=BLUE)
    ax.barh(ypos, -losses, height=0.45, color=ORANGE)
    ax.scatter(net, ypos, s=19, marker="D", facecolor="white", edgecolor="0.1", zorder=4)
    ax.axvline(0, color="0.45", lw=0.6)

    for reg, y, g, l, n in zip(reg_df.index, ypos, gains, losses, net):
        ax.text(max(g + 18, 80), y, f"+{g:.0f}", va="center", color=BLUE, fontsize=8)
        if reg == "global":
            ax.text(-l, y + 0.27, f"−{l:.0f}", va="bottom", color=ORANGE, fontsize=8)
        else:
            ax.text(-max(l + 18, 90), y, f"−{l:.0f}", ha="right", va="center", color=ORANGE, fontsize=8)
        ax.text(
            n, y + 0.27, f"{n:+.0f}".replace("-", "−"),
            ha="center", va="bottom", color="0.2", fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
        )

    ax.text(-440, 4.8, "Gross loss", ha="center", va="center", color=ORANGE, fontsize=8)
    ax.text(470, 4.8, "Gross gain", ha="center", va="center", color=BLUE, fontsize=8)
    ax.set_xlim(-1700, 1260)
    ax.set_xticks([-800, -400, 0, 400, 800])
    ax.set_yticks(ypos)
    ax.set_xlabel("Cumulative GPP anomaly\n(Mt C)")
    ax.tick_params(axis="y", labelleft=False)


def draw_annual_fit(ax, annual):
    fit = pd.read_csv(FIG_DIR / "figure5_exposure_fit.csv")
    st = fit.iloc[0]

    x_fit = fit["exposure_million_km2_days"]
    ax.fill_between(x_fit, PG_TO_MT * fit["ci_low_PgC"], PG_TO_MT * fit["ci_high_PgC"], color="0.9", lw=0, zorder=0)
    ax.plot(x_fit, PG_TO_MT * fit["fitted_PgC"], color="0.25", lw=1.05, zorder=1)

    for exp, chg in zip(annual["exposure_million_km2_days"], annual["net_PgC"] * PG_TO_MT):
        col = BLUE if chg >= 0 else ORANGE
        ax.scatter(exp, chg, s=22, facecolor="white", edgecolor=col, linewidth=0.85, zorder=3)

    ax.axhline(0, color="0.55", lw=0.55, zorder=-1)
    p_txt = "P < 0.001" if st["p_value"] < 0.001 else f"P = {st['p_value']:.3f}"
    ax.text(0.96, 0.95, f"r = {st['r']:.2f}\n{p_txt}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color="0.25")

    ax.set_xlim(60, 730)
    ax.set_ylim(-190, 85)
    ax.set_xticks([200, 400, 600])
    ax.set_yticks([-150, -100, -50, 0, 50])
    ax.set_xlabel("Heatwave exposure\n(million km$^2$ days)")
    ax.set_ylabel("Annual GPP anomaly (Mt C)")


def main():
    totals = pd.read_csv(FIG_DIR / "figure5_carbon_balance.csv")
    order = ["northern_temperate_boreal", "northern_subtropics", "tropics", "southern_extratropics", "global"]
    reg_df = totals[(totals["start_year"] == 2001) & (totals["end_year"] == 2024)].set_index("region").loc[order]

    ann_mask = (totals["region"] == "global") & (totals["start_year"] == totals["end_year"]) & totals["start_year"].between(2001, 2024)
    annual = totals[ann_mask].sort_values("start_year")
    ypos = np.arange(len(order))[::-1]

    fig = plt.figure(figsize=(7.8, 5.3))
    top, top_h = 0.61, 0.35
    bot, bot_h = 0.11, 0.31

    ax_map = fig.add_axes([0.16, top, 0.60, top_h], projection=ccrs.PlateCarree())
    ax_cb = fig.add_axes([0.18, 0.56, 0.57, 0.018])
    ax_prof = fig.add_axes([0.77, top, 0.13, top_h])
    ax_exp = fig.add_axes([0.10, bot, 0.11, bot_h])
    ax_rate = fig.add_axes([0.24, bot, 0.10, bot_h])
    ax_bal = fig.add_axes([0.40, bot, 0.27, bot_h])
    ax_ann = fig.add_axes([0.75, bot, 0.20, bot_h])

    draw_map_and_zonal(fig, ax_map, ax_cb, ax_prof)
    draw_regional_exposure(ax_exp, ax_rate, reg_df, ypos)
    draw_regional_balance(ax_bal, reg_df, ypos)
    draw_annual_fit(ax_ann, annual)

    for ax in (ax_exp, ax_rate, ax_bal):
        ax.set_ylim(-0.6, 4.95)
    for ax in (ax_exp, ax_rate, ax_ann):
        ax.xaxis.set_label_coords(0.5, -0.11)

    for tag, x, y in [("a", 0.12, 0.97), ("b", 0.06, 0.43), ("c", 0.35, 0.43), ("d", 0.70, 0.43)]:
        fig.text(x, y, f"({tag})", va="bottom", fontsize=11, weight="bold")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"figure_05.{ext}", dpi=400 if ext == "png" else 100, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
