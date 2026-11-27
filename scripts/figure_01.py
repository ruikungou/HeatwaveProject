"""Figure 1: global forest GPP response to heatwaves."""

import json
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = DATA_DIR / "fig1"
OUT_DIR = ROOT / "outputs" / "figures"

BLUE = "#0072B2"
ORANGE = "#D55E00"
ROSE = "#CC6677"
GREEN = "#009E73"
GPP_CMAP = LinearSegmentedColormap.from_list(
    "GPP",
    [(0.0, ORANGE), (0.47, "#FBE8DD"), (0.50, "white"), (0.53, "#E4F1F8"), (1.0, BLUE)],
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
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


def add_area_donut(ax, resp, area, vmax, norm):
    """Inset donut of area-weighted gain and loss shares."""
    edges = np.linspace(0, vmax, 6)
    mids = 0.5 * (edges[:-1] + edges[1:])
    mag = np.minimum(np.abs(resp), vmax)

    gain = np.histogram(mag[resp > 0], bins=edges, weights=area[resp > 0])[0]
    loss = np.histogram(mag[resp < 0], bins=edges, weights=area[resp < 0])[0]
    vals = np.r_[gain[::-1], loss]
    cols = GPP_CMAP(norm(np.r_[mids[::-1], -mids]))

    ins = ax.inset_axes([0.02, 0.05, 0.11, 0.28])
    ins.pie(
        vals,
        colors=cols,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.3, "edgecolor": "white", "linewidth": 0.3},
    )
    for r in (1.0, 0.7):
        ins.add_patch(Circle((0, 0), r, fill=False, edgecolor="0.2", linewidth=0.5))

    tot_area = area[resp != 0].sum()
    ins.text(0, 0.3, f"+{gain.sum() / tot_area:.0%}", ha="center", va="center", color=BLUE, fontsize=9, weight="bold")
    ins.text(0, -0.3, f"-{loss.sum() / tot_area:.0%}", ha="center", va="center", color=ORANGE, fontsize=9, weight="bold")
    ins.axis("off")


def draw_map(fig, ax, cax, gpp_cross):
    cells = pd.read_csv(FIG_DIR / "figure1_cells.csv")
    resp = cells["gpp_gC_m2"].to_numpy()
    n_ev = cells["n_events"].to_numpy()

    # Cap symmetric colorbar at the 98.5th percentile
    vmax = np.quantile(np.abs(resp), 0.985)
    norm = Normalize(-vmax, vmax, clip=True)
    rgba = GPP_CMAP(norm(resp))
    # Scale alpha by matched event count
    rgba[:, 3] = 0.2 + 0.8 * np.sqrt(np.clip(n_ev / np.quantile(n_ev, 0.95), 0, 1))

    proj = ccrs.PlateCarree()
    ax.set_extent([-180, 180, -58, 82], crs=proj)
    ax.scatter(cells["lon"], cells["lat"], c=rgba, s=0.8, marker="s", linewidth=0, transform=proj, rasterized=True)
    ax.add_geometries(load_coastline(), proj, facecolor="none", edgecolor="0.35", linewidth=0.4, zorder=1.5)

    ax.axhspan(gpp_cross["low_lat"], gpp_cross["high_lat"], color="0.55", alpha=0.2, linewidth=0, zorder=4)
    ax.axhline(gpp_cross["crossing_lat"], color="0.2", lw=0.75, ls="--", zorder=5)

    ax.spines["geo"].set(color="0.15", linewidth=0.8)
    ax.set_xticks([-120, -60, 0, 60, 120], crs=proj)
    ax.set_yticks([-30, 0, 30, 60], crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter(number_format=".0f"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".0f"))
    ax.tick_params(length=2, pad=1.5)

    add_area_donut(ax, resp, cells["area_m2"].to_numpy(), vmax, norm)

    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=GPP_CMAP), cax=cax)
    cb.set_label("Cumulative GPP (g C m$^{-2}$ event$^{-1}$)")
    cb.ax.tick_params(length=2)


def draw_lat_profile(ax, ax_area, gpp_cross):
    curve = pd.read_csv(FIG_DIR / "figure1_latitude.csv")
    supp = pd.read_csv(FIG_DIR / "figure1_forest_area.csv")

    # Trim to outermost 2-deg bands with >=300 forest cells
    valid_lats = supp.loc[supp["n_cells"] >= 300, "lat"]
    lat_s, lat_n = valid_lats.min() - 1, valid_lats.max() + 1
    curve = curve.loc[curve["lat"].between(lat_s, lat_n, inclusive="left")]

    ax.fill_between(curve["lat"], curve["ci_low"], curve["ci_high"], color="0.85", lw=0)
    ax.plot(curve["lat"], curve["gpp_gC_m2"], color="0.1", lw=1.25)
    ax.axhline(0, color="0.5", lw=0.65)
    ax.set_ylabel("Cumulative GPP\n(g C m$^{-2}$ event$^{-1}$)", labelpad=2)
    ax.tick_params(axis="x", labelbottom=False)

    ax_area.fill_between(supp["lat"], 0, supp["area_m2"] / 1e12, color="0.6", alpha=0.55, lw=0)
    ax_area.set_ylim(0, 1.3)
    ax_area.set_yticks([0, 0.5, 1])
    ax_area.set_xticks([-40, -20, 0, 20, 40, 60])
    ax_area.set_xlabel("Latitude (°N)")
    ax_area.set_ylabel("Forest area\n(10$^6$ km$^2$)")

    for a in (ax, ax_area):
        a.axvspan(gpp_cross["low_lat"], gpp_cross["high_lat"], color="0.9", zorder=-3)
        a.set_xlim(lat_s - 1, lat_n + 1)
        a.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace("-", "−"))
        a.tick_params(pad=2)


def draw_transitions(ax, ax_pool, crossings, gpp_cross, sif_cross):
    # Main specification: common cells, 9-df spline, 10-deg blocks
    sub = crossings[
        (crossings["sample"] == "common_cells")
        & (crossings["spline_df"] == 9)
        & (crossings["block_size_deg"] == 10)
    ].sort_values("year")
    pts = sub[sub["series"] == "period estimate"]
    line = sub[sub["series"] == "fitted trend"]

    trends = pd.read_csv(FIG_DIR / "figure1_trend.csv").set_index(["spline_df", "block_size_deg"])
    tr = trends.loc[(9, 10)]

    for a in (ax, ax_pool):
        a.axvspan(gpp_cross["low_lat"], gpp_cross["high_lat"], color="0.93", zorder=-3)
        a.axvline(gpp_cross["crossing_lat"], color="0.6", lw=0.65, ls="--", zorder=-2)
        a.set_xlim(18, 50)
        a.tick_params(length=2, pad=2)

    ypos = np.arange(len(pts))[::-1]
    y_fit = np.interp(pts["year"], line["year"], line["crossing_lat"])
    ax.plot(y_fit, ypos, color=ROSE, lw=1.2)
    for row, y in zip(pts.itertuples(index=False), ypos):
        ax.plot([row.low_lat, row.high_lat], [y, y], color="0.15", lw=0.85)
        ax.plot(row.crossing_lat, y, "o", ms=4.2, mfc="white", mec="0.15", mew=0.85)

    ax.set_yticks(ypos, [f"{p[:4]}–{p[-2:]}" for p in pts["period"]])
    ax.set_ylim(-0.5, len(pts) - 0.35)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)

    p_sp = "< 0.01" if tr["p_spatial"] < 0.01 else f"= {tr['p_spatial']:.2f}"
    p_tm = "< 0.01" if tr["p_time"] < 0.01 else f"= {tr['p_time']:.2f}"
    ax.text(
        0.02, 0.03,
        f"Trend {tr['deg_per_decade']:+.1f}°/decade\n"
        rf"$P_{{\mathrm{{spatial}}}}$ {p_sp}" + "\n"
        + rf"$P_{{\mathrm{{time}}}}$ {p_tm}",
        transform=ax.transAxes,
        va="bottom",
        fontsize=9,
        linespacing=1.1,
    )

    # Pooled GPP vs 8-day SIF
    for y, row, col in [(1, gpp_cross, ROSE), (0, sif_cross, GREEN)]:
        ax_pool.plot([row["low_lat"], row["high_lat"]], [y, y], color=col, lw=1.0)
        ax_pool.plot(row["crossing_lat"], y, "D", color=col, ms=4)

    ax_pool.set_yticks([1, 0], ["GPP pooled", "SIF 8-day"])
    ax_pool.set_ylim(-0.65, 1.65)
    ax_pool.set_xticks(np.arange(20, 51, 5))
    ax_pool.set_xlabel("Transition latitude (°N)")


def main():
    crossings = pd.read_csv(FIG_DIR / "figure1_crossings.csv")
    pooled = crossings[
        (crossings["period"] == "2009-2024") & (crossings["sample"] == "available_cells")
    ].set_index("product")
    gpp_cross, sif_cross = pooled.loc["GPP"], pooled.loc["SIF"]

    fig = plt.figure(figsize=(7.2, 5.6))
    ax_map = fig.add_axes([0.11, 0.55, 0.79, 0.40], projection=ccrs.PlateCarree())
    ax_cb = fig.add_axes([0.91, 0.55, 0.015, 0.40])
    ax_prof = fig.add_axes([0.11, 0.16, 0.44, 0.31])
    ax_area = fig.add_axes([0.11, 0.08, 0.44, 0.08])
    ax_per = fig.add_axes([0.65, 0.19, 0.32, 0.28])
    ax_pool = fig.add_axes([0.65, 0.08, 0.32, 0.095])

    draw_map(fig, ax_map, ax_cb, gpp_cross)
    draw_lat_profile(ax_prof, ax_area, gpp_cross)
    draw_transitions(ax_per, ax_pool, crossings, gpp_cross, sif_cross)

    for ax, tag in [(ax_map, "a"), (ax_prof, "b"), (ax_per, "c")]:
        ax.annotate(
            f"({tag})", (0, 1), xycoords="axes fraction",
            xytext=(-26, 4), textcoords="offset points",
            va="bottom", fontsize=11, weight="bold",
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"figure_01.{ext}", dpi=400 if ext == "png" else 100, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
