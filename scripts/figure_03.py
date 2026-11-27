"""Figure 3: flux-tower observations of heatwave GPP response."""

import json
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = DATA_DIR / "fig3"
OUT_DIR = ROOT / "outputs" / "figures"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GPP_CMAP = LinearSegmentedColormap.from_list(
    "GPP",
    [(0.0, ORANGE), (0.47, "#FBE8DD"), (0.50, "white"), (0.53, "#E4F1F8"), (1.0, BLUE)],
)
RESP_NORM = Normalize(-1, 1)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def load_coastline():
    raw = json.loads((DATA_DIR / "natural_earth_110m_coastline.geojson").read_text(encoding="utf-8"))
    return [shape(f["geometry"]) for f in raw["features"]]


def draw_within_site(ax, sites, eff):
    events = pd.read_csv(FIG_DIR / "figure3_events.csv")
    bins = pd.read_csv(FIG_DIR / "figure3_event_bins.csv")

    # Display window (-105 to 86 C day)
    xlim = np.array([-105.0, 86.0])
    for b in sites["slope_per_c_day"]:
        ax.plot(xlim, b * xlim, color="0.78", lw=0.45, alpha=0.4, zorder=0)

    ax.scatter(events["shift_c_days"], events["gpp_gC_m2"], s=8, facecolor="0.68", edgecolor="none", alpha=0.3, rasterized=True, zorder=1)
    ax.errorbar(
        bins["shift_c_days"], bins["gpp_gC_m2"], yerr=1.96 * bins["gpp_se"],
        fmt="o", ms=3.2, mfc="white", mec="0.1", mew=0.75,
        ecolor="0.4", color="0.1", elinewidth=0.7, capsize=1.3, zorder=3,
    )

    x = np.linspace(xlim[0], xlim[1], 240)
    slope = eff["estimate"] / eff["step_c_days"]
    lo = eff["low"] * x / eff["step_c_days"]
    hi = eff["high"] * x / eff["step_c_days"]
    ax.fill_between(x, np.minimum(lo, hi), np.maximum(lo, hi), color="0.86", lw=0, zorder=1)
    ax.plot(x, slope * x, color=BLUE, lw=1.25, zorder=4)

    ax.axhline(0, color="0.55", lw=0.55)
    ax.axvline(0, color="0.55", lw=0.55)
    ax.set_xlim(xlim)
    ax.set_ylim(-70, 75)
    ax.set_xticks([-100, -50, 0, 50])
    ax.set_yticks([-50, -25, 0, 25, 50, 75])
    ax.set_xlabel("Thermal shift (°C day)")
    ax.set_ylabel("Cumulative GPP response\n(g C m$^{-2}$ event$^{-1}$)")
    ax.text(
        0.05, 0.94,
        f"Slope = {slope:+.2f}\n" + rf"$P$ = {eff['p_value']:.2f}",
        transform=ax.transAxes, va="top", color=BLUE, fontsize=9, linespacing=1.15,
    )


def draw_site_map(fig, ax, cax, sites):
    forest = pd.read_csv(DATA_DIR / "fig1" / "figure1_cells.csv", usecols=["lat", "lon"])

    proj = ccrs.PlateCarree()
    ax.set_extent([-180, 180, -60, 80], crs=proj)
    ax.add_geometries(load_coastline(), proj, facecolor="none", edgecolor="0.35", linewidth=0.4, zorder=1.5)
    ax.scatter(forest["lon"], forest["lat"], s=0.08, marker="s", c="0.9", lw=0, transform=proj, rasterized=True)

    sc = ax.scatter(
        sites["lon"], sites["lat"],
        s=12 + 2.1 * sites["n_events"],
        c=sites["gpp_sd"], cmap=GPP_CMAP, norm=RESP_NORM,
        edgecolor="white", linewidth=0.45, transform=proj, zorder=3,
    )

    ax.spines["geo"].set(color="0.15", linewidth=0.8)
    ax.set_xticks([-120, -60, 0, 60, 120], crs=proj)
    ax.set_yticks([-30, 0, 30, 60], crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter(number_format=".0f"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".0f"))
    ax.tick_params(length=2, pad=1.5)

    handles = [
        Line2D([], [], marker="o", ls="", mfc="0.75", mec="white", mew=0.45, ms=np.sqrt(12 + 2.1 * n), label=str(n))
        for n in (5, 12, 20)
    ]
    ax.legend(
        handles=handles, title="Matched events", loc="lower left", ncol=3,
        fontsize=9, title_fontsize=9, handletextpad=0.25, columnspacing=0.55, borderaxespad=0.35, markerscale=1.1,
    )

    cb = fig.colorbar(
        sc, cax=cax, orientation="horizontal", extend="both", extendfrac=0.025,
        ticks=[-1, -0.5, 0, 0.5, 1], format=lambda v, _: f"{v:.2f}".replace("-", "−"),
    )
    cb.ax.tick_params(pad=1, length=2)


def draw_lat_profile(fig, ax, sites, slope_p):
    curve = pd.read_csv(FIG_DIR / "figure3_latitude.csv")
    ax.axvline(0, color="0.6", lw=0.55, zorder=1)
    ax.fill_betweenx(curve["lat"], curve["ci_low"], curve["ci_high"], color="0.75", alpha=0.45, edgecolor="none", zorder=0.5)
    ax.plot(curve["gpp_sd"], curve["lat"], color="0.25", lw=0.85)

    bands = 10 * np.floor(sites["lat"] / 10)
    for lat0, grp in sites.groupby(bands):
        vals = grp["gpp_sd"]
        n = len(grp)
        mu = vals.mean()
        err = 1.96 * vals.std(ddof=1) / np.sqrt(n) if n > 1 else None
        ax.errorbar(
            mu, lat0 + 5, xerr=err, fmt="o", ms=4,
            mfc=GPP_CMAP(RESP_NORM(mu)), mec="white", mew=0.55,
            color="0.25", ecolor="0.3", elinewidth=0.75, capsize=1.4, zorder=3,
        )
        ax.text(
            -1.82, lat0 + 5, f"n={n}", va="center", fontsize=9, color="0.25",
            zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.25),
        )

    ax.set_xlim(-1.9, 1.2)
    ax.set_ylim(-60, 80)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-30, 0, 30, 60])
    ax.tick_params(axis="y", labelleft=False)

    p_txt = "P < 0.001" if slope_p < 0.001 else f"P = {slope_p:.3f}"
    fig.text(0.95, 0.54, p_txt, ha="center", va="center", color="0.25", fontsize=9)


def draw_topt_panel(ax, sites):
    bg = pd.read_csv(FIG_DIR / "figure3_forest_topt.csv")
    # 5-deg latitude x 24 Topt bins; area scaled to 10^4 km^2 before log1p
    area, lat_edges, opt_edges = np.histogram2d(
        bg["lat"], bg["topt_c"],
        bins=[np.linspace(-60, 80, 29), np.linspace(12, 32, 25)],
        weights=bg["area_m2"],
    )
    ax.pcolormesh(lat_edges, opt_edges, np.log1p(area.T / 1e10), cmap="Greys", shading="auto", rasterized=True)

    markers = {"ENF": "o", "EBF": "s", "DNF": "^", "DBF": "D", "MF": "P"}
    handles = []
    for pft, m in markers.items():
        g = sites[sites["igbp"] == pft]
        ax.scatter(g["lat"], g["topt_c"], s=24, marker=m, facecolor="white", edgecolor="0.1", linewidth=0.65)
        handles.append(Line2D([], [], marker=m, ms=5, ls="", mfc="white", mec="0.1", label=pft))

    ax.legend(
        handles=handles, loc="upper left", ncol=2, fontsize=9,
        columnspacing=0.65, handletextpad=0.3, labelspacing=0.25, borderpad=0.25,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
    )

    ax.set_xlim(-60, 80)
    ax.set_ylim(10, 34)
    ax.set_xticks([-50, -25, 0, 25, 50, 75])
    ax.set_yticks([10, 15, 20, 25, 30])
    ax.set_xlabel("Latitude (°N)")
    ax.set_ylabel("Temperature optimum\n(°C)")


def plot_ci_point(ax, y, est, lo, hi, color, marker, fill):
    ax.plot([lo, hi], [y, y], color=color, lw=1.05, solid_capstyle="round")
    ax.scatter(est, y, s=20, marker=marker, facecolor=fill, edgecolor=color, linewidth=0.8, zorder=3)


def draw_estimates(ax_eff, ax_lat, effects, crossings):
    for y, phase, col, m, fill in [(2, "event", BLUE, "D", BLUE), (1, "pre7", "0.55", "o", "white")]:
        row = effects.loc[phase]
        plot_ci_point(ax_eff, y, row["estimate"], row["low"], row["high"], col, m, fill)
        dx = 0 if phase == "event" else 8
        ha = "center" if phase == "event" else "left"
        ax_eff.annotate(
            f"{row['estimate']:+.2f}", (row["estimate"], y),
            xytext=(dx, 8), textcoords="offset points",
            ha=ha, va="bottom", fontsize=9, color=col,
        )

    ax_eff.axvline(0, color="0.55", lw=0.5)
    ax_eff.set_yticks([2, 1], ["Heatwave\nresponse", "Pre-event\ncontrol"])
    ax_eff.set_xlim(-0.6, 2.35)
    ax_eff.set_ylim(0.5, 2.5)
    ax_eff.set_xticks([0, 1, 2])
    ax_eff.set_xlabel("GPP change per 10 °C day\n(g C m$^{-2}$)")
    ax_eff.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    rows = [
        (("GPP crossing", "satellite"), "FluxSat\nGPP", "D"),
        (("GPP crossing", "tower"), "Tower\nGPP", "o"),
        (("thermal shift crossing", "gridded"), "Gridded\nthermal shift", "D"),
        (("thermal shift crossing", "tower"), "Tower\nthermal shift", "o"),
    ]
    levels = [4, 3, 2, 1]
    for y, (key, _, m) in zip(levels, rows):
        row = crossings.loc[key]
        plot_ci_point(ax_lat, y, row["estimate"], row["low"], row["high"], "0.25", m, "0.25")

    sat = crossings.loc[("GPP crossing", "satellite")]
    ax_lat.axvspan(sat["low"], sat["high"], color="0.92", zorder=-3)
    ax_lat.set_yticks(levels, [lbl for _, lbl, _ in rows])
    ax_lat.set_xlim(0, 54)
    ax_lat.set_ylim(0.85, 4.15)
    ax_lat.set_xticks([0, 20, 40])
    ax_lat.set_xlabel("Transition latitude (°N)")

    for ax in (ax_eff, ax_lat):
        ax.tick_params(axis="y", pad=4)
        for lbl in ax.get_yticklabels():
            lbl.set_multialignment("right")
            lbl.set_linespacing(1)


def main():
    sites = pd.read_csv(FIG_DIR / "figure3_sites.csv")
    est = pd.read_csv(FIG_DIR / "figure3_estimates.csv")
    effects = est[est["quantity"] == "GPP change"].set_index("phase")
    slope_p = est.loc[est["quantity"] == "GPP latitude slope", "p_value"].item()
    crossings = est[est["quantity"].isin(["GPP crossing", "thermal shift crossing"])].set_index(["quantity", "source"])

    fig = plt.figure(figsize=(9.3, 5.6))
    top, bot, h = 0.60, 0.12, 0.34

    ax_sc = fig.add_axes([0.08, top, 0.25, h])
    ax_map = fig.add_axes([0.38, top, 0.53, h], projection=ccrs.PlateCarree())
    ax_prof = fig.add_axes([0.92, top, 0.07, h])
    ax_cb = fig.add_axes([0.39, 0.54, 0.31, 0.015])
    ax_opt = fig.add_axes([0.08, bot, 0.25, h])
    ax_eff = fig.add_axes([0.45, bot, 0.22, h])
    ax_lat = fig.add_axes([0.77, bot, 0.22, h])

    for ax in (ax_sc, ax_eff):
        ax.tick_params(length=3, width=0.8)
        ax.spines["left"].set_linewidth(1.0)
        ax.spines["bottom"].set_linewidth(1.0)

    draw_within_site(ax_sc, sites, effects.loc["event"])
    draw_site_map(fig, ax_map, ax_cb, sites)
    fig.text(0.71, 0.54, "Mean cumulative\nGPP response (SD)", va="center", fontsize=10)
    draw_lat_profile(fig, ax_prof, sites, slope_p)
    draw_topt_panel(ax_opt, sites)
    draw_estimates(ax_eff, ax_lat, effects, crossings)

    for tag, x, y in [("a", 0.04, 0.96), ("b", 0.34, 0.96), ("c", 0.04, 0.47), ("d", 0.34, 0.47)]:
        fig.text(x, y, f"({tag})", va="bottom", fontsize=11, weight="bold")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"figure_03.{ext}", dpi=400, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
