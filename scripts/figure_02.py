"""Figure 2: regional thermal shifts and GPP response."""

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "fig2"
OUT_DIR = ROOT / "outputs" / "figures"

REGIONS = ["Tropical forests", "Northern mid-latitude forests", "Northern forests"]
BLUE = "#0072B2"
PALE_BLUE = "#DDEBF7"
TOPT_LBL = r"$T_{\mathrm{opt}}$"
GPP_UNIT = r"(g C m$^{-2}$ event$^{-1}$)"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def draw_schematic(ax, title, t_exp, t_opt, t_hw, color):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 1.15, f"{title} (schematic)", ha="center", va="bottom", fontsize=10)
    ax.annotate("", (0.95, 0.2), (0.05, 0.2), arrowprops=dict(arrowstyle="->", lw=0.65, color="0.5"))
    ax.plot([t_opt, t_opt], [0.1, 0.85], color="0.45", lw=0.75)
    ax.text(t_opt, 0.0, TOPT_LBL, ha="center", va="top", fontsize=9)

    ax.annotate(
        "", (t_hw, 0.55), (t_exp, 0.55),
        arrowprops=dict(arrowstyle="-|>", lw=1.4, color=color, shrinkA=3, shrinkB=3, mutation_scale=9),
    )
    ax.plot(t_exp, 0.55, "o", ms=4, mfc="white", mec=color, mew=0.8, zorder=5)
    ax.plot(t_hw, 0.55, "o", ms=4, mfc=color, mec=color, mew=0.8, zorder=5)
    ax.text(t_exp, 0.82, "Expected", ha="center", va="bottom", fontsize=9)
    ax.text(t_hw, 0.82, "Heatwave", ha="center", va="bottom", fontsize=9)
    ax.text(0.05, 0.0, "Cooler", ha="left", va="top", color="0.35", fontsize=9)
    ax.text(0.95, 0.0, "Warmer", ha="right", va="top", color="0.35", fontsize=9)


def draw_phase_panel(ax, region, stats, dens_df):
    # Shaded region: y < -2x where |x + y| < |x| (moves toward Topt)
    x = np.linspace(-20, 0, 300)
    ax.fill_between(x, 0, np.minimum(-2 * x, 13), color=PALE_BLUE, zorder=0)
    ax.axvline(0, color="0.45", lw=0.65, zorder=1)
    ax.plot([-6.5, 0], [13, 0], color="0.4", lw=0.75, ls="--", zorder=2)

    grid = dens_df.pivot(index="margin_c", columns="warming_c", values="density")
    X, Y = np.meshgrid(grid.index, grid.columns, indexing="ij")
    levels = [0.06, 0.18, 0.38, 0.62, 0.88, 1.01]
    ax.contourf(X, Y, grid.to_numpy(), levels=levels, cmap="Greys", alpha=0.6, antialiased=True, zorder=3)
    ax.contour(X, Y, grid.to_numpy(), levels=levels[1:-1], colors="0.35", linewidths=[0.35, 0.45, 0.55, 0.65], alpha=0.8, zorder=4)

    mx, my = stats["margin_median_c"], stats["warming_median_c"]
    ax.errorbar(
        mx, my,
        xerr=[[mx - stats["margin_q25_c"]], [stats["margin_q75_c"] - mx]],
        yerr=[[my - stats["warming_q25_c"]], [stats["warming_q75_c"] - my]],
        fmt="D", ms=4.2, mfc="white", mec="0.2", mew=0.8,
        ecolor="0.2", elinewidth=0.8, capsize=1.8, zorder=6,
    )

    ax.set_xlim(-20, 5)
    ax.set_ylim(0, 13)
    ax.set_xticks(np.arange(-20, 6, 5))
    ax.set_yticks(np.arange(0, 13, 2))
    ax.set_title(region, pad=4)

    ax.text(-18.8, 12.2, "Moves toward\n" + TOPT_LBL, ha="left", va="top", color="0.2", fontsize=9, linespacing=1.1, zorder=8)
    ax.text(
        4.3, 12.2, "Moves away\nfrom " + TOPT_LBL,
        ha="right", va="top", color="0.2", fontsize=9, linespacing=1.1, zorder=8,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.8),
    )


def draw_regional_shifts(ax, states):
    ax.axvline(0, lw=0.65, color="0.45", zorder=1)
    for y, reg in zip([2, 1, 0], REGIONS):
        row = states.loc[reg]
        ax.plot([row["shift_q25_c"], row["shift_q75_c"]], [y, y], color="0.2", lw=1.25, solid_capstyle="round", zorder=3)
        ax.plot(row["shift_median_c"], y, "D", ms=4.6, mfc="white", mec="0.2", mew=0.9, zorder=4)
        if reg == "Tropical forests":
            ax.text(-3.1, y - 0.25, f"{1 - row['fraction_toward']:.0%} away", ha="center", va="top", fontsize=9, color="0.3")
        else:
            ax.text(8.8, y - 0.25, f"{row['fraction_toward']:.0%} toward", ha="right", va="top", fontsize=9, color="0.3")

    ax.set_ylim(-0.75, 2.75)
    ax.set_xlim(-6.2, 9.2)
    ax.set_xticks([-6, -3, 0, 3, 6, 9])
    ax.set_yticks([2, 1, 0], ["Tropical", "Mid-\nlatitude", "Northern"])
    ax.set_xlabel("Mean episode thermal shift (°C)")

    ax.text(-3.1, 0.97, "Away from\n" + TOPT_LBL, transform=ax.get_xaxis_transform(), ha="center", va="top", color="0.4", fontsize=9, linespacing=1)
    ax.text(4.6, 0.97, "Toward\n" + TOPT_LBL, transform=ax.get_xaxis_transform(), ha="center", va="top", color="0.4", fontsize=9, linespacing=1)


def draw_lat_profiles(ax_shift, ax_gpp):
    curves = pd.read_csv(DATA_DIR / "figure2_latitude.csv")
    # Main 9-df spline specification
    curves = curves[curves["spline_df"] == 9]

    specs = [
        (ax_shift, "thermal_shift", "Episode dose\n(°C days)", BLUE),
        (ax_gpp, "gpp_response", "GPP response\n" + GPP_UNIT, "0.2"),
    ]
    for ax, col, ylabel, color in specs:
        c = curves[curves["outcome"] == col].sort_values("lat")
        ax.fill_between(c["lat"], c["ci_low"], c["ci_high"], color="0.82", lw=0)
        ax.plot(c["lat"], c["estimate"], color=color, lw=1.15)
        ax.axhline(0, color="0.55", lw=0.6)
        ax.axvspan(c["zero_low_lat"].iloc[0], c["zero_high_lat"].iloc[0], color="0.92", zorder=-2)
        ax.set_xlim(-5, 65)
        ax.set_xticks([0, 20, 40, 60])
        ax.set_ylabel(ylabel)

    ax_shift.set_yticks([-20, 0, 20, 40])
    ax_shift.tick_params(labelbottom=False)
    ax_gpp.set_yticks([-2, 0, 2, 4])
    ax_gpp.set_xlabel("Latitude (°N)")


def draw_within_cell(ax):
    bins = pd.read_csv(DATA_DIR / "figure2_gpp_response.csv")
    eff = bins.iloc[0]
    x = bins["shift_c_days"]

    ax.errorbar(
        x, bins["gpp_gC_m2"], yerr=1.96 * bins["gpp_se"],
        fmt="o", ms=3, mfc="white", mec="0.15", mew=0.65,
        color="0.15", ecolor="0.6", elinewidth=0.55, zorder=3,
    )

    x_line = np.linspace(x.min(), x.max(), 200)
    steps = x_line / eff["step_c_days"]
    lo, hi = steps * eff["effect_low"], steps * eff["effect_high"]
    ax.fill_between(x_line, np.minimum(lo, hi), np.maximum(lo, hi), color=PALE_BLUE, lw=0, zorder=1)
    ax.plot(x_line, steps * eff["effect_per_step"], color=BLUE, lw=1.05)

    ax.axhline(0, color="0.6", lw=0.55)
    ax.axvline(0, color="0.6", lw=0.55)
    ax.set_xticks([-20, 0, 20, 40])
    ax.set_xlabel("Adjusted thermal shift (°C day)")
    ax.set_ylabel("Adjusted cumulative GPP response\n" + GPP_UNIT)
    ax.xaxis.label.set_x(0.43)

    # Step annotation (+10 C day)
    x0, x1 = 16.0, 16.0 + eff["step_c_days"]
    y0, y1 = np.array([x0, x1]) * eff["effect_per_step"] / eff["step_c_days"]
    arr = dict(arrowstyle="-|>", color=BLUE, lw=0.95, mutation_scale=7.5, shrinkA=0, shrinkB=0)
    ax.annotate("", (x1, y0), (x0, y0), arrowprops=arr, zorder=6)
    ax.annotate("", (x1, y1), (x1, y0), arrowprops=arr, zorder=6)
    ax.text((x0 + x1) / 2, y0 - 0.25, f"{eff['step_c_days']:+g}", va="center", ha="center", color=BLUE, fontsize=8, zorder=7)
    ax.text(x1 + 1, (y0 + y1) / 2 - 0.08, f"{eff['effect_per_step']:+.2f}", va="center", color=BLUE, fontsize=8, zorder=7)

    p = eff["p_value"]
    p_txt = r"$P$ < 0.001" if p < 0.001 else rf"$P$ = {p:.3f}"
    ax.text(0.05, 0.94, p_txt, transform=ax.transAxes, va="top", color="0.15", fontsize=8, zorder=7)


def main():
    states = pd.read_csv(DATA_DIR / "figure2_regions.csv").set_index("region")
    density = pd.read_csv(DATA_DIR / "figure2_temperature_density.csv")

    fig = plt.figure(figsize=(7.2, 6.3))

    # Top schematics
    ax_s1 = fig.add_axes([0.09, 0.88, 0.41, 0.08])
    draw_schematic(ax_s1, "Tropical forests", 0.38, 0.36, 0.80, "0.3")
    ax_s2 = fig.add_axes([0.56, 0.88, 0.41, 0.08])
    draw_schematic(ax_s2, "Northern forests", 0.16, 0.69, 0.75, BLUE)

    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1], hspace=0.43, left=0.09, right=0.98, bottom=0.08, top=0.81)

    # Panel (a): regional phase-space densities
    gs_top = gs[0].subgridspec(1, 3, wspace=0.09)
    axes_top = [fig.add_subplot(gs_top[i]) for i in range(3)]
    for ax, reg in zip(axes_top, REGIONS):
        draw_phase_panel(ax, reg, states.loc[reg], density[density["region"] == reg])
    for ax in axes_top[1:]:
        ax.tick_params(labelleft=False)
    axes_top[0].set_ylabel("Heatwave warming (°C)")
    axes_top[1].set_xlabel("Expected temperature − " + TOPT_LBL + " (°C)")

    h_line = Line2D([], [], ls="--", color="0.4", lw=0.75, label="Same distance to " + TOPT_LBL)
    h_med = Line2D([], [], marker="D", ls="", mfc="white", mec="0.2", ms=6, label="Median (IQR)")
    for ax, handle in [(axes_top[0], h_line), (axes_top[2], h_med)]:
        ax.legend(handles=[handle], loc="lower left", bbox_to_anchor=(0, -0.24), fontsize=9, handlelength=1.6, handleheight=1.2, handletextpad=0.45)

    # Bottom row: (b) regional shifts, (c) latitude profiles, (d) within-cell response
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[1.05, 1.0, 1.05], wspace=0.58)
    ax_reg = fig.add_subplot(gs_bot[0])
    gs_prof = gs_bot[1].subgridspec(2, 1, hspace=0.08)
    ax_shift = fig.add_subplot(gs_prof[0])
    ax_gpp = fig.add_subplot(gs_prof[1])
    ax_resp = fig.add_subplot(gs_bot[2])

    draw_regional_shifts(ax_reg, states)
    draw_lat_profiles(ax_shift, ax_gpp)
    draw_within_cell(ax_resp)

    fig.text(0.04, 0.97, "(a)", va="bottom", fontsize=11, weight="bold")
    ax_reg.text(-0.23, 1.03, "(b)", transform=ax_reg.transAxes, va="bottom", fontsize=11, weight="bold")
    ax_shift.text(-0.20, 1.06, "(c)", transform=ax_shift.transAxes, va="bottom", fontsize=11, weight="bold")
    ax_resp.text(-0.22, 1.03, "(d)", transform=ax_resp.transAxes, va="bottom", fontsize=11, weight="bold")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"figure_02.{ext}", dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
