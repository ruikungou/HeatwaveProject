"""Figure 4: soil moisture modification of GPP response."""

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "fig4"
OUT_DIR = ROOT / "outputs" / "figures"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREY = "#8A8A8A"
TOPT_LBL = r"$T_{\mathrm{opt}}$"
GPP_CMAP = LinearSegmentedColormap.from_list(
    "GPP",
    [(0.0, ORANGE), (0.47, "#FBE8DD"), (0.50, "white"), (0.53, "#E4F1F8"), (1.0, BLUE)],
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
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


def fmt_2f(val, _):
    return f"{val:.2f}".replace("-", "−")


def draw_surface(fig, ax):
    surf_df = pd.read_csv(DATA_DIR / "figure4_gpp_surface.csv")
    surf = surf_df.pivot(index="moisture_sd", columns="shift_sd", values="gpp_sd")

    vmax = 1.2
    cf = ax.contourf(surf.columns, surf.index, surf.to_numpy(), levels=np.linspace(-vmax, vmax, 17), cmap=GPP_CMAP, extend="both")
    ax.contour(surf.columns, surf.index, surf.to_numpy(), levels=[0], colors="0.1", linewidths=1.0)

    ax.axvline(0, color="0.4", lw=0.55)
    ax.axhline(0, color="0.4", lw=0.55)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_xticks(np.arange(-3, 4))
    ax.set_yticks(np.arange(-3, 4))
    ax.set_xlabel("Thermal shift (standardized)")
    ax.set_ylabel("Soil moisture (standardized)")

    handles = [
        Line2D([], [], color="0.25", lw=0.85, ls="--", label="Events enclosed"),
        Line2D([], [], color="0.1", lw=1.15, label="Zero-response contour"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1), fontsize=9, handlelength=1.8, handleheight=1.25, handletextpad=0.45)

    cb = fig.colorbar(cf, ax=ax, orientation="horizontal", fraction=0.05, pad=0.19, aspect=48)
    cb.set_label("Cumulative GPP response (standardized)")
    cb.ax.xaxis.set_major_formatter(fmt_2f)
    cb.ax.tick_params(length=2, pad=3.5)

    # Event density contours
    dens_df = pd.read_csv(DATA_DIR / "figure4_event_density.csv")
    dens = dens_df.pivot(index="moisture_sd", columns="shift_sd", values="density")
    cuts = pd.read_csv(DATA_DIR / "figure4_contours.csv").sort_values("density_cutoff")

    cs = ax.contour(
        dens.columns, dens.index, dens.to_numpy(),
        levels=cuts["density_cutoff"], colors="0.25",
        linewidths=[0.6, 0.65, 0.75], linestyles="--", zorder=3,
    )
    lbl_map = {r.density_cutoff: f"{r.event_fraction:.0%}" for r in cuts.itertuples()}
    ax.clabel(cs, fmt=lbl_map, inline=True, inline_spacing=4, fontsize=9)


def draw_moisture_curves(ax):
    df = pd.read_csv(DATA_DIR / "figure4_moisture_curves.csv")
    ax.axhline(0, color="0.55", lw=0.6)
    ax.axvline(0, color="0.55", lw=0.6)

    curves = {}
    for cond, lbl, col, ls in [("original", "Original", "0.4", "--"), ("increased", "+5%", BLUE, "-")]:
        c = df[df["moisture"] == cond].sort_values("shift_sd")
        curves[cond] = c
        ax.fill_between(c["shift_sd"], c["ci_low"], c["ci_high"], color=col, alpha=0.12, lw=0, zorder=1)
        ax.plot(c["shift_sd"], c["gpp_sd"], color=col, ls=ls, lw=1.35, label=lbl, zorder=3)

    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-1.45, 1.25)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("Thermal shift (standardized)")
    ax.set_ylabel("Cumulative GPP\n(standardized)")
    ax.yaxis.set_major_formatter(fmt_2f)

    ax.text(0.25, 0.99, "Away from " + TOPT_LBL, transform=ax.transAxes, ha="center", va="top", fontsize=9, color="0.35")
    ax.text(0.75, 0.99, "Toward " + TOPT_LBL, transform=ax.transAxes, ha="center", va="top", fontsize=9, color="0.35")
    ax.legend(
        title="Soil moisture", loc="lower right", bbox_to_anchor=(0.99, 0.08),
        fontsize=9, title_fontsize=9, handlelength=1.3, handletextpad=0.4, borderpad=0.15, labelspacing=0.35,
    )

    # Relative change arrows at x = +/-2.25
    c0, c1 = curves["original"], curves["increased"]
    for x, noun, pos in [(-2.25, "loss", (0.10, 0.10)), (2.25, "gain", (0.52, 0.77))]:
        y0 = np.interp(x, c0["shift_sd"], c0["gpp_sd"])
        y1 = np.interp(x, c1["shift_sd"], c1["gpp_sd"])
        pct = abs(y1) / abs(y0) - 1.0
        word = "more" if pct > 0 else "less"
        ax.text(*pos, f"{abs(pct):.0%} {word}\n{noun}", transform=ax.transAxes, va="center", fontsize=8, color=BLUE, zorder=6)
        ax.annotate("", xy=(x, y1), xytext=(x, y0), zorder=5, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, mutation_scale=6, shrinkA=0, shrinkB=0))


def plot_ci(ax, y, row, color, marker, fill):
    ax.plot([row["ci_low"], row["ci_high"]], [y, y], color=color, lw=1.05, solid_capstyle="round")
    ax.scatter(row["estimate"], y, s=20, marker=marker, facecolor=fill, edgecolor=color, linewidth=0.8, zorder=3)


def draw_grid_effects(ax, effects):
    sub = effects[effects["source"] == "grid"].set_index("direction")
    for y, key in [(2, "toward_topt"), (1, "away_from_topt")]:
        row = sub.loc[key]
        sig = (row["ci_low"] > 0) or (row["ci_high"] < 0)
        col = (BLUE if row["estimate"] > 0 else ORANGE) if sig else GREY
        plot_ci(ax, y, row, col, "D" if sig else "o", col if sig else "white")
        ax.annotate(f"{row['estimate']:+.2f}", (row["estimate"], y), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=col)

    ax.axvline(0, color="0.55", lw=0.6)
    ax.set_yticks([2, 1], ["Toward\n" + TOPT_LBL, "Away from\n" + TOPT_LBL])
    ax.set_xlim(-0.24, 0.28)
    ax.set_ylim(0.45, 2.55)
    ax.set_xticks([-0.2, 0, 0.2])
    ax.set_xlabel("Moisture modification")
    ax.xaxis.set_major_formatter(fmt_2f)


def draw_tower_effects(ax, effects):
    sub = effects[effects["source"] == "tower"].set_index(["moisture", "phase"])
    for y_top, variant in [(4, "sensor_median"), (2, "depth_weighted")]:
        plot_ci(ax, y_top, sub.loc[(variant, "heatwave")], BLUE, "D", BLUE)
        plot_ci(ax, y_top - 1, sub.loc[(variant, "pre7")], GREY, "o", "white")

    ax.axvline(0, color="0.55", lw=0.6)
    ax.set_yticks([4, 3, 2, 1], ["All sensors\nheatwave", "All sensors\npre-event", "Depth weighted\nheatwave", "Depth weighted\npre-event"])
    ax.tick_params(axis="y", pad=3)
    for lbl in ax.get_yticklabels():
        lbl.set_multialignment("right")
        lbl.set_linespacing(1)
    ax.set_xlim(-0.25, 0.9)
    ax.set_ylim(0.65, 4.35)
    ax.set_xticks([0, 0.3, 0.6, 0.9])
    ax.set_xlabel("Moisture modification")
    ax.xaxis.set_major_formatter(fmt_2f)


def main():
    effects = pd.read_csv(DATA_DIR / "figure4_moisture_effects.csv")

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1], hspace=0.30, left=0.08, right=0.98, top=0.95, bottom=0.12)
    ax_surf = fig.add_subplot(gs[0])
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.46)
    ax_curv, ax_grid, ax_twr = [fig.add_subplot(gs_bot[i]) for i in range(3)]

    draw_surface(fig, ax_surf)
    draw_moisture_curves(ax_curv)
    draw_grid_effects(ax_grid, effects)
    draw_tower_effects(ax_twr, effects)

    ax_curv.yaxis.set_label_coords(-0.22, 0.5)
    for ax in (ax_curv, ax_grid, ax_twr):
        ax.xaxis.set_label_coords(0.5, -0.15)

    for ax, tag, x, y in [(ax_surf, "a", -0.06, 1.03), (ax_curv, "b", -0.20, 1.03), (ax_grid, "c", -0.24, 1.03), (ax_twr, "d", -0.22, 1.03)]:
        ax.text(x, y, f"({tag})", transform=ax.transAxes, va="bottom", fontsize=11, weight="bold")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"figure_04.{ext}", dpi=400 if ext == "png" else 100, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
