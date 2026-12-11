"""
Manuscript figures (Figs. 2–4, 5A–B, 6, 7, 8). Each function returns the
matplotlib Figure and saves PNG + PDF to outputs/figures/.
"""
from __future__ import annotations

import string

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import config as C  # noqa: E402

SEX_COL = {"female": C.COL_FEMALE, "male": C.COL_MALE}
STAGE_MRK = {"fetal": C.MRK_FETAL, "neonatal": C.MRK_NEO}
FIG_DIR = C.OUT_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})

Y_LABELS = {
    "vol_tbv": "Total brain volume (mm³)", "vol_cgm": "Cortical GM volume (mm³)",
    "vol_wm": "White matter volume (mm³)", "vol_csf": "CSF volume (mm³)",
    "vol_ventricles": "Ventricle volume (mm³)", "vol_cerebellum": "Cerebellum volume (mm³)",
    "vol_dgm": "Deep GM volume (mm³)", "vol_brainstem": "Brainstem volume (mm³)",
    "rel_cgm": "Cortical GM / TBV", "rel_wm": "White matter / TBV", "rel_csf": "CSF / TBV",
    "rel_ventricles": "Ventricles / TBV", "rel_cerebellum": "Cerebellum / TBV",
    "rel_dgm": "Deep GM / TBV", "rel_brainstem": "Brainstem / TBV",
    "mean_curvature": "Mean curvature", "gaussian_curvature": "Gaussian curvature",
    "curvedness_index": "Curvedness index", "folding_index": "Folding index",
    "shape_index": "Shape index", "lgi": "LGI", "sulc": "Sulcal depth (mm)",
    "dpf": "Depth potential function", "thickness": "Cortical thickness (mm)",
    "surface_area": "Surface area (mm²)",
}
AGE_LABEL = "Postmenstrual age (weeks)"


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    print(f"[FIGURE] {FIG_DIR / name}.png")


def _letter(ax, i, x=-0.18, y=1.08):
    ax.text(x, y, string.ascii_uppercase[i], transform=ax.transAxes, fontsize=16,
            fontweight="bold", va="bottom")


def _grid(stage, m):
    """Age grid for drawing a model: its training range, extended for the
    neonatal stage to the oldest external scan (≤ 45.5 weeks)."""
    lo, hi = m.age_min, m.age_max
    if stage == "neonatal":
        hi = max(hi, 45.5)
    return np.linspace(lo, hi, 200)


def draw_model(ax, models, key, sex, stage, color=None, ls="-", band=True, lw=2, label=None):
    m = models.get((key, stage, sex))
    if m is None:
        return
    g = _grid(stage, m)
    lo, med, hi = m.quantile(g, [0.025, 0.5, 0.975])
    c = color or SEX_COL[sex]
    if band:
        ax.fill_between(g, lo, hi, color=c, alpha=0.18, lw=0)
    ax.plot(g, med, color=c, ls=ls, lw=lw, label=label)


def normative_panel(ax, key, models, scans, ext=None, show_points=True):
    """Medians + 2.5–97.5th centiles for both sexes and stages, dHCP scans and
    harmonized external controls (diamonds)."""
    for sex in C.SEXES:
        for stage in C.STAGES:
            draw_model(ax, models, key, sex, stage)
            if show_points:
                g = scans[(scans.sex == sex) & (scans.stage == stage) & scans[key].notna()]
                ax.scatter(g["age"], g[key], s=10, marker=STAGE_MRK[stage],
                           color=SEX_COL[sex], alpha=0.2, lw=0.6 if stage == "neonatal" else 0)
    if ext is not None:
        e = ext[ext["metric"] == key]
        for sex in C.SEXES:
            h = e[e.sex == sex]
            ax.scatter(h["age"], h["value_harm"], marker=C.MRK_EXT, s=28, color=SEX_COL[sex],
                       edgecolor="k", lw=0.5, zorder=5)
    ax.axvline(C.TERM_EQUIVALENT, color="0.6", ls="--", lw=1)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.set_ylabel(Y_LABELS.get(key, C.DESC[key]["label"]))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)


def _legend(fig, ext=True, ncol=4, y=-0.02):
    h = [Line2D([], [], color=C.COL_FEMALE, lw=2, label="Female"),
         Line2D([], [], color=C.COL_MALE, lw=2, label="Male"),
         Line2D([], [], color="0.4", lw=2, label="Median (50th centile)"),
         Patch(color="0.85", label="2.5th–97.5th centile"),
         Line2D([], [], color="0.6", ls="--", label="Birth (37 wks)"),
         Line2D([], [], marker="o", ls="", color="0.5", label="dHCP fetal scan"),
         Line2D([], [], marker="x", ls="", color="0.5", label="dHCP neonatal scan")]
    if ext:
        h += [Line2D([], [], marker="D", ls="", mfc=SEX_COL[s], mec="k",
                     label=f"BCNatal controls — {s}") for s in C.SEXES]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
               frameon=True, fontsize=9)


def panel_figure(keys, models, scans, ext, name, ncols=4, panel_size=(3.3, 2.6)):
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             squeeze=False)
    for i, (ax, key) in enumerate(zip(axes.flat, keys)):
        normative_panel(ax, key, models, scans, ext)
        _letter(ax, i)
        if i // ncols == nrows - 1 or i + ncols >= len(keys):
            ax.set_xlabel(AGE_LABEL)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    _legend(fig)
    _save(fig, name)
    return fig


def fig_volumes(models, scans, ext):
    keys = ["vol_tbv", "vol_cgm", "vol_wm", "vol_csf", "vol_ventricles", "vol_cerebellum",
            "vol_dgm", "vol_brainstem"]
    return panel_figure(keys, models, scans, ext, "figure2_volume_normative")


def fig_volumes_rel(models, scans, ext):
    keys = ["rel_cgm", "rel_wm", "rel_csf", "rel_ventricles", "rel_cerebellum", "rel_dgm",
            "rel_brainstem"]
    return panel_figure(keys, models, scans, ext, "figure3_volume_rel_normative")


def fig_morphometry(models, scans, ext):
    keys = ["mean_curvature", "gaussian_curvature", "curvedness_index", "folding_index",
            "shape_index", "lgi", "sulc", "dpf", "thickness", "surface_area"]
    return panel_figure(keys, models, scans, ext, "figure4_cortical_normative", ncols=4)


def fig_spectral(models, scans, ext):
    """Fig. 5A–B: relative and absolute band power, B4/B5/B6 overlaid.
    Panels C–D (T2w and dominant-band surface maps) are image renderings and
    are not produced here."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, suffix, ylab in [(axes[0], "rel", "Relative band power (% of total)"),
                             (axes[1], "power", "Band power")]:
        for b in ("b4", "b5", "b6"):
            key = f"{b}_{suffix}"
            col = C.COL_BANDS[b]
            for sex, ls in [("female", "-"), ("male", "--")]:
                for stage in C.STAGES:
                    draw_model(ax, models, key, sex, stage, color=col, ls=ls,
                               band=(sex == "female"))
            g = scans[scans[key].notna()]
            ax.scatter(g["age"], g[key], s=6, color=col, alpha=0.12, lw=0)
            if ext is not None:
                e = ext[ext["metric"] == key]
                for sex in C.SEXES:
                    h = e[e.sex == sex]
                    ax.scatter(h["age"], h["value_harm"], marker="D", s=30,
                               facecolor=col if sex == "male" else "white",
                               edgecolor=col if sex == "female" else "k", lw=0.8, zorder=5)
        ax.axvline(C.TERM_EQUIVALENT, color="0.6", ls="--", lw=1)
        ax.set_xlabel(AGE_LABEL)
        ax.set_ylabel(ylab)
        ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for i, ax in enumerate(axes):
        _letter(ax, i, x=-0.1, y=1.02)
    h = [Line2D([], [], color=C.COL_BANDS[b], lw=2, label=b.upper()) for b in ("b4", "b5", "b6")]
    h += [Line2D([], [], color="0.4", ls="-", label="Female"),
          Line2D([], [], color="0.4", ls="--", label="Male"),
          Patch(color="0.85", label="2.5th–97.5th centile"),
          Line2D([], [], marker="D", ls="", mfc="white", mec="0.4", label="BCNatal — female (hollow)"),
          Line2D([], [], marker="D", ls="", mfc="0.4", mec="k", label="BCNatal — male (filled)")]
    fig.tight_layout()
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=9)
    _save(fig, "figure5AB_spectral")
    return fig


# ── Fig. 6: rank stability and individual change ─────────────────────────────
def fig_longitudinal(rs: pd.DataFrame, rs_sum: dict, pw: pd.DataFrame, n_examples: int = 3,
                     examples=("surface_area", "sulc")):
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], hspace=0.35, wspace=0.3)
    axA = fig.add_subplot(gs[:, 0])

    # A — r per descriptor by domain (absolute volumes, morphometry, spectral)
    dom_x = {"volume": 0, "morphometric": 1, "spectral": 2}
    dom_c = {"volume": "#55a868", "morphometric": "#4c72b0", "spectral": "#dd8452"}
    t = rs[rs.core & ~((rs.domain == "volume") & (rs.subdomain == "relative"))]
    n_pairs = int(t.loc[t.domain != "volume", "n"].max())
    from scipy import stats
    tcrit = stats.t.ppf(0.975, n_pairs - 2)
    rcrit = tcrit / np.sqrt(n_pairs - 2 + tcrit ** 2)
    axA.axhspan(-rcrit, rcrit, color="0.92", zorder=0)
    axA.axhline(0, color="0.6", lw=0.8)
    rng = np.random.default_rng(0)
    for dom, g in t.groupby("domain"):
        x0 = dom_x[dom]
        xs = x0 + rng.uniform(-0.06, 0.06, len(g))
        axA.scatter(xs, g["r"], color=dom_c[dom], zorder=3, s=30)
        axA.hlines(g["r"].median(), x0 - 0.15, x0 + 0.15, color=dom_c[dom], lw=3)
        # labels: stacked to the right, pushed apart to avoid overlap
        order = np.argsort(g["r"].to_numpy())
        ly = g["r"].to_numpy()[order].copy()
        gap = 0.028
        for i in range(1, len(ly)):
            ly[i] = max(ly[i], ly[i - 1] + gap)
        for j, i in enumerate(order):
            row = g.iloc[i]
            lab = C.DESC[row.metric]["label"]
            if dom == "volume" and "volume" not in lab.lower():
                lab += " volume"
            axA.annotate(lab, (xs[i], row.r), xytext=(x0 + 0.2, ly[j]), fontsize=7.5,
                         va="center", arrowprops=dict(arrowstyle="-", color="0.7", lw=0.5))
    axA.set_xticks(range(3), ["Volume", "Cortical morphometry", "Spectral"])
    axA.set_xlim(-0.4, 2.8)
    axA.set_ylabel("Fetal–neonatal correlation of z (r)")
    kw = rs_sum["absolute_volumes"]
    axA.set_title(f"Rank stability by domain\nKruskal–Wallis p = {kw['p']:.3f}", fontweight="bold")
    axA.text(2.75, -rcrit + 0.01, f"grey: |r| < {rcrit:.2f}, not significant\n"
             f"(p ≥ 0.05, n = {n_pairs} pairs)", ha="right", va="bottom", fontsize=8, color="0.4")
    _letter(axA, 0, x=-0.12, y=1.02)

    cmap = plt.get_cmap("coolwarm")
    norm = matplotlib.colors.Normalize(-2.5, 2.5)
    for row, key in enumerate(examples):
        g = pw[pw.metric == key]
        d, e = g[g.cohort == "dhcp"], g[g.cohort != "dhcp"]
        r = rs.set_index("metric").loc[key, "r"]
        label = C.DESC[key]["label"]
        # trajectories
        ax = fig.add_subplot(gs[row, 1])
        ax.axhspan(-1.96, 1.96, color="0.95", zorder=0)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(C.TERM_EQUIVALENT, color="0.5", ls="--", lw=1)
        for _, s in d.iterrows():
            c = cmap(norm(s.z_fetal))
            ax.plot([s.age_fetal, s.age_neonatal], [s.z_fetal, s.z_neonatal], color=c, lw=1)
            ax.scatter([s.age_fetal, s.age_neonatal], [s.z_fetal, s.z_neonatal], color=c, s=8)
        for _, s in e.iterrows():
            c = cmap(norm(s.z_fetal))
            ax.plot([s.age_fetal, s.age_neonatal], [s.z_fetal, s.z_neonatal], color=c, ls="--", lw=1)
            ax.scatter([s.age_fetal, s.age_neonatal], [s.z_fetal, s.z_neonatal], marker="D",
                       facecolor=c, edgecolor="k", lw=0.6, s=30, zorder=5)
        ax.set_xlabel(AGE_LABEL)
        ax.set_ylabel("z")
        ax.set_title(f"{label}: trajectories", fontweight="bold")
        _letter(ax, 1 + 2 * row, x=-0.15, y=1.02)
        # neonatal vs fetal
        ax2 = fig.add_subplot(gs[row, 2])
        ax2.axhspan(-1.96, 1.96, color="0.95", zorder=0)
        lim = np.nanmax(np.abs(g[["z_fetal", "z_neonatal"]].to_numpy())) + 0.5
        xx = np.array([-lim, lim])
        a, b = np.polyfit(d.z_fetal, d.z_neonatal, 1)[::-1]
        ax2.plot(xx, xx, ls="--", color="0.5", lw=1, label="Identity (rank kept)")
        ax2.plot(xx, a + b * xx, color="k", lw=2, label="dHCP regression")
        ax2.scatter(d.z_fetal, d.z_neonatal, color="0.35", s=14, alpha=0.8, label="dHCP")
        ax2.scatter(e.z_fetal, e.z_neonatal, marker="D", c=[cmap(norm(v)) for v in e.z_fetal],
                    edgecolor="k", lw=0.6, s=30, zorder=5, label="BCNatal controls")
        ex = d.reindex(d["csds"].abs().sort_values(ascending=False).index[:n_examples])
        for _, s in ex.iterrows():
            ax2.plot([s.z_fetal, s.z_fetal], [a + b * s.z_fetal, s.z_neonatal], color="#c44e52", lw=1.5)
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(-lim, lim)
        ax2.set_xlabel("z fetal")
        ax2.set_ylabel("z neonatal")
        ax2.set_title(f"{label}  (r = {r:.2f}, n = {len(d)})", fontweight="bold")
        _letter(ax2, 2 + 2 * row, x=-0.15, y=1.02)
        if row == 0:
            ax2.legend(fontsize=7.5, loc="upper left", frameon=False)
        else:
            ax2.text(0.98, 0.03, "red: residual from the regression\n= cSDS × residual SD",
                     transform=ax2.transAxes, ha="right", fontsize=8, color="#c44e52")
    cax = fig.add_axes([0.47, 0.02, 0.16, 0.012])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal")
    cb.set_label("z at the fetal scan (line colour)")
    _save(fig, "figure6_longitudinal")
    return fig


# ── Fig. 7: single continuous model across both stages ───────────────────────
def fig_pooled(pooled_models, scans, ext, keys, name):
    """Volumes fitted with one model spanning both stages; each paired
    subject's two scans are joined."""
    ncols = 4
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.6 * nrows), squeeze=False)
    for i, (ax, key) in enumerate(zip(axes.flat, keys)):
        for sex in C.SEXES:
            m = pooled_models.get((key, "pooled", sex))
            if m is not None:
                g = np.linspace(m.age_min, max(m.age_max, 45.5), 300)
                lo, med, hi = m.quantile(g, [0.025, 0.5, 0.975])
                ax.fill_between(g, lo, hi, color=SEX_COL[sex], alpha=0.18, lw=0)
                ax.plot(g, med, color=SEX_COL[sex], lw=2)
            s = scans[(scans.sex == sex) & scans[key].notna()]
            for stage in C.STAGES:
                h = s[s.stage == stage]
                ax.scatter(h.age, h[key], s=8, marker=STAGE_MRK[stage], color=SEX_COL[sex],
                           alpha=0.2, lw=0.6 if stage == "neonatal" else 0)
            p = s[s.longitudinal].pivot_table(index="pid", columns="stage", values=["age", key])
            p = p.dropna()
            for _, r in p.iterrows():
                ax.plot([r[("age", "fetal")], r[("age", "neonatal")]],
                        [r[(key, "fetal")], r[(key, "neonatal")]], color=SEX_COL[sex],
                        lw=0.4, alpha=0.35)
            if ext is not None:
                e = ext[(ext.metric == key) & (ext.sex == sex)]
                ax.scatter(e.age, e.value_harm, marker="D", s=26, color=SEX_COL[sex],
                           edgecolor="k", lw=0.5, zorder=5)
        ax.axvline(C.TERM_EQUIVALENT, color="0.6", ls="--", lw=1)
        ax.grid(True, ls=":", lw=0.5, alpha=0.6)
        ax.set_ylabel(Y_LABELS[key])
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
        _letter(ax, i)
        if i + ncols >= len(keys):
            ax.set_xlabel(AGE_LABEL)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    _legend(fig)
    _save(fig, name)
    return fig


# ── Fig. 8: harmonization before / after ─────────────────────────────────────
def fig_harmonization(models, ext, pct_abs, pct_rel):
    abs_k = ["vol_tbv", "vol_cgm", "vol_wm", "vol_csf", "vol_ventricles", "vol_cerebellum",
             "vol_dgm", "vol_brainstem"]
    rel_k = ["rel_cgm", "rel_wm", "rel_csf", "rel_ventricles", "rel_cerebellum", "rel_dgm",
             "rel_brainstem"]
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 11))
    for row0, keys in [(0, abs_k), (2, rel_k)]:
        for j in range(8):
            ax = axes[row0 + j // 4, j % 4]
            if j >= len(keys):
                ax.axis("off")
                continue
            key = keys[j]
            for sex in C.SEXES:
                for stage in C.STAGES:
                    draw_model(ax, models, key, sex, stage, lw=1.5)
                e = ext[(ext.metric == key) & (ext.sex == sex)]
                for _, r in e.iterrows():
                    ax.plot([r.age, r.age], [r.value, r.value_harm], color=SEX_COL[sex], lw=0.6)
                ax.scatter(e.age, e.value, marker="D", s=24, facecolor="white",
                           edgecolor=SEX_COL[sex], lw=1, zorder=5)
                ax.scatter(e.age, e.value_harm, marker="D", s=24, color=SEX_COL[sex],
                           edgecolor="k", lw=0.5, zorder=6)
            ax.axvline(C.TERM_EQUIVALENT, color="0.6", ls="--", lw=1)
            ax.set_ylabel(Y_LABELS[key], fontsize=8)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    axes[0, 0].set_title(f"A  Absolute volumes  (outside centiles: {pct_abs[0]:.1f}% → "
                         f"{pct_abs[1]:.1f}%)", loc="left", fontweight="bold", fontsize=11)
    axes[2, 0].set_title(f"B  Relative volumes  (outside centiles: {pct_rel[0]:.1f}% → "
                         f"{pct_rel[1]:.1f}%)", loc="left", fontweight="bold", fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel(AGE_LABEL)
    h = [Line2D([], [], marker="D", ls="", mfc="white", mec="0.3", label="Before harmonization"),
         Line2D([], [], marker="D", ls="", mfc="0.3", mec="k", label="After (per-stage ComBat)"),
         Line2D([], [], color=C.COL_FEMALE, lw=2, label="Female"),
         Line2D([], [], color=C.COL_MALE, lw=2, label="Male"),
         Patch(color="0.85", label="2.5th–97.5th centile")]
    fig.tight_layout()
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, fontsize=9)
    _save(fig, "figure8_harmonization")
    return fig
