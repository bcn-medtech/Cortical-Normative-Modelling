"""
Statistical analyses of the manuscript, in the order of the Methods:

    calibration(z)                      Appendix A.3
    sex_differences(scans)              Section 2.3.3 / Table 2
    cross_vs_longitudinal(scans, ...)   Section 2.3.2 / 3.3.1
    paired_z(z) → rank_stability(...)   Section 2.4 / 3.3.2
    conditional_change(...)             Section 2.4 / 3.3.3 (cSDS)
    harmonize(z_ref, z_ext)             Section 2.5 / Appendix A.4

All functions take and return pandas DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.stats.weightstats import ttost_ind

from . import config as C
from . import models as M


def fdr(p) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def cohen_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp


# ── Appendix A.3: calibration ─────────────────────────────────────────────────
def calibration(z: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per-model z summary and Levene's test of spread across age quartiles."""
    rows = []
    for (metric, stage, sex), g in z.groupby(["metric", "stage", "sex"]):
        q = pd.qcut(g["age"], 4, labels=False, duplicates="drop")
        lev = stats.levene(*[g["z"][q == i] for i in sorted(q.unique())]).pvalue
        rows.append(dict(metric=metric, stage=stage, sex=sex, n=len(g),
                         mean_z=g["z"].mean(), sd_z=g["z"].std(ddof=1),
                         below_2_5=(g["z"] < -1.96).mean(), above_97_5=(g["z"] > 1.96).mean(),
                         levene_p=lev))
    tab = pd.DataFrame(rows)
    tab["levene_q"] = fdr(tab["levene_p"])
    summary = dict(n_models=len(tab),
                   mean_z_range=(tab["mean_z"].min(), tab["mean_z"].max()),
                   sd_z_range=(tab["sd_z"].min(), tab["sd_z"].max()),
                   pct_below=100 * (z["z"] < -1.96).mean(),
                   pct_above=100 * (z["z"] > 1.96).mean(),
                   n_levene_fdr=int((tab["levene_q"] < 0.05).sum()))
    return tab, summary


# ── Section 2.3.3: sex differences ────────────────────────────────────────────
def sex_differences(scans: pd.DataFrame, keys=C.ALL_KEYS, n_jobs: int = 8) -> pd.DataFrame:
    """Sex-blind normal GAM of descriptor on age per stage; compare residuals.

    Cohen's d is female minus male. q is BH-corrected over the core
    descriptor × stage comparisons; relative band power is corrected separately.
    """
    sb = M.fit_models(scans, keys, by_sex=False, n_jobs=n_jobs, families=("NO",),
                      sigma_terms=("1",))
    rows = []
    for key in keys:
        for stage in C.STAGES:
            m = sb[(key, stage, "all")]
            g = scans[(scans["stage"] == stage) & scans[key].notna()]
            if m is None or g.empty:
                continue
            res = g[key].to_numpy() - m.median(g["age"].to_numpy())
            f, ma = res[g["sex"].to_numpy() == "female"], res[g["sex"].to_numpy() == "male"]
            rows.append(dict(metric=key, stage=stage, n_female=len(f), n_male=len(ma),
                             d=cohen_d(f, ma),
                             p_welch=stats.ttest_ind(f, ma, equal_var=False).pvalue,
                             p_mwu=stats.mannwhitneyu(f, ma).pvalue))
    tab = pd.DataFrame(rows)
    tab["core"] = tab["metric"].map(lambda k: C.DESC[k]["core"])
    tab["q_welch"] = np.nan
    tab["q_mwu"] = np.nan
    for core in (True, False):
        m = tab["core"] == core
        tab.loc[m, "q_welch"] = fdr(tab.loc[m, "p_welch"])
        tab.loc[m, "q_mwu"] = fdr(tab.loc[m, "p_mwu"])
    return tab


# ── Section 2.3.2: cross-sectional vs longitudinal reference ─────────────────
def cross_vs_longitudinal(scans: pd.DataFrame, keys=C.CORE_KEYS, margin: float = 0.3,
                          n_jobs: int = 8) -> pd.DataFrame:
    """Fit each model on the longitudinal subjects and on the remaining pool
    (disjoint subjects); compare level (on pooled-fit residuals; also adjusted
    for postnatal age at the neonatal stage), equivalence
    (TOST, |d| < margin) and shape (correlation of median-curve derivatives).
    """
    longi = scans[scans["longitudinal"]]
    pool = scans[scans["normative"] & ~scans["pid"].isin(longi["pid"])]
    both = pd.concat([longi, pool]).drop_duplicates(["pid", "stage"])
    fits = {}
    for name, d in [("long", longi), ("pool", pool), ("both", both)]:
        fits[name] = M.fit_models(d, keys, n_jobs=n_jobs)

    rows = []
    for key in keys:
        for stage in C.STAGES:
            for sex in C.SEXES:
                k = (key, stage, sex)
                mL, mP, mB = fits["long"][k], fits["pool"][k], fits["both"][k]
                gL = longi[(longi.stage == stage) & (longi.sex == sex) & longi[key].notna()]
                gP = pool[(pool.stage == stage) & (pool.sex == sex) & pool[key].notna()]
                row = dict(metric=key, stage=stage, sex=sex, n_long=len(gL), n_pool=len(gP),
                           fitted=mL is not None and mP is not None and mB is not None)
                if row["fitted"]:
                    rL = mB.z(gL["age"].to_numpy(), gL[key].to_numpy())
                    rP = mB.z(gP["age"].to_numpy(), gP[key].to_numpy())
                    row["d"] = cohen_d(rL, rP)
                    row["p_welch"] = stats.ttest_ind(rL, rP, equal_var=False).pvalue
                    sd = np.sqrt((rL.var(ddof=1) + rP.var(ddof=1)) / 2)
                    row["p_tost"] = ttost_ind(rL, rP, -margin * sd, margin * sd,
                                              usevar="unequal")[0]
                    # Sensitivity: neonatal z-scores are referenced to PMA but also
                    # rise/fall with time since birth, and the longitudinal subjects
                    # were scanned later after birth. Re-test the level difference
                    # with postnatal age as a covariate (fetal rows: unadjusted).
                    row["p_level_adj_pna"] = row["p_welch"]
                    if stage == "neonatal":
                        pna = np.r_[gL["age"] - gL["birth_age"], gP["age"] - gP["birth_age"]]
                        ok = np.isfinite(pna)
                        X = np.column_stack([np.ones(ok.sum()),
                                             np.r_[np.ones(len(rL)), np.zeros(len(rP))][ok],
                                             pna[ok]])
                        fit = sm.OLS(np.r_[rL, rP][ok], X).fit()
                        row["d_adj_pna"] = fit.params[1] / np.sqrt(fit.scale)
                        row["p_level_adj_pna"] = fit.pvalues[1]
                    lo = max(mL.age_min, mP.age_min)
                    hi = min(mL.age_max, mP.age_max)
                    grid = np.linspace(lo, hi, 100)
                    medL, medP = mL.median(grid), mP.median(grid)
                    row["shape_r"] = stats.pearsonr(np.gradient(medL, grid),
                                                    np.gradient(medP, grid))[0]
                    row["median_pct_diff"] = 100 * np.median(np.abs(medL - medP) / np.abs(medP))
                rows.append(row)
    tab = pd.DataFrame(rows)
    f = tab["fitted"]
    tab.loc[f, "q_welch"] = fdr(tab.loc[f, "p_welch"])
    tab.loc[f, "q_tost"] = fdr(tab.loc[f, "p_tost"])
    tab.loc[f, "q_level_adj_pna"] = fdr(tab.loc[f, "p_level_adj_pna"])
    return tab


# ── Section 2.4: paired z-scores, rank stability, cSDS ───────────────────────
def paired_z(z: pd.DataFrame, scans: pd.DataFrame) -> pd.DataFrame:
    """Wide table: one row per paired subject × metric with fetal and neonatal z."""
    pids = scans.loc[scans["longitudinal"] == True, "pid"].unique()  # noqa: E712
    zz = z[z["pid"].isin(pids)]
    w = zz.pivot_table(index=["pid", "cohort", "sex", "metric"], columns="stage",
                       values=["z", "age"], aggfunc="first")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index().dropna(subset=["z_fetal", "z_neonatal"])
    w["interval"] = w["age_neonatal"] - w["age_fetal"]
    w["dz"] = w["z_neonatal"] - w["z_fetal"]
    return w


def rank_stability(pw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fetal–neonatal z correlation per metric and domain comparison.

    The domain test is run with two definitions of the volumetric domain
    (absolute volumes only, and absolute + relative); the manuscript's text
    ("all eight were significant") refers to the absolute volumes.
    """
    rows = []
    for metric, g in pw[pw["cohort"] == "dhcp"].groupby("metric"):
        r, p = stats.pearsonr(g["z_fetal"], g["z_neonatal"])
        r_dz = stats.pearsonr(g["z_fetal"], g["dz"])[0]
        d = C.DESC[metric]
        rows.append(dict(metric=metric, domain=d["domain"], subdomain=d["subdomain"],
                         core=d["core"], n=len(g), r=r, p=p, r_dz_vs_zfetal=r_dz))
    tab = pd.DataFrame(rows)
    tab["q"] = fdr(tab["p"])
    out = {}
    import scikit_posthocs as sp
    for name, vol_mask in [("absolute_volumes", (tab.domain == "volume") & (tab.subdomain == "absolute")),
                           ("all_volumes", tab.domain == "volume")]:
        t = tab[vol_mask | tab.domain.isin(["morphometric", "spectral"])].copy()
        groups = [t.loc[t.domain == d, "r"].to_numpy() for d in ("volume", "morphometric", "spectral")]
        H, p = stats.kruskal(*groups)
        dunn = sp.posthoc_dunn(t, val_col="r", group_col="domain", p_adjust="fdr_bh")
        out[name] = dict(H=H, p=p, dunn=dunn,
                         medians=t.groupby("domain")["r"].median().to_dict())
    folding = tab[tab.domain.isin(["morphometric", "spectral"]) & tab.core]
    out["median_r_folding"] = folding["r"].median()
    return tab, out


def conditional_change(pw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """cSDS = (z_neo − (α + β z_fet)) / s, coefficients estimated on dHCP pairs
    and applied unchanged to the external cohort. Also leave-one-out cSDS and
    interval / fetal-age checks.
    """
    pw = pw.copy()
    coef_rows = []
    for metric, g in pw[pw["cohort"] == "dhcp"].groupby("metric"):
        X = np.column_stack([np.ones(len(g)), g["z_fetal"]])
        y = g["z_neonatal"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        s = np.sqrt(resid @ resid / (len(y) - 2))
        # leave-one-out
        loo = np.empty(len(y))
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            b_i, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            r_i = y[keep] - X[keep] @ b_i
            s_i = np.sqrt(r_i @ r_i / (keep.sum() - 2))
            loo[i] = (y[i] - X[i] @ b_i) / s_i
        pw.loc[g.index, "csds_loo"] = loo
        # interval adjustment: z_neo ~ z_fet + interval + z_fet × interval
        iv = g["interval"].to_numpy()
        Xa = np.column_stack([X, iv, g["z_fetal"].to_numpy() * iv])
        ba, *_ = np.linalg.lstsq(Xa, y, rcond=None)
        ra = y - Xa @ ba
        sa = np.sqrt(ra @ ra / (len(y) - 4))
        pw.loc[g.index, "csds_adj"] = ra / sa
        # interaction p-value: does rank stability change with interval?
        cov = sa ** 2 * np.linalg.inv(Xa.T @ Xa)
        t_int = ba[3] / np.sqrt(cov[3, 3])
        p_int = 2 * stats.t.sf(abs(t_int), len(y) - 4)
        coef_rows.append(dict(metric=metric, alpha=beta[0], beta=beta[1], s=s, n=len(y),
                              p_interval_interaction=p_int))
    coefs = pd.DataFrame(coef_rows).set_index("metric")
    a = pw["metric"].map(coefs["alpha"])
    b = pw["metric"].map(coefs["beta"])
    s = pw["metric"].map(coefs["s"])
    pw["csds"] = (pw["z_neonatal"] - (a + b * pw["z_fetal"])) / s

    d = pw[pw["cohort"] == "dhcp"]
    per = []
    for metric, g in d.groupby("metric"):
        per.append(dict(metric=metric,
                        pct_extreme=100 * (g["csds"].abs() > 1.96).mean(),
                        pct_extreme_loo=100 * (g["csds_loo"].abs() > 1.96).mean(),
                        sd_loo=g["csds_loo"].std(ddof=1),
                        r_interval=stats.pearsonr(g["csds"], g["interval"])[0],
                        p_interval=stats.pearsonr(g["csds"], g["interval"])[1],
                        r_fetal_age=stats.pearsonr(g["csds"], g["age_fetal"])[0],
                        p_fetal_age=stats.pearsonr(g["csds"], g["age_fetal"])[1],
                        r_adj_vs_unadj=stats.pearsonr(g["csds"], g["csds_adj"])[0]))
    per = pd.DataFrame(per).set_index("metric").join(coefs)
    per["q_interval"] = fdr(per["p_interval"])
    per["q_fetal_age"] = fdr(per["p_fetal_age"])
    per["q_interval_interaction"] = fdr(per["p_interval_interaction"])

    # between-descriptor correlation of change scores (Fig. 6A descriptor set)
    wide = d[d["metric"].isin(C.LONGITUDINAL_KEYS)].pivot_table(index="pid", columns="metric",
                                                        values="csds")
    R = wide.corr()
    iu = np.triu_indices_from(R, 1)
    pairs = pd.DataFrame({"a": R.index[iu[0]], "b": R.columns[iu[1]], "r": R.values[iu]})
    dom = {k: C.DESC[k]["domain"] for k in C.LONGITUDINAL_KEYS}
    pairs["same_domain"] = pairs["a"].map(dom) == pairs["b"].map(dom)
    core = per.loc[per.index.isin(C.LONGITUDINAL_KEYS)]
    summary = dict(
        pct_extreme_median=core["pct_extreme"].median(),
        pct_extreme_range=(core["pct_extreme"].min(), core["pct_extreme"].max()),
        pct_extreme_loo_median=core["pct_extreme_loo"].median(),
        pct_extreme_loo_range=(core["pct_extreme_loo"].min(), core["pct_extreme_loo"].max()),
        sd_loo_median=core["sd_loo"].median(),
        between_r_median=pairs["r"].median(),
        within_domain_r_median=pairs.loc[pairs.same_domain, "r"].median(),
        pct_pairs_abs_r_below_0_3=100 * (pairs["r"].abs() < 0.3).mean(),
        interval_abs_r_median=core["r_interval"].abs().median(),
        fetal_age_abs_r_median=core["r_fetal_age"].abs().median(),
        n_interval_fdr=int((core["q_interval"] < 0.05).sum()),
        n_fetal_age_fdr=int((core["q_fetal_age"] < 0.05).sum()),
        n_interaction_fdr=int((core["q_interval_interaction"] < 0.05).sum()),
        r_adj_median=core["r_adj_vs_unadj"].median(),
    )
    return pw, per, summary


# ── Section 2.5: ComBat harmonization ────────────────────────────────────────
def combat_ref(z_ref: np.ndarray, z_ext: np.ndarray, mean_only: bool = False) -> np.ndarray:
    """neuroComBat for one feature with the dHCP as reference batch, no
    covariates and no empirical Bayes: the external batch's mean (and, unless
    mean_only, variance) is matched to the reference batch, which is left
    unchanged. Returns the harmonized external values."""
    import contextlib
    import io
    import warnings
    if not hasattr(np, "int"):
        np.int = int  # neuroCombat 0.2.12 still uses the alias removed from numpy
    from neuroCombat import neuroCombat
    z_ref, z_ext = np.asarray(z_ref, float), np.asarray(z_ext, float)
    dat = np.r_[z_ref, z_ext][None, :]
    batch = pd.DataFrame({"batch": ["ref"] * len(z_ref) + ["ext"] * len(z_ext)})
    # neuroCombat prints progress, and with a single feature the (unused)
    # empirical-Bayes priors are variances over one value, which warn
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = neuroCombat(dat=dat, covars=batch, batch_col="batch", eb=False,
                          ref_batch="ref", mean_only=mean_only)["data"]
    return out[0, len(z_ref):]


def harmonize(z: pd.DataFrame, models: dict, ext_center: str = C.EXT_CENTER,
              by_stage: bool = True) -> pd.DataFrame:
    """Harmonize external z-scores onto the dHCP reference, per stage (default)
    or with a single correction across stages, and map them back to
    measurement units through the same normative distributions.

    Returns the external rows of `z` with columns z_harm and value_harm.
    """
    ref = z[(z["cohort"] == "dhcp")]
    ext = z[z["cohort"] == ext_center].copy()
    groups = ["metric", "stage"] if by_stage else ["metric"]
    for keys, g in ext.groupby(groups):
        keys = keys if isinstance(keys, tuple) else (keys,)
        r = ref[ref["metric"] == keys[0]]
        if by_stage:
            r = r[r["stage"] == keys[1]]
        ext.loc[g.index, "z_harm"] = combat_ref(r["z"], g["z"])
    for (metric, stage, sex), g in ext.groupby(["metric", "stage", "sex"]):
        m = models[(metric, stage, sex)]
        ext.loc[g.index, "value_harm"] = m.y_from_z(g["age"].to_numpy(), g["z_harm"].to_numpy())
    return ext


def pct_outside(ext: pd.DataFrame, metrics) -> tuple[float, float]:
    """% of external scans × descriptors outside the 2.5th–97.5th centiles,
    before and after harmonization."""
    e = ext[ext["metric"].isin(metrics)]
    return 100 * (e["z"].abs() > 1.96).mean(), 100 * (e["z_harm"].abs() > 1.96).mean()
