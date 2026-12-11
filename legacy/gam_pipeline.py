"""
gam_pipeline.py
---------------
Core normative growth curve pipeline for dHCP fetal/neonatal brain development.

Sex-stratified GAM (pyGAM LinearGAM) normative modeling with external cohort
projection (BCNatal). Band-power columns are averaged across hemispheres (L+R)
before fitting.

Public API
----------
load_and_prepare_data(cfg)          -> dict
fit_normative_models(gam_data, df_fetal, df_neo, metrics, cfg) -> dict
project_external_data(cfg, stage_models, sex_classes, df_fetal, df_neo,
                       female_code, male_code)                  -> dict
make_cortical_figure(cfg, stage_models, df_fetal, df_neo,
                     female_code, male_code, ext_df=None)       -> Figure
make_spangy_figure(cfg, stage_models, df_fetal, df_neo,
                   female_code, male_code, ext_df=None)         -> Figure
plot_normative_single(metric, cfg, stage_models, df_fetal, df_neo,
                      female_code, male_code, ext_df=None)      -> Figure
"""

from __future__ import annotations
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from sklearn.preprocessing import LabelEncoder
from pygam import LinearGAM, s

# ─────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"^sub-", "", regex=True)


def _pick_first(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _filter_subjects(df: pd.DataFrame, id_col: str,
                     subject_include: List[str]) -> pd.DataFrame:
    if subject_include and id_col in df.columns:
        df = df[df[id_col].isin(subject_include)].copy()
    return df


def _add_age_bins_fetal(df: pd.DataFrame, ga_col: str, cfg) -> pd.DataFrame:
    df = df.dropna(subset=[ga_col]).copy()
    df = df[(df[ga_col] >= cfg.GEST_MIN) & (df[ga_col] <= cfg.GEST_MAX)].copy()
    df["age_group"] = pd.cut(
        df[ga_col], bins=cfg.AGE_BIN_EDGES, labels=cfg.AGE_BIN_LABELS,
        right=False, include_lowest=True,
    )
    df.loc[df[ga_col] == cfg.AGE_BIN_EDGES[-1], "age_group"] = cfg.AGE_BIN_LABELS[-1]
    return df[~df["age_group"].isna()].copy()


def _add_neonatal_group(df: pd.DataFrame, ga_col: str = "birth_ga") -> pd.DataFrame:
    df = df.dropna(subset=[ga_col]).copy()
    df["age_group"] = "neonatal"
    return df


# ── Band-power L/R averaging ──────────────────────────────────────────────────

def _band_base(col: str) -> str:
    """Strip hemisphere suffix/prefix from a column name."""
    col = re.sub(r"(_)(R|L)$", "", col, flags=re.IGNORECASE)
    col = re.sub(r"^(R|L)(_)", "", col, flags=re.IGNORECASE)
    col = re.sub(r"(_)(right|left|rh|lh)$", "", col, flags=re.IGNORECASE)
    col = re.sub(r"^(right|left|rh|lh)(_)", "", col, flags=re.IGNORECASE)
    return col


def _is_hemisphere_col(col: str) -> bool:
    return bool(
        re.search(r"(_)(R|L)$", col, flags=re.IGNORECASE) or
        re.search(r"^(R|L)(_)", col, flags=re.IGNORECASE) or
        re.search(r"(_)(right|left|rh|lh)$", col, flags=re.IGNORECASE) or
        re.search(r"^(right|left|rh|lh)(_)", col, flags=re.IGNORECASE)
    )


def _average_hemisphere_metrics(df: pd.DataFrame,
                                target_metrics: List[str]) -> pd.DataFrame:
    """
    For each target metric not already in *df*, look for R_{metric} and L_{metric}
    columns (BCNatal convention) and average them.  Falls back to whichever
    hemisphere is available when only one exists.
    Also tries an underscore variant of the metric name (e.g. 'surface-area' →
    'surface_area') so hyphenated dHCP names match BCNatal underscore conventions.
    """
    df = df.copy()
    for metric in target_metrics:
        if metric in df.columns:
            continue
        # Build candidate name variants (hyphen↔underscore)
        alt = metric.replace("-", "_") if "-" in metric else metric.replace("_", "-")
        candidates = list(dict.fromkeys([metric, alt]))  # deduplicated, order preserved

        r_col, l_col = None, None
        for cand in candidates:
            r_try = f"R_{cand}"
            l_try = f"L_{cand}"
            r_col = r_try if r_try in df.columns else r_col
            l_col = l_try if l_try in df.columns else l_col

        if r_col and l_col:
            df[metric] = (pd.to_numeric(df[r_col], errors="coerce") +
                          pd.to_numeric(df[l_col], errors="coerce")) / 2
        elif r_col:
            df[metric] = pd.to_numeric(df[r_col], errors="coerce")
        elif l_col:
            df[metric] = pd.to_numeric(df[l_col], errors="coerce")
    return df


def average_band_powers(df: pd.DataFrame, bands: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """
    For each band in *bands*, detect L/R column pairs, average them, and add
    a ``{base}_meanLR`` column to *df*.

    Returns (df_with_new_cols, list_of_averaged_col_names).
    Existing ``_meanLR`` columns are reused without re-computing.
    """
    df = df.copy()
    averaged_cols: List[str] = []

    # Collect all band-power columns
    band_power_raw = []
    for col in df.columns:
        col_clean = re.sub(r"[^a-z0-9]", "", str(col).lower())
        for band in bands:
            band_clean = re.sub(r"[^a-z0-9]", "", band.lower())
            if f"{band_clean}power" in col_clean:
                band_power_raw.append(col)
                break

    # Group L/R pairs by base name
    lr_groups: Dict[str, List[str]] = {}
    for col in band_power_raw:
        if not _is_hemisphere_col(str(col)):
            continue
        base = _band_base(str(col))
        lr_groups.setdefault(base, []).append(col)

    for base, cols in lr_groups.items():
        mean_col = f"{base}_meanLR"
        if mean_col not in df.columns:
            df[mean_col] = (
                pd.concat([pd.to_numeric(df[c], errors="coerce") for c in cols], axis=1)
                .mean(axis=1)
            )
        averaged_cols.append(mean_col)

    # Deduplicate preserving order
    seen: set = set()
    averaged_cols = [c for c in averaged_cols if not (c in seen or seen.add(c))]
    return df, averaged_cols


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _load_fetal_df(cfg, subject_include: List[str]) -> pd.DataFrame:
    df_cort = pd.read_csv(cfg.FET_CORT_CSV)
    df_vol  = pd.read_csv(cfg.FET_VOL_CSV)

    cort_id = _pick_first(df_cort, [cfg.FET_PARTICIPANT_COL, "participant_id", "subject_id"])
    vol_id  = _pick_first(df_vol,  ["participant_id", "subject_id"])
    if cort_id is None or vol_id is None:
        raise ValueError("Fetal CSVs: cannot find participant ID columns.")

    df_cort[cort_id] = _normalize_id(df_cort[cort_id])
    df_vol[vol_id]   = _normalize_id(df_vol[vol_id])
    df_cort.rename(columns={cort_id: "participant_id"}, inplace=True)
    df_vol.rename(columns={vol_id:  "participant_id"}, inplace=True)

    if cfg.FET_COL_GA not in df_vol.columns:
        raise ValueError(f"'{cfg.FET_COL_GA}' not found in fetal volume CSV.")

    vol_keep = ["participant_id", cfg.FET_COL_GA] + [
        c for c in ["surface-area", "thickness"] if c in df_vol.columns
    ]
    df = df_cort.merge(df_vol[vol_keep], on="participant_id", how="left", validate="m:1")
    df.rename(columns={cfg.FET_COL_GA: "gestational_weeks"}, inplace=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = _filter_subjects(df, "participant_id", subject_include)
    df = _add_age_bins_fetal(df, "gestational_weeks", cfg)
    print(f"[FETAL]  {len(df)} rows after filtering (GA {cfg.GEST_MIN}–{cfg.GEST_MAX} wks)")
    return df


def _load_neonatal_df(cfg, subject_include: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    df_cort = pd.read_csv(cfg.NEO_CORT_CSV)
    df_vol  = pd.read_csv(cfg.NEO_VOL_CSV)

    cort_id = _pick_first(df_cort, ["subject_id", "subject ID", "participant_id"])
    vol_id  = _pick_first(df_vol,  [cfg.NEO_PARTICIPANT_COL, "subject_id", "participant_id"])
    if cort_id is None or vol_id is None:
        raise ValueError("Neonatal CSVs: cannot find participant ID columns.")

    df_cort[cort_id] = _normalize_id(df_cort[cort_id])
    df_vol[vol_id]   = _normalize_id(df_vol[vol_id])
    df_cort.rename(columns={cort_id: "participant_id"}, inplace=True)
    df_vol.rename(columns={vol_id:  "participant_id"}, inplace=True)

    ga_col = cfg.NEO_COL_GA if cfg.NEO_COL_GA in df_vol.columns else "birth_ga"
    df_vol.rename(columns={ga_col: "birth_ga"}, inplace=True)

    vol_keep = ["participant_id", "birth_ga"] + [
        c for c in ["surface-area", "thickness"] if c in df_vol.columns
    ]
    df = df_cort.merge(df_vol[vol_keep], on="participant_id", how="left", validate="m:1")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = _filter_subjects(df, "participant_id", subject_include)

    preterm_ids = sorted(df.loc[df["birth_ga"] < 37, "participant_id"].astype(str).unique().tolist())
    df = df[df["birth_ga"] >= 37].copy()
    df = _add_neonatal_group(df, "birth_ga")
    print(f"[NEO]    {len(df)} rows after filtering (removed {len(preterm_ids)} preterm)")
    return df, preterm_ids


def load_and_prepare_data(cfg) -> dict:
    """
    Load, merge, filter, and prepare all data for the normative pipeline.

    Returns a dict with keys:
        df_fetal, df_neo, df_combined, gam_data, available_metrics,
        sex_classes, sex_encoder, female_code, male_code,
        spangy_avg_cols, preterm_ids, subject_include
    """
    os.makedirs(cfg.OUTDIR_GAM, exist_ok=True)

    # ── Subject inclusion list + sex map from longitudinal CSV ───────────────
    subject_include: List[str] = []
    _roster_sex_map: Optional[pd.Series] = None
    if cfg.LONGITUDINAL_CSV.exists():
        roster = pd.read_csv(cfg.LONGITUDINAL_CSV)
        id_col  = _pick_first(roster, ["participant_id_clean", "participant_id"])
        sex_col = _pick_first(roster, ["sex", "Sex", "gender", "Gender"])
        if id_col:
            roster[id_col] = _normalize_id(roster[id_col])
            subject_include = sorted(roster[id_col].unique().tolist())
            print(f"[ROSTER] {len(subject_include)} subjects from longitudinal CSV")
        if id_col and sex_col:
            roster["sex_norm"] = (roster[sex_col].astype(str).str.strip().str.lower()
                                  .replace({"f": "female", "m": "male"}))
            _roster_sex_map = (roster.drop_duplicates(id_col)
                               .set_index(id_col)["sex_norm"])
            print(f"[ROSTER] Sex found in longitudinal CSV ({roster[sex_col].notna().sum()} rows)")

    # ── Load fetal + neonatal ──────────────────────────────────────────────────
    df_fetal               = _load_fetal_df(cfg, subject_include)
    df_neo, preterm_ids    = _load_neonatal_df(cfg, subject_include)

    # Cross-time filter: remove fetal rows for neonatal-preterm subjects
    if preterm_ids:
        df_fetal = df_fetal[~df_fetal["participant_id"].isin(preterm_ids)].copy()
        print(f"[FETAL]  {len(df_fetal)} rows after cross-time preterm removal")

    # ── Assign timepoint and merge sex ────────────────────────────────────────
    df_fetal["timepoint"] = "fetal"
    df_neo["timepoint"]   = "neonatal"
    df_fetal["age"] = df_fetal["gestational_weeks"]
    df_neo["age"]   = df_neo["birth_ga"]

    df_combined = pd.concat([df_fetal, df_neo], ignore_index=True)

    # ── Merge sex (from cortical CSVs or fallback to longitudinal roster) ────
    if "sex" not in df_combined.columns or df_combined["sex"].isna().all():
        if _roster_sex_map is not None:
            df_combined["sex"] = df_combined["participant_id"].map(_roster_sex_map)
            df_fetal["sex"]    = df_fetal["participant_id"].map(_roster_sex_map)
            df_neo["sex"]      = df_neo["participant_id"].map(_roster_sex_map)
            print(f"[SEX]    Merged from longitudinal CSV "
                  f"({df_combined['sex'].notna().sum()}/{len(df_combined)} rows matched)")
        else:
            raise RuntimeError(
                "No 'sex' column found in any data CSV and longitudinal CSV has no sex info. "
                "Add a 'sex' column to the longitudinal_data.csv or to the cortical CSVs."
            )
    else:
        # Normalise values already present
        df_combined["sex"] = (df_combined["sex"].astype(str).str.strip().str.lower()
                              .replace({"f": "female", "m": "male"}))
        df_fetal["sex"]    = df_fetal["participant_id"].map(
            df_combined.drop_duplicates("participant_id").set_index("participant_id")["sex"])
        df_neo["sex"]      = df_neo["participant_id"].map(
            df_combined.drop_duplicates("participant_id").set_index("participant_id")["sex"])

    # ── Band-power averaging ──────────────────────────────────────────────────
    df_combined, spangy_avg_cols = average_band_powers(df_combined, cfg.SPANGY_BANDS)
    df_fetal,   _                = average_band_powers(df_fetal,    cfg.SPANGY_BANDS)
    df_neo,     _                = average_band_powers(df_neo,      cfg.SPANGY_BANDS)
    print(f"[BANDS]  Averaged L/R columns: {spangy_avg_cols}")

    # ── Build gam_data ────────────────────────────────────────────────────────
    all_metrics = list(dict.fromkeys(
        cfg.CORTICAL_SHAPE_METRICS +
        [cfg.SPANGY_DOM_METRIC] +
        cfg.MORPHOMETRY_METRICS +
        spangy_avg_cols
    ))
    base_cols = ["participant_id", "gestational_weeks", "birth_ga",
                 "timepoint", "sex", "age_group", "age"]
    keep = [c for c in base_cols + all_metrics if c in df_combined.columns]
    gam_data = df_combined[keep].dropna(subset=["age", "sex"]).copy()

    # ── Encode sex and timepoint ──────────────────────────────────────────────
    sex_encoder = LabelEncoder()
    gam_data["sex_numeric"] = sex_encoder.fit_transform(gam_data["sex"])
    sex_classes = dict(zip(sex_encoder.classes_,
                           sex_encoder.transform(sex_encoder.classes_)))
    female_code = int(sex_classes.get("female", sex_classes.get("F", 0)))
    male_code   = int(sex_classes.get("male",   sex_classes.get("M", 1)))

    tp_encoder = LabelEncoder()
    gam_data["timepoint_numeric"] = tp_encoder.fit_transform(gam_data["timepoint"])

    # Propagate sex_numeric back to stage dataframes
    sex_map = gam_data.drop_duplicates("participant_id").set_index("participant_id")["sex_numeric"]
    for df in (df_fetal, df_neo):
        df["sex_numeric"] = df["participant_id"].map(sex_map)

    available_metrics = [m for m in all_metrics if m in gam_data.columns]
    print(f"[DATA]   {len(gam_data)} rows | {len(available_metrics)} metrics | "
          f"sex encoding: {sex_classes}")

    return dict(
        df_fetal=df_fetal, df_neo=df_neo,
        df_combined=df_combined, gam_data=gam_data,
        available_metrics=available_metrics,
        sex_classes=sex_classes, sex_encoder=sex_encoder,
        female_code=female_code, male_code=male_code,
        spangy_avg_cols=spangy_avg_cols,
        preterm_ids=preterm_ids, subject_include=subject_include,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GAM FITTING
# ─────────────────────────────────────────────────────────────────────────────

def fit_stage_specific_gam(df_stage: pd.DataFrame, metric_col: str,
                           stage_name: str = "fetal",
                           n_splines: int = 12,
                           eps: float = 1e-8) -> tuple:
    """
    Fit LinearGAM(s(age)) on a single sex/stage subset.

    Returns (gam, sigma_mad, n_samples, mean_y, std_y) or all-None on failure.
    sigma_mad is the MAD-scaled residual SD used for z-scores and CI bands.
    """
    mask  = df_stage[metric_col].notna()
    X     = df_stage.loc[mask, ["age"]].values
    y     = df_stage.loc[mask, metric_col].values
    n     = len(y)

    if n < 10:
        print(f"  [{stage_name}] skip — only {n} samples")
        return None, None, None, None, None

    gam = LinearGAM(s(0, n_splines=n_splines), max_iter=300)
    gam.fit(X, y)

    resid = y - gam.predict(X)
    sigma = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    sigma = max(sigma, eps)

    print(f"  [{stage_name}] n={n}  mean={y.mean():.4f}  sigma={sigma:.4f}")
    return gam, sigma, n, float(y.mean()), float(y.std())


def compute_stage_z_scores(gam, sigma: float, df_stage: pd.DataFrame,
                           metric_col: str, stage_name: str = "fetal") -> pd.DataFrame:
    """Compute residual z-scores for one sex/stage subset using its normative GAM."""
    mask = df_stage[metric_col].notna()
    X    = df_stage.loc[mask, ["age"]].values
    y    = df_stage.loc[mask, metric_col].values
    mu   = gam.predict(X)
    z    = (y - mu) / sigma

    return pd.DataFrame({
        "participant_id":    df_stage.loc[mask, "participant_id"].values,
        "stage":             stage_name,
        "timepoint_numeric": df_stage.loc[mask, "timepoint_numeric"].values
                             if "timepoint_numeric" in df_stage.columns
                             else (0 if stage_name == "fetal" else 1),
        "age":               df_stage.loc[mask, "age"].values,
        "sex":               df_stage.loc[mask, "sex"].values,
        "sex_numeric":       df_stage.loc[mask, "sex_numeric"].values,
        "metric":            metric_col,
        "y_observed":        y,
        "y_predicted":       mu,
        "residual":          y - mu,
        "sigma_stage":       sigma,
        "z_score":           z,
    })


def fit_normative_models(gam_data: pd.DataFrame, df_fetal: pd.DataFrame,
                         df_neo: pd.DataFrame, available_metrics: List[str],
                         cfg) -> dict:
    """
    Fit 4 sex-stratified GAMs per metric (fetal×female, fetal×male,
    neonatal×female, neonatal×male) and compute z-scores for all dHCP subjects.

    Returns dict with keys: stage_models, z_long, stage_stats, female_code, male_code.
    stage_models[metric][key] = (gam, sigma)  where key ∈ EXPECTED_KEYS.
    """
    sex_encoder = LabelEncoder()
    sex_encoder.fit(gam_data["sex"])
    sex_classes = dict(zip(sex_encoder.classes_,
                           sex_encoder.transform(sex_encoder.classes_)))
    female_code = int(sex_classes.get("female", sex_classes.get("F", 0)))
    male_code   = int(sex_classes.get("male",   sex_classes.get("M", 1)))

    df_f = gam_data[gam_data["timepoint"] == "fetal"].copy()
    df_n = gam_data[gam_data["timepoint"] == "neonatal"].copy()

    stage_models: Dict[str, dict] = {}
    stage_stats:  Dict[str, dict] = {}
    all_z: List[pd.DataFrame]    = []

    SEX_STRATA = [("female", female_code), ("male", male_code)]

    for metric in available_metrics:
        print(f"\n{'─'*60}\n[METRIC] {metric}")
        if metric not in df_f.columns or metric not in df_n.columns:
            print("  skip — column missing"); continue

        models_m: dict = {}
        stats_m:  dict = {}
        ok = True

        for sex_lbl, sex_code in SEX_STRATA:
            f_sub = df_f[df_f["sex_numeric"] == sex_code].copy()
            n_sub = df_n[df_n["sex_numeric"] == sex_code].copy()

            if f_sub[metric].notna().sum() < cfg.MIN_SAMPLES or \
               n_sub[metric].notna().sum() < cfg.MIN_SAMPLES:
                print(f"  skip {sex_lbl} — too few samples"); ok = False; break

            print(f"  ── {sex_lbl} ──")
            gam_f, sig_f, nf, mf, sf = fit_stage_specific_gam(
                f_sub, metric, f"fetal_{sex_lbl}", cfg.N_SPLINES, cfg.EPS)
            gam_n, sig_n, nn, mn, sn = fit_stage_specific_gam(
                n_sub, metric, f"neonatal_{sex_lbl}", cfg.N_SPLINES, cfg.EPS)

            if gam_f is None or gam_n is None:
                ok = False; break

            models_m[f"fetal_{sex_lbl}"]    = (gam_f, sig_f)
            models_m[f"neonatal_{sex_lbl}"] = (gam_n, sig_n)
            stats_m[f"fetal_{sex_lbl}"]     = {"n": nf, "mean": mf, "std": sf, "sigma": sig_f}
            stats_m[f"neonatal_{sex_lbl}"]  = {"n": nn, "mean": mn, "std": sn, "sigma": sig_n}

            all_z.append(compute_stage_z_scores(gam_f, sig_f, f_sub, metric, "fetal"))
            all_z.append(compute_stage_z_scores(gam_n, sig_n, n_sub, metric, "neonatal"))

        if ok:
            stage_models[metric] = models_m
            stage_stats[metric]  = stats_m
            print(f"  ✓ 4 models fitted")

    z_long = pd.concat(all_z, ignore_index=True) if all_z else pd.DataFrame()
    print(f"\n{'='*60}\n[DONE] {len(stage_models)} metrics | {len(z_long)} z-scores")

    return dict(stage_models=stage_models, z_long=z_long,
                stage_stats=stage_stats,
                female_code=female_code, male_code=male_code,
                sex_classes=sex_classes)


# ─────────────────────────────────────────────────────────────────────────────
# EXTERNAL PROJECTION
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_external_df(df: pd.DataFrame, stage: str,
                            info_df: Optional[pd.DataFrame],
                            cfg) -> pd.DataFrame:
    df = df.copy()
    id_col = _pick_first(df, ["participant_id", "participant_id_clean",
                               "subject_id", "subject ID", "ID", "id"])
    if id_col is None:
        raise ValueError(f"[{stage}] Cannot find participant ID column")
    df["participant_id"] = _normalize_id(df[id_col])

    sex_col = _pick_first(df, ["sex", "Sex", "gender", "Gender"])
    if sex_col is not None:
        df["sex"] = (df[sex_col].astype(str).str.strip().str.lower()
                     .replace({"f": "female", "m": "male"}))
    elif info_df is not None and "sex" in info_df.columns:
        sex_map = (info_df.dropna(subset=["participant_id", "sex"])
                   .drop_duplicates("participant_id")
                   .set_index("participant_id")["sex"])
        df["sex"] = df["participant_id"].map(sex_map)
    else:
        raise ValueError(f"[{stage}] Cannot find sex column")

    if stage == "fetal":
        # Search BEFORE adding NaN column (otherwise _pick_first finds the NaN column itself)
        ga_col = _pick_first(df, ["gestational_weeks", "fetal_age", "ga", "GA"])
        df["gestational_weeks"] = np.nan
        if ga_col:
            df["gestational_weeks"] = pd.to_numeric(df[ga_col], errors="coerce")
        elif info_df is not None:
            _age_col = _pick_first(info_df, ["gestational_weeks", "fetal_age", "ga", "GA"])
            if _age_col and "participant_id" in info_df.columns:
                _age_map = (info_df.dropna(subset=["participant_id", _age_col])
                            .drop_duplicates("participant_id")
                            .set_index("participant_id")[_age_col])
                df["gestational_weeks"] = pd.to_numeric(
                    df["participant_id"].map(_age_map), errors="coerce")
        df["birth_ga"] = np.nan
        df["age"] = df["gestational_weeks"]
    else:
        ga_col = _pick_first(df, ["birth_ga", "scan_age", "postmenstrual_age", "pma", "ga", "GA"])
        df["birth_ga"] = np.nan
        if ga_col:
            df["birth_ga"] = pd.to_numeric(df[ga_col], errors="coerce")
        elif info_df is not None:
            _age_col = _pick_first(info_df, ["scan_age", "birth_ga", "postmenstrual_age", "pma"])
            if _age_col and "participant_id" in info_df.columns:
                _age_map = (info_df.dropna(subset=["participant_id", _age_col])
                            .drop_duplicates("participant_id")
                            .set_index("participant_id")[_age_col])
                df["birth_ga"] = pd.to_numeric(
                    df["participant_id"].map(_age_map), errors="coerce")
        df["gestational_weeks"] = np.nan
        df["age"] = df["birth_ga"]

    df["timepoint"] = stage
    return df


def project_external_data(cfg, stage_models: dict, sex_classes: dict,
                           df_fetal: pd.DataFrame, df_neo: pd.DataFrame,
                           female_code: int, male_code: int) -> dict:
    """
    Load BCNatal data, average band powers, and compute sex-stratified z-scores
    against the dHCP normative models.

    Returns dict with keys: ext_df, external_z_long.
    """
    info_bcn = None
    if cfg.EXT_INFO_CSV.exists():
        info_bcn = pd.read_csv(cfg.EXT_INFO_CSV)
        iid = _pick_first(info_bcn, ["participant_id", "participant_id_clean",
                                      "subject_id", "subject ID", "ID", "id"])
        if iid:
            info_bcn["participant_id"] = _normalize_id(info_bcn[iid])
        isex = _pick_first(info_bcn, ["sex", "Sex", "gender", "Gender"])
        if isex:
            info_bcn["sex"] = (info_bcn[isex].astype(str).str.strip().str.lower()
                               .replace({"f": "female", "m": "male"}))

    ext_fet = _normalize_external_df(
        pd.read_csv(cfg.EXT_FETAL_CSV), "fetal", info_bcn, cfg)
    ext_neo = _normalize_external_df(
        pd.read_csv(cfg.EXT_NEO_CSV), "neonatal", info_bcn, cfg)

    # Merge surface-area / thickness from separate BCNatal pipeline CSVs
    def _merge_vol_metrics(stage_df: pd.DataFrame, vol_path) -> pd.DataFrame:
        if vol_path is None or not Path(vol_path).exists():
            return stage_df
        vol = pd.read_csv(vol_path)
        vid = _pick_first(vol, ["subject ID", "subject_id", "participant_id", "ID", "id"])
        if vid is None:
            return stage_df
        vol["participant_id"] = _normalize_id(vol[vid])
        morph_cols = [c for c in cfg.MORPHOMETRY_METRICS if c in vol.columns]
        if not morph_cols:
            return stage_df
        vol_slim = vol[["participant_id"] + morph_cols].drop_duplicates("participant_id")
        merged = stage_df.merge(vol_slim, on="participant_id", how="left",
                                suffixes=("", "_vol"))
        # When col already existed in stage_df, merge adds col_vol; prefer vol value
        for col in morph_cols:
            if f"{col}_vol" in merged.columns:
                merged[col] = merged[f"{col}_vol"]
                merged.drop(columns=[f"{col}_vol"], inplace=True)
            # else: col came straight from vol_slim (no collision), already correct
        return merged.reset_index(drop=True)

    ext_fet = _merge_vol_metrics(ext_fet, getattr(cfg, "EXT_FETAL_VOL_CSV", None))
    ext_neo = _merge_vol_metrics(ext_neo, getattr(cfg, "EXT_NEO_VOL_CSV",   None))

    # Average band powers + cortical hemisphere columns in external data
    all_target = list(stage_models.keys())
    ext_fet = _average_hemisphere_metrics(ext_fet, all_target)
    ext_neo = _average_hemisphere_metrics(ext_neo, all_target)
    ext_fet, _ = average_band_powers(ext_fet, cfg.SPANGY_BANDS)
    ext_neo, _ = average_band_powers(ext_neo, cfg.SPANGY_BANDS)

    ext_df = pd.concat([ext_fet, ext_neo], ignore_index=True)

    # ── Diagnostics ───────────────────────────────────────────────────────────
    _matched_metrics = [m for m in all_target if m in ext_df.columns and
                        ext_df[m].notna().any()]
    print(f"[EXT]    fetal={len(ext_fet)}  neonatal={len(ext_neo)} rows")
    print(f"[EXT]    sex values  : {ext_df['sex'].value_counts(dropna=False).to_dict()}")
    print(f"[EXT]    age not-NaN : fetal={ext_fet['age'].notna().sum()}  "
          f"neonatal={ext_neo['age'].notna().sum()}")
    print(f"[EXT]    metrics matched ({len(_matched_metrics)}): {_matched_metrics}")

    # Encode sex
    sex_encoder = LabelEncoder()
    sex_encoder.fit(list(sex_classes.keys()))
    valid_sex = ext_df["sex"].isin(sex_encoder.classes_)
    ext_df["sex_numeric"] = np.nan
    ext_df.loc[valid_sex, "sex_numeric"] = sex_encoder.transform(
        ext_df.loc[valid_sex, "sex"].values)
    ext_df["sex_numeric"] = pd.to_numeric(ext_df["sex_numeric"], errors="coerce")
    print(f"[EXT]    sex_numeric : {ext_df['sex_numeric'].value_counts(dropna=False).to_dict()}")

    # Compute z-scores
    z_rows: List[pd.DataFrame] = []
    for stage, stage_df in [("fetal", ext_fet), ("neonatal", ext_neo)]:
        stage_df = stage_df.copy()
        stage_df["sex_numeric"] = stage_df["participant_id"].map(
            ext_df.drop_duplicates("participant_id").set_index("participant_id")["sex_numeric"])

        for sex_lbl, sex_code in [("female", female_code), ("male", male_code)]:
            key = f"{stage}_{sex_lbl}"
            sub = stage_df[stage_df["sex_numeric"] == sex_code].copy()
            if sub.empty:
                continue

            for metric, models_m in stage_models.items():
                if key not in models_m or metric not in sub.columns:
                    continue
                gam_k, sigma_k = models_m[key]
                valid = sub[metric].notna() & sub["age"].notna()
                if not valid.any():
                    continue
                mu = gam_k.predict(sub.loc[valid, "age"].values.reshape(-1, 1))
                z  = (sub.loc[valid, metric].values - mu) / sigma_k
                z_rows.append(pd.DataFrame({
                    "participant_id": sub.loc[valid, "participant_id"].values,
                    "stage":         stage,
                    "age":           sub.loc[valid, "age"].values,
                    "sex":           sex_lbl,
                    "sex_numeric":   sex_code,
                    "metric":        metric,
                    "y_observed":    sub.loc[valid, metric].values,
                    "y_predicted":   mu,
                    "sigma_stage":   sigma_k,
                    "z_score":       z,
                    "center":        cfg.EXT_CENTER_NAME,
                }))

    external_z_long = pd.concat(z_rows, ignore_index=True) if z_rows else pd.DataFrame()
    print(f"[EXT]    {external_z_long['participant_id'].nunique() if not external_z_long.empty else 0} "
          f"subjects | {len(external_z_long)} z-scores")
    return dict(ext_df=ext_df, external_z_long=external_z_long)


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

_METRIC_DISPLAY_NAMES: Dict[str, str] = {
    "LGI_mean":                 "Local gyrification index",
    "dpf_mean":                 "Depth potential function",
    "mean_curvature_mean":      "Mean curvature",
    "gaussian_curvature_mean":  "Gaussian curvature",
    "curvedness_index_mean":    "Curvedness index",
    "folding_index_mean":       "Folding index",
    "shape_index_mean":         "Shape index",
    "surface-area":             "Surface area",
    "thickness":                "Thickness",
    "spangy_dom_band_mean":     "Dominant band",
    "b4_power_meanLR":          "B4 power (L+R avg)",
    "b5_power_meanLR":          "B5 power (L+R avg)",
    "b6_power_meanLR":          "B6 power (L+R avg)",
}


def format_metric_name(metric: str) -> str:
    """Return a human-readable display name for a metric column."""
    if not isinstance(metric, str):
        return str(metric)
    if metric in _METRIC_DISPLAY_NAMES:
        return _METRIC_DISPLAY_NAMES[metric]
    m = metric
    if m.endswith("_meanLR"):
        m = m[:-7] + " (L+R avg)"
    if m.endswith("_mean"):
        m = m[:-5]
    return m.replace("-", " ").replace("_", " ").capitalize()


def _gam_ci(gam, sigma: float, age_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mu, lower_95, upper_95). CI uses MAD-based sigma from stage_models."""
    mu = gam.predict(age_grid.reshape(-1, 1))
    return mu, mu - 1.96 * sigma, mu + 1.96 * sigma


def _build_legend_handles(cfg, ext_center_name: Optional[str] = None) -> List[Line2D]:
    """Shared legend elements used by all multi-panel figures."""
    handles = [
        Line2D([0], [0], color=cfg.COL_FEMALE, lw=2.0, marker=cfg.MRK_FETAL,
               markersize=6, label="Female"),
        Line2D([0], [0], color=cfg.COL_MALE, lw=2.0, marker=cfg.MRK_FETAL,
               markersize=6, label="Male"),
        Line2D([0], [0], color="dimgray", lw=2.0, ls=cfg.LS_MEAN_FET,
               marker=cfg.MRK_FETAL, markersize=6, label="Fetal (solid / ○)"),
        Line2D([0], [0], color="dimgray", lw=2.0, ls=cfg.LS_MEAN_NEO,
               marker=cfg.MRK_NEO, markersize=6, markeredgewidth=1.5,
               label="Neonatal (dashed / ×)"),
        Line2D([0], [0], color="dimgray", lw=1.0, ls=cfg.LS_CI, alpha=0.7,
               label="±1.96σ bounds (MAD)"),
        Line2D([0], [0], color="gray", lw=1.5, ls=":", label="Birth (37 wks)"),
    ]
    if ext_center_name:
        handles += [
            Line2D([0], [0], color=cfg.COL_FEMALE, lw=0, marker="D", ms=7,
                   markeredgecolor="black", markeredgewidth=0.6,
                   label=f"{ext_center_name} ♀"),
            Line2D([0], [0], color=cfg.COL_MALE, lw=0, marker="D", ms=7,
                   markeredgecolor="black", markeredgewidth=0.6,
                   label=f"{ext_center_name} ♂"),
        ]
    return handles


def _plot_normative_ax(ax, metric: str, stage_models: dict,
                       df_fetal: pd.DataFrame, df_neo: pd.DataFrame,
                       female_code: int, male_code: int,
                       cfg, ext_df: Optional[pd.DataFrame] = None,
                       style: Optional[dict] = None) -> None:
    """
    Populate a single axes panel with the normative trajectory for *metric*.
    - dHCP scatter: very faint
    - Normative curve + CI bands
    - BCNatal projected points as diamonds (optional)

    style dict keys (all optional):
        scat_s, scat_alpha, lw_mean, lw_ci, ext_s
    """
    st          = style or {}
    scat_s      = st.get("scat_s",      18)
    scat_alpha  = st.get("scat_alpha",  0.15)
    lw_mean     = st.get("lw_mean",     2.0)
    lw_ci       = st.get("lw_ci",       0.8)
    ext_s       = st.get("ext_s",       40)

    if metric not in stage_models:
        ax.text(0.5, 0.5, f"No model\n{metric}", ha="center", va="center",
                transform=ax.transAxes, fontsize=8, color="gray")
        return

    models_m = stage_models[metric]

    for stage_name, df_train, ls_mean in [
        ("fetal",    df_fetal, cfg.LS_MEAN_FET),
        ("neonatal", df_neo,   cfg.LS_MEAN_NEO),
    ]:
        mrk = cfg.MRK_FETAL if stage_name == "fetal" else cfg.MRK_NEO
        for sex_lbl, sex_code, col in [
            ("female", female_code, cfg.COL_FEMALE),
            ("male",   male_code,   cfg.COL_MALE),
        ]:
            key = f"{stage_name}_{sex_lbl}"
            if key not in models_m:
                continue
            gam_k, sigma_k = models_m[key]
            sub = df_train[df_train[metric].notna() &
                           (df_train["sex_numeric"] == sex_code)]
            if sub.empty:
                continue

            age_g = np.linspace(sub["age"].min(), sub["age"].max(), 200)
            mu, lo, hi = _gam_ci(gam_k, sigma_k, age_g)

            ax.scatter(sub["age"], sub[metric], color=col, marker=mrk,
                       s=scat_s, alpha=scat_alpha, linewidths=0.4, zorder=2)
            ax.plot(age_g, mu, color=col, lw=lw_mean, ls=ls_mean, zorder=4)
            ax.fill_between(age_g, lo, hi, color=col, alpha=0.10, zorder=3)
            ax.plot(age_g, lo, color=col, lw=lw_ci, ls=cfg.LS_CI, alpha=0.6, zorder=3)
            ax.plot(age_g, hi, color=col, lw=lw_ci, ls=cfg.LS_CI, alpha=0.6, zorder=3)

        if ext_df is not None and metric in ext_df.columns:
            ext_s_df = ext_df[(ext_df["timepoint"] == stage_name) &
                              ext_df[metric].notna() & ext_df["age"].notna()]
            for sex_code, col in [(female_code, cfg.COL_FEMALE),
                                  (male_code,   cfg.COL_MALE)]:
                sub_ext = ext_s_df[ext_s_df["sex_numeric"] == sex_code]
                if not sub_ext.empty:
                    ax.scatter(sub_ext["age"], sub_ext[metric],
                               color=col, marker="D", s=ext_s, alpha=0.85,
                               edgecolors="black", linewidths=0.4, zorder=6)

    ax.axvline(37.0, color="gray", ls=":", lw=1.0, alpha=0.6, zorder=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.2, ls=":", zorder=1)
    ax.set_axisbelow(True)


def _make_panel_figure(metrics: List[str], nrows: int, ncols: int,
                       stage_models: dict,
                       df_fetal: pd.DataFrame, df_neo: pd.DataFrame,
                       female_code: int, male_code: int,
                       cfg, ext_df: Optional[pd.DataFrame],
                       fig_width: float, fig_height: float,
                       suptitle: str, outname: str,
                       save_pdf: bool = True,
                       dpi: int = 300) -> plt.Figure:
    """Generic multi-panel normative figure.

    Automatically scales fonts and marker sizes for narrow (single-column) figures.
    Saves PNG at *dpi* and, when save_pdf=True, also a companion PDF.
    """
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})
    # Scale style to figure width (MIT single-col = 3.5", double-col = 7")
    compact = fig_width <= 6.0   # single-column (≤5.5") and narrower
    label_fs   = 7  if compact else 8
    tick_fs    = 6  if compact else 7
    legend_fs  = 6  if compact else 8
    sup_fs     = 9  if compact else 12
    style = dict(
        scat_s     = 6  if compact else 14,
        scat_alpha = 0.12 if compact else 0.15,
        lw_mean    = 1.2 if compact else 1.8,
        lw_ci      = 0.5 if compact else 0.7,
        ext_s      = 12 if compact else 18,
    )

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(fig_width, fig_height),
                             constrained_layout=False)
    axes_flat = np.array(axes).flatten()

    for idx, metric in enumerate(metrics):
        ax = axes_flat[idx]
        _plot_normative_ax(ax, metric, stage_models, df_fetal, df_neo,
                           female_code, male_code, cfg, ext_df, style=style)
        ax.set_ylabel(format_metric_name(metric), fontsize=label_fs)

        row = idx // ncols
        if row == nrows - 1:
            ax.set_xlabel("Age (weeks GA)", fontsize=label_fs)
        ax.tick_params(labelsize=tick_fs)

    for idx in range(len(metrics), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    legend_handles = _build_legend_handles(
        cfg, ext_center_name=cfg.EXT_CENTER_NAME if ext_df is not None else None)
    legend_ncol = min(len(legend_handles), 3 if compact else 4)
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=legend_ncol, fontsize=legend_fs, framealpha=0.9,
               bbox_to_anchor=(0.5, 0.01))

    if suptitle:
        fig.suptitle(suptitle, fontsize=sup_fs, fontweight="bold", y=1.01)
    bottom_margin = 0.16 if compact else 0.10
    fig.subplots_adjust(hspace=0.22, wspace=0.18, bottom=bottom_margin)

    os.makedirs(cfg.OUTDIR_GAM, exist_ok=True)
    out = cfg.OUTDIR_GAM / outname
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"[FIGURE] Saved: {out}")
    if save_pdf:
        pdf_out = out.with_suffix(".pdf")
        fig.savefig(pdf_out, bbox_inches="tight")
        print(f"[FIGURE] Saved: {pdf_out}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FIGURE API
# ─────────────────────────────────────────────────────────────────────────────

def make_cortical_figure(cfg, stage_models: dict,
                         df_fetal: pd.DataFrame, df_neo: pd.DataFrame,
                         female_code: int, male_code: int,
                         ext_df: Optional[pd.DataFrame] = None,
                         fig_width: float = 16.0,
                         fig_height: Optional[float] = None,
                         save_also_without_proj: bool = True,
                         save_pdf: bool = True,
                         dpi: int = 600) -> plt.Figure:
    """
    3×3 multi-panel figure for cortical metrics (cfg.CORTICAL_METRICS).
    Default: 16" wide (good for screen), 600 dpi, no title.
    For MIT double-column publication use fig_width=7.0; single-column: fig_width=3.5.
    When ext_df is provided and save_also_without_proj=True, also saves a clean
    version without projections (_noproj.png/.pdf).
    """
    metrics = [m for m in cfg.CORTICAL_METRICS if m in stage_models]
    if not metrics:
        raise RuntimeError("No cortical metrics found in stage_models.")

    nrows = 3
    ncols = int(np.ceil(len(metrics) / nrows))
    h = fig_height or round(fig_width * 0.6, 1)   # always wider than tall

    if save_also_without_proj and ext_df is not None:
        _make_panel_figure(
            metrics, nrows, ncols, stage_models, df_fetal, df_neo,
            female_code, male_code, cfg, None,
            fig_width=fig_width, fig_height=h,
            suptitle="", outname="figure_cortical_normative_noproj.png",
            save_pdf=save_pdf, dpi=dpi,
        )

    return _make_panel_figure(
        metrics, nrows, ncols, stage_models, df_fetal, df_neo,
        female_code, male_code, cfg, ext_df,
        fig_width=fig_width, fig_height=h,
        suptitle="", outname="figure_cortical_normative.png",
        save_pdf=save_pdf, dpi=dpi,
    )


def make_spangy_figure(cfg, stage_models: dict,
                       df_fetal: pd.DataFrame, df_neo: pd.DataFrame,
                       female_code: int, male_code: int,
                       ext_df: Optional[pd.DataFrame] = None,
                       fig_width: float = 12.0,
                       fig_height: Optional[float] = None,
                       save_also_without_proj: bool = True,
                       save_pdf: bool = True,
                       dpi: int = 600) -> plt.Figure:
    """
    2×2 multi-panel figure for spangy metrics:
      spangy_dom_band_mean + averaged band powers (b4/b5/b6_power_meanLR).
    Default: 8" wide (good for screen), 600 dpi, no title.
    For MIT double-column publication use fig_width=7.0; single-column: fig_width=3.5.
    When ext_df is provided and save_also_without_proj=True, also saves a clean
    version without projections (_noproj.png/.pdf).
    """
    spangy_avg = [f"{b}_power_meanLR" for b in cfg.SPANGY_BANDS]
    all_spangy = [cfg.SPANGY_DOM_METRIC] + spangy_avg
    metrics = [m for m in all_spangy if m in stage_models]
    if not metrics:
        raise RuntimeError("No spangy metrics found in stage_models. "
                           "Run fit_normative_models first.")

    nrows = 2
    ncols = 2
    h = fig_height or round(fig_width * 0.90, 1)   # taller 2x2 grid

    if save_also_without_proj and ext_df is not None:
        _make_panel_figure(
            metrics, nrows, ncols, stage_models, df_fetal, df_neo,
            female_code, male_code, cfg, None,
            fig_width=fig_width, fig_height=h,
            suptitle="", outname="figure_spangy_normative_noproj.png",
            save_pdf=save_pdf, dpi=dpi,
        )

    return _make_panel_figure(
        metrics, nrows, ncols, stage_models, df_fetal, df_neo,
        female_code, male_code, cfg, ext_df,
        fig_width=fig_width, fig_height=h,
        suptitle="", outname="figure_spangy_normative.png",
        save_pdf=save_pdf, dpi=dpi,
    )


def plot_normative_single(metric: str, cfg, stage_models: dict,
                          df_fetal: pd.DataFrame, df_neo: pd.DataFrame,
                          female_code: int, male_code: int,
                          ext_df: Optional[pd.DataFrame] = None,
                          ext_z_long: Optional[pd.DataFrame] = None,
                          adj_df: Optional[pd.DataFrame] = None,
                          fig_width: float = 10.0,
                          fig_height: Optional[float] = None,
                          save_pdf: bool = True,
                          dpi: int = 600) -> plt.Figure:
    """
    Publication-quality single-metric normative trajectory.

    Pass ext_z_long + adj_df to overlay ComBat-harmonized BCNatal projections
    (filled diamonds) instead of raw projections.  ext_df shows raw (unharmonized)
    projections when provided without adj_df.

    Saved to cfg.OUTDIR_GAM / 'normative_{metric}.png' (+.pdf).
    """
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})
    compact = fig_width <= 6.0
    label_fs  = 7 if compact else 8
    tick_fs   = 6 if compact else 7
    legend_fs = 6 if compact else 7
    style = dict(
        scat_s=6 if compact else 14, scat_alpha=0.12 if compact else 0.15,
        lw_mean=1.2 if compact else 1.8, lw_ci=0.5 if compact else 0.7,
        ext_s=12 if compact else 18,
    )

    h = fig_height or round(fig_width * 0.52, 1)
    fig, ax = plt.subplots(figsize=(fig_width, h), constrained_layout=False)

    # Normative curves + optional raw projections
    _plot_normative_ax(ax, metric, stage_models, df_fetal, df_neo,
                       female_code, male_code, cfg,
                       ext_df if adj_df is None else None,
                       style=style)

    # ComBat-harmonized projections
    show_harmonized = (ext_z_long is not None and adj_df is not None
                       and metric in ext_z_long["metric"].values
                       and metric in adj_df.columns)
    if show_harmonized:
        z_sub = ext_z_long[ext_z_long["metric"] == metric].copy()
        z_sub["sample_id"] = z_sub["participant_id"] + "__" + z_sub["stage"]
        z_sub["z_adjusted"] = z_sub["sample_id"].map(adj_df[metric])
        z_sub["y_harmonized"] = (z_sub["y_predicted"]
                                 + z_sub["z_adjusted"] * z_sub["sigma_stage"])
        ext_s = style["ext_s"]
        for sex_code, col in [(female_code, cfg.COL_FEMALE),
                              (male_code,   cfg.COL_MALE)]:
            sub = z_sub[(z_sub["sex_numeric"] == sex_code)
                        & z_sub["y_harmonized"].notna()
                        & z_sub["age"].notna()]
            if not sub.empty:
                ax.scatter(sub["age"], sub["y_harmonized"],
                           color=col, marker="D", s=ext_s,
                           edgecolors="black", linewidths=0.4,
                           alpha=0.85, zorder=6)

    ax.set_xlabel("Age (weeks GA)", fontsize=label_fs)
    ax.set_ylabel(format_metric_name(metric), fontsize=label_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.2, ls=":", zorder=1)
    ax.set_axisbelow(True)

    ext_label = cfg.EXT_CENTER_NAME if (show_harmonized or ext_df is not None) else None
    legend_handles = _build_legend_handles(cfg, ext_center_name=ext_label)
    ax.legend(handles=legend_handles, loc="upper left",
              ncol=1, fontsize=legend_fs, framealpha=0.9)

    safe = metric.replace(" ", "_").replace("/", "-")
    out  = cfg.OUTDIR_GAM / f"normative_{safe}.png"
    os.makedirs(cfg.OUTDIR_GAM, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"[FIGURE] Saved: {out}")
    if save_pdf:
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
        print(f"[FIGURE] Saved: {out.with_suffix('.pdf')}")
    return fig


# Okabe-Ito colorblind-safe highlight palette (no yellow)
_SPAGHETTI_HL_COLORS = ["#2056ff", "#ff3d67", "#ff9100", "#65003d", "#009e73",
                         "#56b4e9", "#cc79a7", "#d55e00"]


def make_spaghetti_figure(metric: str,
                           z_long: pd.DataFrame,
                           stage_models: dict,
                           df_fetal: pd.DataFrame,
                           df_neo: pd.DataFrame,
                           cfg,
                           female_code: int = 0,
                           male_code: int = 1,
                           sex_filter: str = "both",
                           n_highlight: int = 5,
                           fig_width: float = 12.0,
                           fig_height: float = 3.0,
                           save_pdf: bool = True,
                           dpi: int = 600) -> plt.Figure:
    """
    Two-panel figure per metric:
      Left  — normative GAM curves (background scatter + CI bands) with the
              n_highlight longitudinal subjects' raw trajectories overlaid in
              Okabe-Ito colors.
      Right — z-score spaghetti: all subjects in gray, same highlighted
              subjects in the same colors.

    sex_filter: 'female', 'male', or 'both'
    Saved to cfg.OUTDIR_GAM / 'spaghetti_{metric}_{sex_filter}.png' (+.pdf).
    """
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})
    compact = fig_width <= 6.0
    label_fs  = 7 if compact else 8
    tick_fs   = 6 if compact else 7
    legend_fs = 6 if compact else 7
    style = dict(
        scat_s=6 if compact else 12, scat_alpha=0.10,
        lw_mean=1.2 if compact else 1.6, lw_ci=0.5 if compact else 0.7,
        ext_s=0,
    )

    h = fig_height or round(fig_width * 0.56, 1)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(fig_width, h),
                                      constrained_layout=False)

    # ── sex filter ────────────────────────────────────────────────────────────
    sex_codes = ([female_code] if sex_filter in ("female", "both") else []) + \
                ([male_code]   if sex_filter in ("male",   "both") else [])

    z_m = z_long[z_long["metric"] == metric].copy()
    if sex_codes:
        z_m = z_m[z_m["sex_numeric"].isin(sex_codes)]

    # ── longitudinal subjects (both stages) ───────────────────────────────────
    both_ids = (
        z_m.groupby("participant_id")["stage"]
        .apply(lambda x: set(x))
        .pipe(lambda s: s[s.apply(lambda stg: "fetal" in stg and "neonatal" in stg)])
        .index.tolist()
    )
    highlight_ids = both_ids[:n_highlight]
    print(f"[SPAGHETTI] '{metric}' sex={sex_filter}  "
          f"{len(both_ids)} longitudinal subjects  "
          f"{len(highlight_ids)} highlighted")

    col_bg = "#aaaaaa"

    # ─────────────────────────────────────────────────────────────────────────
    # LEFT panel — normative curves + raw highlighted trajectories
    # ─────────────────────────────────────────────────────────────────────────
    _plot_normative_ax(ax_l, metric, stage_models, df_fetal, df_neo,
                       female_code, male_code, cfg, ext_df=None, style=style)

    for i, sid in enumerate(highlight_ids):
        col  = _SPAGHETTI_HL_COLORS[i % len(_SPAGHETTI_HL_COLORS)]
        subj = z_m[z_m["participant_id"] == sid].sort_values("age")
        subj = subj[subj["y_observed"].notna() & subj["age"].notna()]
        if subj.empty:
            continue
        subj_f = subj[subj["stage"] == "fetal"]
        subj_n = subj[subj["stage"] == "neonatal"]
        ax_l.plot(subj["age"], subj["y_observed"],
                  color=col, lw=1.8, zorder=6)
        ax_l.scatter(subj_f["age"], subj_f["y_observed"],
                     color=col, marker="o", s=24, zorder=7)
        ax_l.scatter(subj_n["age"], subj_n["y_observed"],
                     color=col, marker="x", s=28, linewidths=1.6, zorder=7)

    ax_l.set_xlabel("Age (weeks GA)", fontsize=label_fs)
    ax_l.set_ylabel(format_metric_name(metric), fontsize=label_fs)
    ax_l.tick_params(labelsize=tick_fs)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    # ─────────────────────────────────────────────────────────────────────────
    # RIGHT panel — z-score spaghetti
    # ─────────────────────────────────────────────────────────────────────────
    ax_r.axhspan(-1.96,  1.96, color="#cccccc", alpha=0.30, zorder=1)
    ax_r.axhspan(-1.0,   1.0,  color="#dddddd", alpha=0.25, zorder=1)
    ax_r.axhline(0,      color="black", lw=0.8, ls="-",  alpha=0.40, zorder=2)
    ax_r.axhline( 1.96,  color="gray",  lw=0.7, ls="--", alpha=0.50, zorder=2)
    ax_r.axhline(-1.96,  color="gray",  lw=0.7, ls="--", alpha=0.50, zorder=2)
    ax_r.axvline(37.0,   color="gray",  lw=1.0, ls=":",  alpha=0.70, zorder=2)

    for sid in both_ids:
        subj   = z_m[z_m["participant_id"] == sid].sort_values("age")
        subj   = subj[subj["z_score"].notna()]
        if subj.empty:
            continue
        subj_f = subj[subj["stage"] == "fetal"]
        subj_n = subj[subj["stage"] == "neonatal"]
        if sid in highlight_ids:
            col = _SPAGHETTI_HL_COLORS[highlight_ids.index(sid) % len(_SPAGHETTI_HL_COLORS)]
            ax_r.plot(subj["age"], subj["z_score"], color=col, lw=1.8, zorder=6)
            ax_r.scatter(subj_f["age"], subj_f["z_score"],
                         color=col, marker="o", s=24, zorder=7)
            ax_r.scatter(subj_n["age"], subj_n["z_score"],
                         color=col, marker="x", s=28, linewidths=1.6, zorder=7)
        else:
            ax_r.plot(subj["age"], subj["z_score"],
                      color=col_bg, lw=0.7, alpha=0.25, zorder=3)
            ax_r.scatter(subj_f["age"], subj_f["z_score"],
                         color=col_bg, marker="o", s=6, alpha=0.25, zorder=3)
            ax_r.scatter(subj_n["age"], subj_n["z_score"],
                         color=col_bg, marker="x", s=8, linewidths=0.7,
                         alpha=0.25, zorder=3)

    ax_r.set_xlabel("Age (weeks GA)", fontsize=label_fs)
    ax_r.set_ylabel("Z-score", fontsize=label_fs)
    ax_r.tick_params(labelsize=tick_fs)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.grid(True, alpha=0.15, ls=":", zorder=1)
    ax_r.set_axisbelow(True)

    # ── combined side legend (outside right edge) ─────────────────────────────
    side_handles = [
        Line2D([0], [0], color=cfg.COL_FEMALE, lw=1.4, label="Female"),
        Line2D([0], [0], color=cfg.COL_MALE,   lw=1.4, label="Male"),
        Line2D([0], [0], color="dimgray", lw=0, marker="o", ms=4, label="Fetal"),
        Line2D([0], [0], color="dimgray", lw=0, marker="x", ms=4,
               markeredgewidth=1.4, label="Neonatal"),
        mpatches.Patch(color="#cccccc", alpha=0.70, label="±1.96σ"),
        Line2D([0], [0], color="gray", lw=1.0, ls=":", label="37 wk GA"),
    ]
    for i, sid in enumerate(highlight_ids):
        col = _SPAGHETTI_HL_COLORS[i % len(_SPAGHETTI_HL_COLORS)]
        side_handles.append(Line2D([0], [0], color=col, lw=1.8,
                                   label=str(sid)[:10]))

    fig.subplots_adjust(left=0.08, right=0.76, top=0.95, bottom=0.12,
                        wspace=0.28)
    fig.legend(handles=side_handles, loc="center left",
               bbox_to_anchor=(0.78, 0.5),
               fontsize=legend_fs, ncol=1, framealpha=0.9,
               borderaxespad=0.0)

    os.makedirs(cfg.OUTDIR_GAM, exist_ok=True)
    safe = metric.replace(" ", "_").replace("/", "-")
    out  = cfg.OUTDIR_GAM / f"spaghetti_{safe}_{sex_filter}.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"[FIGURE] Saved: {out}")
    if save_pdf:
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
        print(f"[FIGURE] Saved: {out.with_suffix('.pdf')}")
    return fig


# ── Band colours used by make_spangy_bands_figure ─────────────────────────────
_BAND_COLORS: Dict[str, str] = {
    "b4_power_meanLR": "#1f77b4",   # blue
    "b5_power_meanLR": "#ff7f0e",   # orange
    "b6_power_meanLR": "#2ca02c",   # green
}
_BAND_LABELS: Dict[str, str] = {
    "b4_power_meanLR": "B4",
    "b5_power_meanLR": "B5",
    "b6_power_meanLR": "B6",
}


def make_spangy_bands_figure(cfg, stage_models: dict,
                              df_fetal: pd.DataFrame, df_neo: pd.DataFrame,
                              female_code: int, male_code: int,
                              fig_width: float = 7.2,
                              fig_height: Optional[float] = None,
                              save_pdf: bool = True,
                              dpi: int = 600) -> plt.Figure:
    """
    Single-panel figure with B4, B5, B6 band powers for fetal and neonatal
    stages overlaid on shared axes (fetal GA 20-38, neonatal GA 37-44+).
    Color = band, line style = sex (solid=female, dashed=male).
    Vertical dotted line at 37 wk GA marks the fetal/neonatal boundary.
    Saved to cfg.OUTDIR_GAM / 'figure_spangy_bands.png' (+.pdf).
    """
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})
    h = fig_height or round(fig_width * 0.52, 1)
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, h),
                           constrained_layout=False)

    compact = fig_width <= 6.0
    lw_mean   = 1.2 if compact else 1.6
    lw_ci     = 0.5 if compact else 0.7
    scat_s    = 6   if compact else 12
    label_fs  = 7   if compact else 8
    tick_fs   = 6   if compact else 7
    legend_fs = 6   if compact else 7

    for stage_name, df_train in [("fetal", df_fetal), ("neonatal", df_neo)]:
        for band_metric, band_col in _BAND_COLORS.items():
            if band_metric not in stage_models:
                continue
            models_m = stage_models[band_metric]

            for sex_lbl, sex_code, ls in [
                    ("female", female_code, "-"),
                    ("male",   male_code,   "--")]:
                key = f"{stage_name}_{sex_lbl}"
                if key not in models_m:
                    continue
                gam_k, sigma_k = models_m[key]
                sub = df_train[df_train[band_metric].notna() &
                               (df_train["sex_numeric"] == sex_code)]
                if sub.empty:
                    continue

                age_g = np.linspace(sub["age"].min(), sub["age"].max(), 200)
                mu, lo, hi = _gam_ci(gam_k, sigma_k, age_g)

                ax.scatter(sub["age"], sub[band_metric], color=band_col,
                           s=scat_s, alpha=0.08, zorder=2)
                ax.plot(age_g, mu, color=band_col, lw=lw_mean, ls=ls, zorder=4)
                ax.fill_between(age_g, lo, hi, color=band_col, alpha=0.08, zorder=3)
                ax.plot(age_g, lo, color=band_col, lw=lw_ci,
                        ls=(0, (2, 3)), alpha=0.5, zorder=3)
                ax.plot(age_g, hi, color=band_col, lw=lw_ci,
                        ls=(0, (2, 3)), alpha=0.5, zorder=3)

    ax.axvline(37.0, color="gray", ls=":", lw=1.0, alpha=0.6, zorder=2)

    ax.set_xlabel("Age (weeks GA)", fontsize=label_fs)
    ax.set_ylabel("Band power (L+R avg)", fontsize=label_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.20, ls=":", zorder=1)
    ax.set_axisbelow(True)

    # ── Legend ────────────────────────────────────────────────────────────────
    handles: List[Line2D] = []
    for band_metric, band_col in _BAND_COLORS.items():
        if band_metric in stage_models:
            handles.append(Line2D([0], [0], color=band_col, lw=2,
                                  label=_BAND_LABELS[band_metric]))
    handles += [
        Line2D([0], [0], color="dimgray", lw=1.5, ls="-",  label="Female"),
        Line2D([0], [0], color="dimgray", lw=1.5, ls="--", label="Male"),
        Line2D([0], [0], color="gray",    lw=1.0, ls=":",  label="37 wk GA"),
    ]
    ax.legend(handles=handles, loc="upper left",
              ncol=1, fontsize=legend_fs, framealpha=0.9)

    fig.tight_layout()

    os.makedirs(cfg.OUTDIR_GAM, exist_ok=True)
    out = cfg.OUTDIR_GAM / "figure_spangy_bands.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"[FIGURE] Saved: {out}")
    if save_pdf:
        pdf_out = out.with_suffix(".pdf")
        fig.savefig(pdf_out, bbox_inches="tight")
        print(f"[FIGURE] Saved: {pdf_out}")
    return fig
