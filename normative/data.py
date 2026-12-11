"""
Build the analysis cohorts: one row per scan, with stage, age, sex and every
descriptor in config.DESCRIPTORS as a column.

    scans = load_dhcp()          # dHCP fetal + neonatal (term-born, QC'd)
    ext   = load_bcnatal()       # BCNatal healthy controls
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C


def _pid(s: pd.Series) -> pd.Series:
    """Normalise participant IDs: strip 'sub-' prefix and whitespace."""
    return s.astype(str).str.strip().str.replace(r"^sub-", "", regex=True)


def _read(path, **kw) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, **kw)
    df.columns = [c.strip() for c in df.columns]
    return df


# ── Descriptor extraction ─────────────────────────────────────────────────────
def _volumes(df: pd.DataFrame) -> pd.DataFrame:
    """Absolute and relative (fraction of TBV) volumes from a pipeline_all_measures CSV."""
    out = pd.DataFrame(index=df.index)
    tbv = pd.to_numeric(df["volume"], errors="coerce")
    out["vol_tbv"] = tbv
    for key, src in C.TISSUE_SRC.items():
        v = pd.to_numeric(df[f"volume - {src}"], errors="coerce")
        out[f"vol_{key}"] = v
        out[f"rel_{key}"] = v / tbv
    for key, src in C.PIPELINE_SURF.items():
        out[key] = pd.to_numeric(df[src], errors="coerce")
    return out


def _slam(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """SLAM morphometry + SPANGY band power (mean of hemispheres).

    prefix: '' for the fetal dHCP file (whole-brain columns, e.g. 'LGI_mean'),
            'overall_' for the neonatal / BCNatal files.
    """
    out = pd.DataFrame(index=df.index)
    for key, stem in C.SLAM_STEMS.items():
        out[key] = pd.to_numeric(df[f"{prefix}{stem}"], errors="coerce")
    for b in ("b4", "b5", "b6"):
        out[f"{b}_power"] = df[[f"{b}_power_L", f"{b}_power_R"]].astype(float).mean(axis=1)
        out[f"{b}_rel"] = df[[f"{b}_proportion_L", f"{b}_proportion_R"]].astype(float).mean(axis=1)
    return out


# ── dHCP ──────────────────────────────────────────────────────────────────────
def fetal_session_ages() -> pd.DataFrame:
    """GA at scan of every dHCP fetal session, from the NDA release metadata.

    The CSV has unquoted commas inside fields, so the manifest name, age (days)
    and age type are matched directly on each line.
    """
    rows = []
    with open(C.FET_SESSIONS_CSV) as fh:
        for line in fh:
            m = re.search(r"sub-(\w+)_ses-(\d+)\.json,,(\d+),(\d+),", line)
            if m:
                rows.append(dict(pid=m.group(1), session=int(m.group(2)),
                                 ga=int(m.group(3)) / 7))
    return pd.DataFrame(rows).drop_duplicates()


def _load_dhcp_fetal(participants: pd.DataFrame) -> pd.DataFrame:
    demo = _read(C.FET_DEMO_CSV)[["participant_id", "gestational_weeks", "sex_at_birth"]]
    demo["pid"] = _pid(demo["participant_id"])
    demo["sex"] = demo["sex_at_birth"].map({"F": "female", "M": "male"})

    vol = _read(C.FET_VOL_CSV)
    vol["pid"] = _pid(vol["participant_id"])
    vol = pd.concat([vol[["pid", "session ID"]], _volumes(vol)], axis=1)
    # For subjects scanned twice in utero, the volume CSV can hold one session's
    # volumes next to the other session's GA (14 scans, none with a surface).
    # Use the GA of the session the volumes were computed on.
    ses = fetal_session_ages().rename(columns={"session": "session ID", "ga": "age_vol"})
    vol = vol.merge(ses, on=["pid", "session ID"], how="left").drop(columns="session ID")

    surf = _read(C.FET_SURF_CSV)
    surf["pid"] = _pid(surf["subject_id"])
    surf = pd.concat([surf[["pid"]], _slam(surf, prefix="")], axis=1)

    df = demo[["pid", "gestational_weeks", "sex"]].rename(columns={"gestational_weeks": "age"})
    df = df.merge(vol, on="pid", how="left").merge(surf, on="pid", how="left")
    df = df.merge(participants[["pid", "birth_age", "birth_weight"]], on="pid", how="left")
    df["age"] = df["age_vol"].fillna(df["age"])
    df = df.drop(columns="age_vol")
    df["stage"] = "fetal"
    return df


def _load_dhcp_neonatal(participants: pd.DataFrame, roster: set) -> pd.DataFrame:
    """Neonatal scans: the cross-sectional cohort (subjects in the main surface
    CSV) plus the neonatal sessions of the longitudinal roster.

    Volumes and thickness/sulc/SA come from one CSV with one session per
    subject; its session gives the scan age. SLAM/SPANGY descriptors come
    from the main surface CSV, or from the longitudinal surface CSV for roster
    subjects absent from it.
    """
    age = _read(C.NEO_SESSION_CSV).set_index("session_id")["scan_age"]

    vol = _read(C.NEO_VOL_CSV)
    vol["pid"] = _pid(vol["subject ID"])
    vol = pd.concat([vol[["pid"]], vol["session ID"].map(age).rename("age"),
                     _volumes(vol)], axis=1)

    surf = _read(C.NEO_SURF_CSV)
    surf["pid"] = _pid(surf["subject_id"])
    surf = pd.concat([surf[["pid"]], _slam(surf, prefix="overall_")], axis=1)
    cross_sectional = set(surf["pid"])

    lsurf = _read(C.NEO_LONG_SURF_CSV)
    lsurf["pid"] = _pid(lsurf["subject_id"])
    lsurf = pd.concat([lsurf[["pid"]], _slam(lsurf, prefix="")], axis=1)
    lsurf = lsurf[~lsurf["pid"].isin(cross_sectional)]
    surf = pd.concat([surf, lsurf], ignore_index=True)

    pids = pd.DataFrame({"pid": sorted(cross_sectional | (roster & set(vol["pid"])))})
    df = pids.merge(participants, on="pid", how="left")
    df = df.merge(vol, on="pid", how="left").merge(surf, on="pid", how="left")
    df["normative"] = df["pid"].isin(cross_sectional)
    df["stage"] = "neonatal"
    return df


def load_dhcp(verbose: bool = True) -> pd.DataFrame:
    """dHCP term-born reference cohort, one row per scan."""
    part = _read(C.NEO_PARTICIPANTS_TSV, sep="\t")
    part["pid"] = _pid(part["participant_id"])
    part = part[["pid", "sex", "birth_age", "birth_weight"]]

    roster = set(_pid(_read(C.LONGITUDINAL_CSV)["participant_id_clean"]))

    fet = _load_dhcp_fetal(part.drop(columns="sex"))
    neo = _load_dhcp_neonatal(part, roster)
    n_fet0, n_neo0 = len(fet), len(neo)

    # Fetal: known sex, GA window, not born preterm (birth age is known only for
    # subjects who also have a neonatal scan)
    fet = fet[fet["sex"].notna() & (fet["age"] <= C.FETAL_GA_MAX)]
    fet = fet[~(fet["birth_age"] < C.TERM_BIRTH_MIN)]
    fet = fet[fet[C.ALL_KEYS].notna().any(axis=1)]
    fet["normative"] = True
    # Neonatal: term-born, known sex and age
    neo = neo[(neo["birth_age"] >= C.TERM_BIRTH_MIN) & neo["sex"].notna() & neo["age"].notna()]
    neo = neo[neo[C.ALL_KEYS].notna().any(axis=1)]

    # Longitudinal subjects: on the roster and retained at both stages
    paired = roster & set(fet["pid"]) & set(neo["pid"])
    neo = neo[neo["normative"] | neo["pid"].isin(paired)]

    scans = pd.concat([fet, neo], ignore_index=True)
    scans["cohort"] = "dhcp"
    scans["longitudinal"] = scans["pid"].isin(paired)

    if verbose:
        nn = int(neo["normative"].sum())
        print(f"[dHCP] fetal {n_fet0} → {len(fet)} scans | neonatal normative {nn} "
              f"+ {len(neo) - nn} longitudinal-only")
        print(f"[dHCP] longitudinal roster {len(roster)} | paired after filtering {len(paired)}")
    return scans


# ── BCNatal ───────────────────────────────────────────────────────────────────
def load_bcnatal(verbose: bool = True) -> pd.DataFrame:
    """BCNatal healthy controls, one row per scan."""
    info = _read(C.BCN_INFO_CSV)
    info = info[info["diagnosis"].str.lower() == "control"].copy()
    info["pid"] = _pid(info["subject_id"])

    rows = []
    for stage, vol_csv, surf_csv, age_col in [
        ("fetal", C.BCN_FET_VOL_CSV, C.BCN_FET_SURF_CSV, "gestational_weeks"),
        ("neonatal", C.BCN_NEO_VOL_CSV, C.BCN_NEO_SURF_CSV, "scan_age"),
    ]:
        vol = _read(vol_csv)
        vol["pid"] = _pid(vol["subject ID"])
        vol = pd.concat([vol[["pid"]], _volumes(vol)], axis=1)
        surf = _read(surf_csv)
        surf["pid"] = _pid(surf["subject_id"])
        surf = pd.concat([surf[["pid"]], _slam(surf, prefix="overall_")], axis=1)
        df = info[["pid", "sex", age_col]].rename(columns={age_col: "age"})
        df = df.merge(vol, on="pid", how="left").merge(surf, on="pid", how="left")
        # a control scan is used only if its surface was reconstructed
        # (drops sub-034 fetal: 14 fetal scans, 10 paired, as in Table 1)
        df = df[df["lgi"].notna()]
        df["stage"] = stage
        rows.append(df)

    ext = pd.concat(rows, ignore_index=True)
    ext["cohort"] = C.EXT_CENTER
    pairs = ext.groupby("pid")["stage"].nunique()
    ext["longitudinal"] = ext["pid"].map(pairs == 2)
    if verbose:
        n = ext.groupby("stage").size().to_dict()
        print(f"[BCNatal] {ext['pid'].nunique()} controls | scans {n} | paired {int((pairs == 2).sum())}")
    return ext


def describe(scans: pd.DataFrame) -> pd.DataFrame:
    """Scan counts and age summaries per stage, for checking against Table 1."""
    rows = []
    for (cohort, stage), g in scans.groupby(["cohort", "stage"]):
        norm = g[g["normative"] == True] if "normative" in g else g  # noqa: E712
        for subset, h in [("normative", norm), ("paired", g[g["longitudinal"] == True])]:  # noqa: E712
            if h.empty:
                continue
            nv = h["vol_tbv"].notna()
            ns = h["lgi"].notna()
            rows.append(dict(cohort=cohort, stage=stage, subset=subset, n=len(h),
                             n_male=int((h["sex"] == "male").sum()),
                             n_vol=int(nv.sum()), n_vol_f=int((nv & (h.sex == "female")).sum()),
                             n_vol_m=int((nv & (h.sex == "male")).sum()),
                             n_surf=int(ns.sum()), n_surf_f=int((ns & (h.sex == "female")).sum()),
                             n_surf_m=int((ns & (h.sex == "male")).sum()),
                             age_median=round(h["age"].median(), 1),
                             age_min=round(h["age"].min(), 1), age_max=round(h["age"].max(), 1)))
    return pd.DataFrame(rows)
