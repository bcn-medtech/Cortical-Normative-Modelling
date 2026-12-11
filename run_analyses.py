"""
Run every analysis of the manuscript and write tables to outputs/.

    .venv/bin/python run_analyses.py            # fit models (≈5 min on 12 cores) + analyses
    .venv/bin/python run_analyses.py --reuse    # reuse outputs/models.pkl and the cross-vs-longitudinal fits

Outputs (outputs/):
    models.pkl, model_specs.csv            fitted normative models
    zscores.csv                            z-scores of every dHCP and BCNatal scan
    calibration.csv                        Appendix A.3
    sex_differences.csv, table2.tex        Section 3.2 / Table 2
    cross_vs_longitudinal.csv              Section 3.3.1
    rank_stability.csv                     Section 3.3.2
    csds_per_descriptor.csv                Section 3.3.3
    supplementary_S1_csds.csv              per-subject change scores (Supplementary)
    harmonized_bcnatal.csv                 Section 2.5 / Appendix A.4
    cohort.csv                             Table 1 counts
    summary.json                           headline numbers, for checking against the text
"""
from __future__ import annotations

import argparse
import json
import pickle
import warnings

import numpy as np
import pandas as pd

from normative import analyses as A
from normative import config as C
from normative import data
from normative import models as M

warnings.filterwarnings("ignore")


def _r(x, n=3):
    if isinstance(x, tuple):
        return tuple(round(float(v), n) for v in x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), n)
    return x


def main(reuse: bool, n_jobs: int):
    out = C.OUT_DIR
    out.mkdir(exist_ok=True)
    scans = data.load_dhcp()
    ext = data.load_bcnatal()
    allscans = pd.concat([scans, ext], ignore_index=True)
    data.describe(allscans).to_csv(out / "cohort.csv", index=False)

    # ── normative models ──
    mpath = out / "models.pkl"
    if reuse and mpath.exists():
        models = pickle.load(open(mpath, "rb"))
    else:
        models = M.fit_models(scans[scans["normative"]], C.ALL_KEYS, n_jobs=n_jobs)
        pickle.dump(models, open(mpath, "wb"))
    M.model_table(models).to_csv(out / "model_specs.csv", index=False)

    z = M.score(allscans, models, C.ALL_KEYS)
    z = z.merge(allscans[["pid", "stage", "cohort", "normative", "longitudinal"]],
                on=["pid", "stage", "cohort"], how="left")
    S = {}

    # ── A.3 calibration (training scans, 28 core descriptors) ──
    ztrain = z[(z["cohort"] == "dhcp") & (z["normative"] == True) & z["metric"].isin(C.CORE_KEYS)]  # noqa: E712
    cal, S["calibration"] = A.calibration(ztrain)
    cal.to_csv(out / "calibration.csv", index=False)

    # ── 3.2 sex differences ──
    sex = A.sex_differences(scans[scans["normative"]], n_jobs=n_jobs)
    sex.to_csv(out / "sex_differences.csv", index=False)
    core = sex[sex["core"]]
    S["sex"] = dict(n_sig_welch=int((core["q_welch"] < 0.05).sum()),
                    n_sig_fetal=int(((core["q_welch"] < 0.05) & (core.stage == "fetal")).sum()),
                    n_sig_neonatal=int(((core["q_welch"] < 0.05) & (core.stage == "neonatal")).sum()),
                    n_comparisons=len(core))
    _table2(sex, out / "table2.tex")

    # ── 2.5 harmonization (per stage; plus the rejected single-correction variant) ──
    hz = A.harmonize(z, models, by_stage=True)
    hz1 = A.harmonize(z, models, by_stage=False)
    hz.to_csv(out / "harmonized_bcnatal.csv", index=False)
    abs_v = [k for k in C.VOLUME_KEYS if k.startswith("vol_")]
    rel_v = [k for k in C.VOLUME_KEYS if k.startswith("rel_")]
    S["harmonization"] = dict(pct_outside_abs=A.pct_outside(hz, abs_v),
                              pct_outside_rel=A.pct_outside(hz, rel_v))
    # stage offsets left by a single correction (Appendix A.4)
    off = (hz1.groupby(["metric", "stage"])["z_harm"].mean().unstack())
    off["opposite_sign"] = np.sign(off["fetal"]) != np.sign(off["neonatal"])
    off.to_csv(out / "harmonization_single_correction_offsets.csv")

    # ── 3.3.1 cross-sectional vs longitudinal reference ──
    cpath = out / "cross_vs_longitudinal.csv"
    if reuse and cpath.exists():
        cvl = pd.read_csv(cpath)
    else:
        cvl = A.cross_vs_longitudinal(scans, n_jobs=n_jobs)
        cvl.to_csv(cpath, index=False)
    f = cvl[cvl["fitted"]]
    S["cross_vs_long"] = dict(
        n_fitted=len(f), not_fitted=cvl.loc[~cvl.fitted, ["metric", "stage", "sex"]].values.tolist(),
        n_sig_fdr=int((f["q_welch"] < 0.05).sum()),
        sig=f.loc[f["q_welch"] < 0.05, ["metric", "stage", "sex", "d", "q_welch"]].round(3).values.tolist(),
        median_abs_d=f["d"].abs().median(), iqr_abs_d=tuple(f["d"].abs().quantile([.25, .75])),
        median_pct_diff=f["median_pct_diff"].median(), median_shape_r=f["shape_r"].median(),
        median_n_long=f["n_long"].median(),
        n_equivalent_raw=int((f["p_tost"] < 0.05).sum()), n_equivalent_fdr=int((f["q_tost"] < 0.05).sum()))
    if "q_level_adj_pna" in f:
        neo = scans[scans["stage"] == "neonatal"]
        pna = neo["age"] - neo["birth_age"]
        lg = neo["longitudinal"]
        S["cross_vs_long"].update(
            n_sig_fdr_adj_pna=int((f["q_level_adj_pna"] < 0.05).sum()),
            sig_adj_pna=f.loc[f["q_level_adj_pna"] < 0.05, ["metric", "stage", "sex"]].values.tolist(),
            postnatal_weeks_median_long_vs_pool=(round(pna[lg].median(), 2),
                                                 round(pna[~lg & neo["normative"]].median(), 2)))

    # ── 3.3.2 rank stability; 3.3.3 cSDS ──
    zh = z.copy()
    zh = zh.merge(hz[["pid", "stage", "metric", "z_harm"]], on=["pid", "stage", "metric"], how="left")
    zh["z_use"] = np.where(zh["cohort"] == "dhcp", zh["z"], zh["z_harm"])
    pw = A.paired_z(zh.drop(columns="z").rename(columns={"z_use": "z"}), allscans)
    rs, rs_sum = A.rank_stability(pw)
    rs.to_csv(out / "rank_stability.csv", index=False)
    vol_abs = rs[(rs.domain == "volume") & (rs.subdomain == "absolute")]
    lk = rs[rs.metric.isin(C.LONGITUDINAL_KEYS)]
    morph, spec = rs[rs.domain == "morphometric"], rs[rs.domain == "spectral"]
    S["rank_stability"] = dict(
        n_pairs_vol=int(vol_abs["n"].max()), n_pairs_surf=int(morph["n"].max()),
        vol_abs_median_r=vol_abs["r"].median(), vol_abs_range=(vol_abs.r.min(), vol_abs.r.max()),
        vol_abs_n_sig=int((vol_abs.p < 0.05).sum()),
        morph_median_r=morph["r"].median(), morph_range=(morph.r.min(), morph.r.max()),
        morph_n_sig=int((morph.p < 0.05).sum()),
        spectral_r=spec.set_index("metric")["r"].round(2).to_dict(),
        median_r_folding=rs_sum["median_r_folding"],
        rel_bands=rs[rs.domain == "spectral_rel"].set_index("metric")[["r", "p"]].round(3).to_dict("index"),
        r_by_metric=rs.set_index("metric")["r"].round(2).to_dict(),
        dz_vs_zfetal_median=lk["r_dz_vs_zfetal"].median(),
        dz_vs_zfetal_range=(lk["r_dz_vs_zfetal"].min(), lk["r_dz_vs_zfetal"].max()))
    for k in ("absolute_volumes", "all_volumes"):
        d = rs_sum[k]
        S["rank_stability"][f"kruskal_{k}"] = dict(H=d["H"], p=d["p"],
                                                   dunn=d["dunn"].round(3).to_dict())

    pw, per, cs_sum = A.conditional_change(pw)
    per.to_csv(out / "csds_per_descriptor.csv")
    S["csds"] = cs_sum
    s1 = pw[pw["cohort"] == "dhcp"].pivot_table(index=["pid", "sex"], columns="metric",
                                                values="csds").round(3)
    s1.to_csv(out / "supplementary_S1_csds.csv")
    pw.to_csv(out / "paired_scores.csv", index=False)
    z.to_csv(out / "zscores.csv", index=False)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return _r(o) if isinstance(o, (float, np.floating)) else (int(o) if isinstance(o, np.integer) else o)
    json.dump(clean(S), open(out / "summary.json", "w"), indent=1)
    print(json.dumps(clean(S), indent=1))


def _table2(sex: pd.DataFrame, path):
    """LaTeX body of Table 2 (d and q per descriptor and stage)."""
    t = sex[sex["core"]].pivot_table(index="metric", columns="stage", values=["d", "q_welch"])
    lines = []
    sections = [("Absolute volume", [k for k in C.CORE_KEYS if k.startswith("vol_")]),
                ("Relative volume (fraction of TBV)", [k for k in C.CORE_KEYS if k.startswith("rel_")]),
                ("Cortical morphometry", [k for k in C.CORE_KEYS if C.DESC[k]["domain"] == "morphometric"]),
                ("Spectral (SPANGY)", [k for k in C.CORE_KEYS if C.DESC[k]["domain"] == "spectral"])]
    order_morph = ["surface_area", "thickness", "sulc", "dpf", "lgi", "mean_curvature",
                   "gaussian_curvature", "curvedness_index", "folding_index", "shape_index"]

    def cell(d, q):
        qs = "<0.001" if q < 0.001 else f"{q:.3f}"
        ds = f"{d:.2f}".replace("-", "$-$")
        return (f"\\textbf{{{ds}}} & \\textbf{{{qs}}}" if q < 0.05 else f"{ds} & {qs}")
    for title, keys in sections:
        if title == "Cortical morphometry":
            keys = order_morph
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for k in keys:
            row = [C.DESC[k]["label"] if C.DESC[k]["key"] != "vol_tbv" else "Total brain volume"]
            for st in C.STAGES:
                row.append(cell(t.loc[k, ("d", st)], t.loc[k, ("q_welch", st)]))
            lines.append(" & ".join(row) + " \\\\")
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="reuse outputs/models.pkl")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    main(a.reuse, a.jobs)
