"""
Score new subjects against the fitted dHCP normative models.

Input CSV, one row per scan, with columns:
    subject_id, stage ('fetal' | 'neonatal'), sex ('female' | 'male'),
    age (weeks GA / PMA at scan), and any descriptor columns named as in
    normative/config.py (e.g. vol_tbv, lgi, b5_power, ...).

    .venv/bin/python score_new_data.py new_scans.csv -o scored.csv
    .venv/bin/python score_new_data.py --export-centiles centiles/

Outputs a long table with the z-score of every scan × descriptor and, for
subjects with both a fetal and a neonatal scan, the conditional change score
(cSDS) using the dHCP coefficients in outputs/csds_per_descriptor.csv.

New scans from another site should be harmonized to the dHCP reference before
their z-scores are interpreted (see normative.analyses.harmonize).
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from normative import config as C
from normative import models as M

CENTILES = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]


def load_models(path=C.OUT_DIR / "models.pkl"):
    return pickle.load(open(path, "rb"))


def export_centiles(models, outdir: Path, step: float = 0.5):
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for (key, stage, sex), m in sorted(models.items()):
        if m is None:
            continue
        ages = np.arange(np.ceil(m.age_min / step) * step, m.age_max + 1e-9, step)
        q = m.quantile(ages, CENTILES)
        for i, a in enumerate(ages):
            rows.append(dict(metric=key, stage=stage, sex=sex, age=a,
                             **{f"p{100 * c:g}": q[j, i] for j, c in enumerate(CENTILES)}))
    tab = pd.DataFrame(rows)
    tab.to_csv(outdir / "centiles.csv", index=False)
    spec = M.model_table(models)
    spec.to_csv(outdir / "model_specs.csv", index=False)
    print(f"wrote {outdir / 'centiles.csv'} ({len(tab)} rows)")


def score_file(path, models, out):
    df = pd.read_csv(path)
    df = df.rename(columns={"subject_id": "pid"})
    df["cohort"] = "new"
    keys = [k for k in C.ALL_KEYS if k in df.columns]
    if not keys:
        raise SystemExit("no descriptor columns found; see normative/config.py for names")
    z = M.score(df, models, keys)
    coef_path = C.OUT_DIR / "csds_per_descriptor.csv"
    if coef_path.exists():
        coefs = pd.read_csv(coef_path, index_col="metric")
        w = z.pivot_table(index=["pid", "metric"], columns="stage", values="z").reset_index()
        if {"fetal", "neonatal"} <= set(w.columns):
            w = w.dropna(subset=["fetal", "neonatal"])
            a, b, s = (w["metric"].map(coefs[c]) for c in ("alpha", "beta", "s"))
            w["csds"] = (w["neonatal"] - (a + b * w["fetal"])) / s
            z = z.merge(w[["pid", "metric", "csds"]], on=["pid", "metric"], how="left")
    z.to_csv(out, index=False)
    print(f"wrote {out} ({len(z)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("-o", "--out", default="scored.csv")
    ap.add_argument("--export-centiles", metavar="DIR")
    a = ap.parse_args()
    mods = load_models()
    if a.export_centiles:
        export_centiles(mods, Path(a.export_centiles))
    if a.csv:
        score_file(a.csv, mods, a.out)
