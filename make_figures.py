"""
Regenerate the manuscript figures from the outputs of run_analyses.py.

    .venv/bin/python make_figures.py

Writes outputs/figures/figure{2,3,4,5AB,6,7a,7b,8}_*.{png,pdf}.
Fig. 1 (pipeline schematic) and Fig. 5C–D (T2w and dominant-band surface
renderings) are not data plots and are not produced here.
"""
import pickle
import warnings

import numpy as np
import pandas as pd

from normative import analyses as A
from normative import config as C
from normative import data
from normative import figures as F
from normative import models as M

warnings.filterwarnings("ignore")


def fit_pooled(scans, keys, n_jobs=8):
    """One model per descriptor and sex spanning both stages (Appendix A.2)."""
    from concurrent.futures import ProcessPoolExecutor
    tasks = []
    for key in keys:
        for sex in C.SEXES:
            g = scans[(scans.sex == sex) & scans[key].notna()]
            tasks.append((key, sex, g["age"].to_numpy(), g[key].to_numpy()))
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        res = ex.map(_fit_pooled_one, tasks)
        return {(k, "pooled", s): m for k, s, m in res}


def _fit_pooled_one(t):
    key, sex, age, y = t
    return key, sex, M.fit_model(age, y, "pooled", mu_dfs=(4, 5, 6, 7))


def main():
    out = C.OUT_DIR
    scans = data.load_dhcp(verbose=False)
    norm = scans[scans["normative"]]
    models = pickle.load(open(out / "models.pkl", "rb"))
    ext = pd.read_csv(out / "harmonized_bcnatal.csv")
    pw = pd.read_csv(out / "paired_scores.csv")
    rs, rs_sum = A.rank_stability(pw)

    F.fig_volumes(models, norm, ext)
    F.fig_volumes_rel(models, norm, ext)
    F.fig_morphometry(models, norm, ext)
    F.fig_spectral(models, norm, ext)
    F.fig_longitudinal(rs, rs_sum, pw)

    vol_abs = ["vol_tbv", "vol_cgm", "vol_wm", "vol_csf", "vol_ventricles", "vol_cerebellum",
               "vol_dgm", "vol_brainstem"]
    vol_rel = ["rel_cgm", "rel_wm", "rel_csf", "rel_ventricles", "rel_cerebellum", "rel_dgm",
               "rel_brainstem"]
    # the pooled fit uses every dHCP scan with data, joined per subject in the plot
    pooled = fit_pooled(scans, vol_abs + vol_rel)
    pickle.dump(pooled, open(out / "models_pooled.pkl", "wb"))
    F.fig_pooled(pooled, scans, ext, vol_abs, "figure7a_volume_pooled")
    F.fig_pooled(pooled, scans, ext, vol_rel, "figure7b_volume_pooled_rel")

    abs_v = [k for k in C.VOLUME_KEYS if k.startswith("vol_")]
    rel_v = [k for k in C.VOLUME_KEYS if k.startswith("rel_")]
    F.fig_harmonization(models, ext, A.pct_outside(ext, abs_v), A.pct_outside(ext, rel_v))


if __name__ == "__main__":
    main()
