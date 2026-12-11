# Cortical Normative Modelling: fetal to neonatal

Code for *Normative trajectories and individual longitudinal change of
fetal-to-neonatal cortical development* (González López, Martí-Juan, Eixarch,
González Ballester, Camara; in preparation).

The pipeline fits sex-specific GAMLSS normative models to volumetric,
morphometric and spectral (SPANGY) cortical descriptors, with separate models
for the fetal and the neonatal scans of the developing Human Connectome
Project (dHCP). From these models it computes:

- age- and sex-referenced z-scores and centiles;
- the conditional change score (cSDS) between a subject's fetal and neonatal
  scans, which corrects the raw change for regression to the mean;
- ComBat harmonization of an external cohort to the dHCP reference, with the
  dHCP as the reference batch.

## Layout

```
normative/
  config.py        paths, cohort rules, descriptor registry, model search grid
  data.py          builds the dHCP and external cohorts (one row per scan)
  models.py        GAMLSS fitting (NO / SHASHo, B-spline age terms, BIC selection), z-scores, centiles
  analyses.py      calibration, sex differences, cross-sectional vs longitudinal, rank stability, cSDS, ComBat
  figures.py       manuscript figures
run_analyses.py    runs every analysis and writes tables to outputs/
make_figures.py    writes figures to outputs/figures/
score_new_data.py  z-scores and cSDS for new scans; exports centile tables
compare_to_paper.py  side-by-side check of outputs/summary.json against the numbers in the manuscript
run_slurm.sh       the full pipeline as a Slurm job
tests/             numerical checks on synthetic data (B-spline basis, GAMLSS parameters, ComBat)
```

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

`gamlss` is the Python port of R gamlss (PyPI `gamlss` 0.1.0). It has no
penalised smoothers such as `pb()`. Age therefore enters as a cubic B-spline,
and for each model BIC chooses the spline's degrees of freedom (3–5), the σ
term (constant, linear or a 3-df spline) and the family (NO or SHASHo).

## Data

**No data are distributed with this repository.** Put the input tables in
`data/`, or point the environment variable `NORMATIVE_DATA_DIR` to another
folder. The expected file names are in `normative/config.py`.

| Input | Source |
|---|---|
| dHCP fetal and neonatal volumes, thickness, sulcal depth, surface area | dHCP structural pipelines (third data release, via NDA) |
| dHCP fetal session ages (`fetal_sessions_release.csv`) | NDA `fmriresults01` metadata of the fetal release |
| dHCP neonatal sex, birth age, scan age (`participants.tsv`, session table) | dHCP release |
| SLAM / SPANGY descriptors (curvature, LGI, DPF, band power) | computed from the dHCP white-matter surfaces with SLAM |
| Longitudinal roster (`longitudnial_participants.csv`) | the dHCP subjects scanned both in utero and after birth |
| External cohort (`bcnatal_controls/`) | BCNatal; not public, available on reasonable request to the authors |

The scan age of each fetal session is taken from the release metadata, not
from the volume table. For subjects with two fetal sessions, the volume table
can pair the volumes of one session with the gestational age of the other.

## Running

```bash
.venv/bin/python run_analyses.py --jobs 16   # fits all models; --reuse keeps outputs/models.pkl
.venv/bin/python make_figures.py
.venv/bin/python compare_to_paper.py         # optional: writes outputs/paper_comparison.md
```

A full run fits about 500 GAMLSS models and takes 20–40 minutes on 16 cores.
On a cluster, use `sbatch -p <partition> run_slurm.sh`. Outputs go to
`outputs/`, or to the folder named by `NORMATIVE_OUT_DIR`.
`outputs/summary.json` collects every number quoted in the Results.

## Cohort rules

- Subjects born before 37 weeks GA are excluded.
- Fetal scans: up to 37.5 weeks GA, with known sex.
- Neonatal normative scans: the term-born subjects of the cross-sectional surface table.
- Longitudinal subjects: on the roster and retained at both stages.
- External controls: those whose cortical surface was reconstructed.

## Scoring new data

```bash
.venv/bin/python score_new_data.py new_scans.csv -o scored.csv
.venv/bin/python score_new_data.py --export-centiles centiles/
```

`new_scans.csv` has one row per scan, with the columns `subject_id`, `stage`
(`fetal` or `neonatal`), `sex`, `age` (weeks), and any descriptor named as in
`normative/config.py`. The script needs the fitted models in
`outputs/models.pkl`. Scans from another site or scanner should be harmonized
to the dHCP reference before their z-scores are interpreted (see
`normative.analyses.harmonize`).

## Note on neonatal age

Neonatal models are referenced to postmenstrual age (PMA). At a given PMA,
some descriptors also vary with the time elapsed since birth: in the dHCP
neonates, z-scores of mean and Gaussian curvature fall, and those of brain
volumes and DPF rise, the later after birth a baby is scanned. The
longitudinal dHCP subjects were scanned later after birth than the
cross-sectional cohort. `cross_vs_longitudinal` therefore reports the
neonatal level comparison both unadjusted and with postnatal age as a
covariate (`p_level_adj_pna`). When neonatal z-scores are used for cohorts
scanned at very different postnatal ages, consider the same adjustment.

## License

MIT; see `LICENSE`. If you use this code, please cite the article (see
`CITATION.cff`).
