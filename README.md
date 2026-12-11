# dHCP Normative Growth Curves

Sex-stratified GAMLSS normative models of fetal and neonatal cortical development (dHCP), with longitudinal change scores (cSDS) and projection of external cohorts (BCNatal).

Code for *Normative trajectories and individual longitudinal change of fetal-to-neonatal cortical development* (González López et al., in preparation).

## Structure

```
normative/
├── config.py      # Paths, cohort rules, descriptor list, model grid
├── data.py        # Loads the dHCP and BCNatal cohorts
├── models.py      # GAMLSS fitting, z-scores, centiles
├── analyses.py    # Statistics of the manuscript
└── figures.py     # Manuscript figures
run_analyses.py    # Runs all analyses → outputs/
make_figures.py    # Figures → outputs/figures/
score_new_data.py  # z-scores and cSDS for new subjects
normative_curves.ipynb  # Notebook wrapper: run the pipeline and plot descriptors
tests/             # Checks on synthetic data
```

## Dependencies

```bash
pip install -r requirements.txt
```

## Quick start

1. Put the input CSVs in `data/` (file names in `config.py`). No data are included in this repository; dHCP data are available through NDA.
2. Open `normative_curves.ipynb` and run the cells top to bottom, or from the terminal:
   ```bash
   python run_analyses.py --jobs 16
   python make_figures.py
   ```

## Pipeline steps

| Step | Function | Output |
|------|----------|--------|
| 1 | `data.load_dhcp()`, `data.load_bcnatal()` | one row per scan |
| 2 | `models.fit_models(...)` | `models.pkl`, `model_specs.csv` |
| 3 | `analyses.calibration(...)` | `calibration.csv` |
| 4 | `analyses.sex_differences(...)` | `sex_differences.csv`, `table2.tex` |
| 5 | `analyses.cross_vs_longitudinal(...)` | `cross_vs_longitudinal.csv` |
| 6 | `analyses.rank_stability(...)`, `analyses.conditional_change(...)` | `rank_stability.csv`, `csds_per_descriptor.csv` |
| 7 | `analyses.harmonize(...)` (ComBat) | `harmonized_bcnatal.csv` |

All quoted numbers are collected in `outputs/summary.json`.

## Key design choices

- **Sex- and stage-stratified models**: 4 GAMLSS per descriptor (fetal×female, fetal×male, neonatal×female, neonatal×male).
- **Model selection**: age as a cubic B-spline (3–5 df); σ constant, linear or spline; NO or SHASHo family; chosen by BIC.
- **Fetal age**: taken per session from the release metadata, not from the volume table.
- **cSDS**: neonatal z-score relative to the value predicted from the fetal z-score, which removes regression to the mean.
- **Harmonization**: ComBat with the dHCP as reference batch, separately for fetal and neonatal scans.
- **Postnatal age**: neonatal z-scores are referenced to PMA, but some descriptors also change with time since birth; `cross_vs_longitudinal` reports the comparison with and without adjusting for it.

## License

MIT. Please cite the article if you use this code (see `CITATION.cff`).
