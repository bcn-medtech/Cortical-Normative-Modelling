# dHCP Normative Growth Curves

Sex-stratified normative growth curve pipeline for fetal and neonatal brain development metrics (dHCP dataset), with projection of external cohorts (BCNatal).

## Structure

```
normative_pipeline/
├── config.py            # All paths and parameters — edit this for a new environment
├── gam_pipeline.py      # Core pipeline: data loading, GAM fitting, projection, figures
├── normative_curves.ipynb  # Thin notebook wrapper — just imports + function calls
└── README.md
```

## Dependencies

```
numpy pandas matplotlib scipy scikit-learn pygam neuroCombat
```

Install with:
```bash
pip install numpy pandas matplotlib scipy scikit-learn pygam neuroCombat
```

## Quick start

1. Edit `config.py` to point `BASE_DIR` at your data folder (or place this folder inside your project root — paths are already relative).
2. Open `normative_curves.ipynb` and run cells top to bottom.

## Pipeline steps

| Cell | Function | Output |
|------|----------|--------|
| 1 | `load_and_prepare_data(cfg)` | `df_fetal`, `df_neo`, `gam_data`, averaged band-power columns |
| 2 | `fit_normative_models(...)` | `stage_models`, `z_long` |
| 3 | `project_external_data(...)` | `ext_df`, `external_z_long` |
| 4 | `make_cortical_figure(...)` | `gam/figure_cortical_normative.png` |
| 4 | `make_spangy_figure(...)` | `gam/figure_spangy_normative.png` |
| 5 | `plot_normative_single(METRIC, ...)` | `gam/normative_{metric}.png` |
| 7 | ComBat (optional) | `gam/combat_adjusted_zscores.csv` |

## Key design choices

- **Sex-stratified models**: 4 independent GAMs per metric (fetal×female, fetal×male, neonatal×female, neonatal×male). Sex is handled by stratification, not as a covariate.
- **CI bands**: ±1.96σ where σ is the MAD-scaled residual SD — the same σ used to compute z-scores, so bands and z-scores are consistent.
- **Band-power averaging**: L/R hemisphere columns (e.g. `b4_power_R`, `b4_power_L`) are averaged to `b4_power_meanLR` before GAM fitting. This reduces 6 columns to 3 and avoids treating hemispheres as independent observations.
- **Relative paths**: all data paths in `config.py` are relative to `BASE_DIR = Path(__file__).parent.parent`, so the repo works on any machine without edits — only the absolute location of the root folder changes.
