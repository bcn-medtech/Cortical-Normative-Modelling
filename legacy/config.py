"""
config.py — user-configurable paths and parameters for the dHCP normative pipeline.
Edit this file to adapt the pipeline to a new environment or dataset.
"""
from pathlib import Path

# ── Root directory (one level up from this file → dHCP_analysis/) ─────────────
BASE_DIR = Path(__file__).resolve().parent.parent

# ── Input data (relative paths) ───────────────────────────────────────────────
FET_VOL_CSV        = BASE_DIR / "data/dhcp/pipeline_all_measures_fet.csv"
NEO_VOL_CSV        = BASE_DIR / "data/dhcp/pipeline_all_measures_neo.csv"
FET_CORT_CSV       = BASE_DIR / "data/dhcp/all_data_dhcp_fet.csv"
NEO_CORT_CSV       = BASE_DIR / "data/dhcp/all_data_dhcp_neo.csv"
LONGITUDINAL_CSV   = BASE_DIR / "data/dhcp/longitudinal_data.csv"
EXT_FETAL_CSV      = BASE_DIR / "data/bcnatal/all_data_fet.csv"
EXT_NEO_CSV        = BASE_DIR / "data/bcnatal/all_data_neo.csv"
EXT_INFO_CSV       = BASE_DIR / "data/bcnatal/fetal_neo_participants.csv"
EXT_FETAL_VOL_CSV  = BASE_DIR / "data/bcnatal/pipeline_all_measures_fet.csv"
EXT_NEO_VOL_CSV    = BASE_DIR / "data/bcnatal/pipeline_all_measures_neo.csv"

# ── Output directory ──────────────────────────────────────────────────────────
OUTDIR_GAM = BASE_DIR / "normative_pipeline/gam"

# ── External cohort label ─────────────────────────────────────────────────────
EXT_CENTER_NAME = "bcnatal"

# ── Raw column names in source CSVs ───────────────────────────────────────────
FET_PARTICIPANT_COL = "subject_id"
NEO_PARTICIPANT_COL = "subject ID"
FET_COL_GA          = "gestational_weeks"
NEO_COL_GA          = " birth_ga"            # note leading space in source file

# ── Fetal age range and GA bins ───────────────────────────────────────────────
GEST_MIN       = 20.0
GEST_MAX       = 38.0
AGE_BIN_EDGES  = [20, 28, 32, 38]
AGE_BIN_LABELS = ["20–28", "28–32", "32–38"]

# ── Metric groups ─────────────────────────────────────────────────────────────
CORTICAL_SHAPE_METRICS = [
    "mean_curvature_mean",
    "gaussian_curvature_mean",
    "curvedness_index_mean",
    "folding_index_mean",
    "shape_index_mean",
    "LGI_mean",
    "dpf_mean",
]
MORPHOMETRY_METRICS = ["surface-area", "thickness"]
SPANGY_DOM_METRIC   = "spangy_dom_band_mean"
SPANGY_BANDS        = ["b4", "b5", "b6"]    # L/R cols averaged → {band}_power_meanLR

# Combined lists used by the pipeline
CORTICAL_METRICS = CORTICAL_SHAPE_METRICS + MORPHOMETRY_METRICS   # 9 metrics → 3×3 figure
# Spangy averaged metrics are built at runtime after band detection:
#   [SPANGY_DOM_METRIC] + [f"{b}_power_meanLR" for b in SPANGY_BANDS]

# ── GAM hyper-parameters ──────────────────────────────────────────────────────
N_SPLINES   = 12
MAX_ITER    = 300
EPS         = 1e-8
MIN_SAMPLES = 10     # minimum subjects per sex × stage group to fit a model

# ── Visualization palette (consistent across all figures) ─────────────────────
COL_FEMALE  = "#8700f9"    # purple  → female
COL_MALE    = "#00c4aa"    # teal    → male
MRK_FETAL   = "o"          # circle  → fetal
MRK_NEO     = "x"          # cross   → neonatal
LS_MEAN_FET = "-"          # solid   → fetal mean curve
LS_MEAN_NEO = "--"         # dashed  → neonatal mean curve
LS_CI       = (0, (2, 3))  # fine-dash → ±1.96σ CI bounds
