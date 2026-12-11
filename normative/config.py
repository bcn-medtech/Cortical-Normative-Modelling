"""
Paths, cohort rules and the descriptor registry for the fetal-to-neonatal
normative modelling pipeline.

All data paths are relative to the repository's ``data/`` folder (git-ignored;
the data are not distributed with the code). Set the environment variables
``NORMATIVE_DATA_DIR`` / ``NORMATIVE_OUT_DIR`` to read or write elsewhere.
"""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("NORMATIVE_DATA_DIR", REPO_DIR / "data"))
OUT_DIR = Path(os.environ.get("NORMATIVE_OUT_DIR", REPO_DIR / "outputs"))

# ── Input files ────────────────────────────────────────────────────────────────
# dHCP fetal
FET_VOL_CSV = DATA_DIR / "dhcp_fet" / "DHCP_DATA_MASTER (1).csv"          # volumes + thickness/sulc/SA
FET_DEMO_CSV = DATA_DIR / "dhcp_fet" / "dhcp_quantitative_values.csv"     # sex_at_birth, GA
FET_SURF_CSV = DATA_DIR / "dhcp_fet" / "DHCP_data_cortical_markers_raw (1).csv"  # SLAM + SPANGY
#   NDA release metadata (fmriresults01): GA in days of every fetal session.
#   Used for the scan age, because the volume table can pair a subject's
#   volumes with the GA of their other fetal session.
FET_SESSIONS_CSV = DATA_DIR / "dhcp_fet" / "fetal_sessions_release.csv"
# dHCP neonatal
#   volumes + thickness/sulc/SA for every neonate (dHCP structural pipeline,
#   reports/pipeline_all_measures.csv)
NEO_VOL_CSV = DATA_DIR / "dhcp_neo" / "pipeline_all_measures_final.csv"
#   SLAM/SPANGY for the cross-sectional neonatal cohort; defines the 510 normative scans
NEO_SURF_CSV = DATA_DIR / "dhcp_neo" / "all_data_allneo.csv"
#   SLAM/SPANGY for the longitudinal subjects' neonatal sessions
NEO_LONG_SURF_CSV = DATA_DIR / "dhcp_neo" / "all_data_longitudinal_neo.csv"
NEO_SESSION_CSV = DATA_DIR / "dhcp_neo" / "all_seesion_info.csv"
NEO_PARTICIPANTS_TSV = DATA_DIR / "dhcp_neo" / "participants.tsv"          # sex, birth_age
LONGITUDINAL_CSV = DATA_DIR / "longitudnial_participants.csv"
# BCNatal healthy controls
BCN_INFO_CSV = DATA_DIR / "bcnatal_controls" / "fetal_neo_participants.csv"
BCN_FET_VOL_CSV = DATA_DIR / "bcnatal_controls" / "pipeline_all_measures_fetal.csv"
BCN_NEO_VOL_CSV = DATA_DIR / "bcnatal_controls" / "pipeline_all_measures_neo.csv"
BCN_FET_SURF_CSV = DATA_DIR / "bcnatal_controls" / "all_data_fet.csv"
BCN_NEO_SURF_CSV = DATA_DIR / "bcnatal_controls" / "all_data_neo.csv"

EXT_CENTER = "bcnatal"

# ── Cohort rules ───────────────────────────────────────────────────────────────
TERM_BIRTH_MIN = 37.0     # exclude subjects born before 37 weeks GA
FETAL_GA_MAX = 37.5       # fetal scans at or before 37.5 weeks (reproduces 212 surfaces)
TERM_EQUIVALENT = 37.0    # dashed vertical line in figures

STAGES = ("fetal", "neonatal")
SEXES = ("female", "male")

# ── Descriptor registry ────────────────────────────────────────────────────────
# key: internal column name used throughout the pipeline
# label: figure/table label; domain: grouping for rank-stability analyses
# core: counted among the 28 descriptors (relative band power is not)
_TISSUES = [
    ("cgm", "Cortical grey matter", "Cortical gray matter"),
    ("wm", "White matter", "White matter"),
    ("csf", "CSF", "CSF"),
    ("ventricles", "Ventricles", "Ventricles"),
    ("cerebellum", "Cerebellum", "Cerebellum"),
    ("dgm", "Deep grey matter", "Deep Gray Matter"),
    ("brainstem", "Brainstem", "Brainstem"),
]

DESCRIPTORS = []
DESCRIPTORS.append(dict(key="vol_tbv", label="Total brain volume", short="TBV",
                        domain="volume", subdomain="absolute", unit="mm³", core=True))
for k, lab, _ in _TISSUES:
    DESCRIPTORS.append(dict(key=f"vol_{k}", label=lab, short=lab, domain="volume",
                            subdomain="absolute", unit="mm³", core=True))
for k, lab, _ in _TISSUES:
    DESCRIPTORS.append(dict(key=f"rel_{k}", label=lab, short=lab, domain="volume",
                            subdomain="relative", unit="fraction of TBV", core=True))
for key, lab, short in [
    ("mean_curvature", "Mean curvature", "Mean curvature"),
    ("gaussian_curvature", "Gaussian curvature", "Gaussian curvature"),
    ("curvedness_index", "Curvedness index", "Curvedness index"),
    ("folding_index", "Folding index", "Folding index"),
    ("shape_index", "Shape index", "Shape index"),
    ("lgi", "Local gyrification index", "LGI"),
    ("sulc", "Sulcal depth", "Sulcal depth"),
    ("dpf", "Depth potential function", "DPF"),
    ("thickness", "Cortical thickness", "Thickness"),
    ("surface_area", "Surface area", "Surface area"),
]:
    DESCRIPTORS.append(dict(key=key, label=lab, short=short, domain="morphometric",
                            subdomain="morphometric", unit="", core=True))
for b, lab in [("b4", "primary"), ("b5", "secondary"), ("b6", "tertiary")]:
    DESCRIPTORS.append(dict(key=f"{b}_power", label=f"{b.upper()} power", short=b.upper(),
                            domain="spectral", subdomain="absolute", unit="a.u.", core=True))
for b in ("b4", "b5", "b6"):
    DESCRIPTORS.append(dict(key=f"{b}_rel", label=f"{b.upper()} relative power",
                            short=f"{b.upper()} share", domain="spectral_rel",
                            subdomain="relative", unit="share of total", core=False))

DESC = {d["key"]: d for d in DESCRIPTORS}
CORE_KEYS = [d["key"] for d in DESCRIPTORS if d["core"]]
ALL_KEYS = [d["key"] for d in DESCRIPTORS]
VOLUME_KEYS = [d["key"] for d in DESCRIPTORS if d["domain"] == "volume"]
SURFACE_KEYS = [d["key"] for d in DESCRIPTORS if d["domain"] != "volume"]
# Descriptors of the longitudinal analyses (Fig. 6A): absolute volumes,
# morphometry and absolute band power (relative volumes excluded)
LONGITUDINAL_KEYS = [k for k in CORE_KEYS if not k.startswith("rel_")]

# Tissue label in the dHCP pipeline_all_measures CSVs
TISSUE_SRC = {k: src for k, _, src in _TISSUES}

# Morphometric descriptors computed with SLAM: column stem in the surface CSVs
SLAM_STEMS = {
    "mean_curvature": "mean_curvature_mean",
    "gaussian_curvature": "gaussian_curvature_mean",
    "curvedness_index": "curvedness_index_mean",
    "folding_index": "folding_index_mean",
    "shape_index": "shape_index_mean",
    "lgi": "LGI_mean",
    "dpf": "dpf_mean",
}
# Morphometric descriptors taken from the dHCP structural pipeline outputs
PIPELINE_SURF = {"sulc": "sulc", "thickness": "thickness", "surface_area": "surface-area"}

# ── GAMLSS model search ───────────────────────────────────────────────────────
# Candidate specifications, selected per model by BIC (SBC).
MU_DF = (3, 4, 5)                      # B-spline df for the location
SIGMA_TERMS = ("1", "age", "bs(age, df=3)")
FAMILIES = ("NO", "SHASHo")            # normal and sinh-arcsinh (skew/kurtosis)
MIN_N_MODEL = 15                       # minimum scans to fit a model

# ── Harmonization ──────────────────────────────────────────────────────────────
COMBAT_EB = False                      # no empirical-Bayes pooling (see Appendix A.4)

# ── Figure style ───────────────────────────────────────────────────────────────
COL_FEMALE = "#8700f9"
COL_MALE = "#00c4aa"
COL_BANDS = {"b4": "#1f77b4", "b5": "#ff7f0e", "b6": "#2ca02c"}
MRK_FETAL, MRK_NEO, MRK_EXT = "o", "x", "D"
