#!/bin/bash
# Full pipeline on a Slurm compute node.
#   sbatch -p <partition> run_slurm.sh            # fit models + analyses + figures
#   sbatch -p <partition> run_slurm.sh --reuse    # reuse outputs/models.pkl
#SBATCH --job-name=normative
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p outputs
.venv/bin/python run_analyses.py --jobs "${SLURM_CPUS_PER_TASK:-8}" "$@"
.venv/bin/python make_figures.py
