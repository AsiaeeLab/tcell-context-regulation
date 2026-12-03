#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export DATA_DIR="${DATA_DIR:-$(pwd)/data}"
export DATA_CACHE="${DATA_CACHE:-$DATA_DIR/cache}"
export RESULTS_DIR="${RESULTS_DIR:-$(pwd)/results}"
export TABLES_DIR="${TABLES_DIR:-$(pwd)/tables}"
export FIGURES_DIR="${FIGURES_DIR:-$(pwd)/figures}"
export DERIVED_DIR="${DERIVED_DIR:-$RESULTS_DIR/derived}"

echo "[1/5] Verifying / downloading public datasets in $DATA_DIR ..."
python3 scripts/00_download_data.py --data-dir "$DATA_DIR" --verify-only || python3 scripts/00_download_data.py --data-dir "$DATA_DIR"

echo "[2/5] Building binary caches ($DATA_CACHE) ..."
python3 scripts/01_preprocess.py

echo "[3/5] Running all six analytical pillars ..."
python3 scripts/02_analyze.py

echo "[4/5] Building supplementary tables S1-S4 and Figures 1-6 + S1-S4 ..."
python3 scripts/03_make_figures_tables.py

echo "[5/5] Knitting chained R Markdown walkthrough suite (01 -> 04 -> 00) ..."
for nb in \
  notebooks/01_data_loading_and_qc.Rmd \
  notebooks/02_interaction_census_and_module_specificity.Rmd \
  notebooks/03_replication_and_activation_state_decomposition.Rmd \
  notebooks/04_chromatin_tf_relay_and_effector_circuits.Rmd \
  notebooks/00_index.Rmd; do
  Rscript -e "rmarkdown::render('${nb}')"
done

echo "Running invariant verification tests ..."
pytest -v tests/test_audit_r1.py

echo "Pipeline finished cleanly."
