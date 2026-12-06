DATA_DIR ?= $(CURDIR)/data
DATA_CACHE ?= $(DATA_DIR)/cache
RESULTS_DIR ?= $(CURDIR)/results
TABLES_DIR ?= $(CURDIR)/tables
FIGURES_DIR ?= $(CURDIR)/figures
DERIVED_DIR ?= $(RESULTS_DIR)/derived

export DATA_DIR DATA_CACHE RESULTS_DIR TABLES_DIR FIGURES_DIR DERIVED_DIR
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS := 1

.PHONY: all download verify preprocess analyze figures eda test clean

all: preprocess analyze figures eda

download:
	python3 scripts/00_download_data.py --data-dir "$(DATA_DIR)"

verify:
	python3 scripts/00_download_data.py --data-dir "$(DATA_DIR)" --verify-only

preprocess:
	python3 scripts/01_preprocess.py

analyze:
	python3 scripts/02_analyze.py

figures:
	python3 scripts/03_make_figures_tables.py

eda:
	Rscript -e "rmarkdown::render('notebooks/01_data_loading_and_qc.Rmd', output_file='01_data_loading_and_qc.html')"
	Rscript -e "rmarkdown::render('notebooks/02_interaction_census_and_module_specificity.Rmd', output_file='02_interaction_census_and_module_specificity.html')"
	Rscript -e "rmarkdown::render('notebooks/03_replication_and_activation_state_decomposition.Rmd', output_file='03_replication_and_activation_state_decomposition.html')"
	Rscript -e "rmarkdown::render('notebooks/04_chromatin_tf_relay_and_effector_circuits.Rmd', output_file='04_chromatin_tf_relay_and_effector_circuits.html')"
	Rscript -e "rmarkdown::render('notebooks/00_index.Rmd', output_file='00_index.html')"

test:
	pytest -v tests/test_audit_r1.py

clean:
	rm -rf results tables figures __pycache__ .pytest_cache */__pycache__
