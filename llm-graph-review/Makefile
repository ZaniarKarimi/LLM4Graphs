# Simple convenience targets
.PHONY: all env clean

all:
	@echo "Run notebooks in order (see README)."

env:
	conda env create -f environment.yml || echo "Environment may already exist."

clean:
	rm -rf data/interim/* data/processed/* figures/* tables/* releases/*


.PHONY: outlinez
outlinez:
	bash tools/run_outlinez.sh
