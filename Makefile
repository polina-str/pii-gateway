#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = pii-gateway
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = .venv/bin/python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e .

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format



## Run tests
.PHONY: test
test:
	python -m pytest tests




#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) pii_gateway/dataset.py


## Train baseline NER model (quick test, ~15 seconds on CPU)
.PHONY: train
train: requirements
	$(PYTHON_INTERPRETER) pii_gateway/modeling/train.py --max-samples 300 --epochs 1


## Train full baseline NER model (for report, ~5-10 minutes on CPU)
.PHONY: train-full
train-full: requirements
	$(PYTHON_INTERPRETER) pii_gateway/modeling/train.py --max-samples 3000 --epochs 3 --batch-size 16

## Generate synthetic PII data for Evidently AI
.PHONY: synthetic
synthetic: requirements
	$(PYTHON_INTERPRETER) scripts/generate_synthetic_pii.py



#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
