PYTHON ?= python3
VENV ?= .venv
PYTHON_BIN := $(VENV)/bin/python
PIP := $(PYTHON_BIN) -m pip

.PHONY: help verify-result smoke test setup clean-reproduction

help:
	@echo "make verify-result  Verify 3,600 published outcomes and rebuild results"
	@echo "make smoke          Train two tiny policies and run closed-loop trials"
	@echo "make test           Run the complete headless test suite"
	@echo "make setup          Create the virtual environment and install dependencies"

$(PYTHON_BIN):
	$(PYTHON) -m venv $(VENV)

setup: $(PYTHON_BIN)
	$(PIP) install -r requirements-dev.txt

verify-result: $(PYTHON_BIN)
	@$(PYTHON_BIN) -c "import numpy" 2>/dev/null || $(PIP) install -r requirements-verify.txt
	PYTHONPATH=src $(PYTHON_BIN) scripts/verify_public_result.py

smoke: setup
	PYTHONPATH=src $(PYTHON_BIN) scripts/run_state_bc_efficiency_curve.py \
		--mode smoke --output-dir outputs/reproduction_smoke --budgets 6 \
		--ladders L0 --seeds 0 --action-spaces joint_delta ee_tool_delta \
		--epochs 2 --eval-limit 3 --resume

test: setup
	PYTHONPATH=src $(PYTHON_BIN) -m pytest

clean-reproduction:
	@echo "Generated files are under outputs/public_result_verification and outputs/reproduction_smoke."
	@echo "Remove them manually if you no longer need them."
