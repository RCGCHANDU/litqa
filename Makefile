.PHONY: setup setup-dev test status clean help

PYTHON := python3
VENV := venv
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
CLI := $(VENV)/bin/python cli.py

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

setup: $(VENV)/bin/activate ## Install runtime dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "\n✅ Setup complete. Activate with: source $(VENV)/bin/activate"

setup-dev: $(VENV)/bin/activate ## Install runtime + dev dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-dev.txt
	@echo "\n✅ Dev setup complete. Activate with: source $(VENV)/bin/activate"

setup-cuda: setup ## Reinstall llama-cpp-python with CUDA support
	CMAKE_ARGS="-DGGML_CUDA=on" $(PIP) install llama-cpp-python --force-reinstall --no-cache-dir
	@echo "\n✅ CUDA-enabled llama-cpp-python installed."

$(VENV)/bin/activate:
	$(PYTHON) -m venv $(VENV)

test: ## Run the test suite
	$(PYTEST) tests/ -v

status: ## Show system diagnostics
	$(CLI) status

clean: ## Remove caches and bytecode
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
	@echo "✅ Cleaned."
