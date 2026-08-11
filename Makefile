# ==============================================================================
# MatRisk AI — Makefile
# ==============================================================================
# Requires: Python 3.11+, pip, docker (for docker target)
# Usage:    make <target>

PYTHON     := python
PIP        := pip
PYTEST     := pytest
STREAMLIT  := streamlit
DOCKER     := docker

.PHONY: all install lint test data train dashboard docker clean help

# Default target
all: install lint test train  ## Install, lint, test, and train

# ── Install ──────────────────────────────────────────────────────────────────
install:  ## Install all Python dependencies
	$(PIP) install -r requirements.txt

# ── Lint ─────────────────────────────────────────────────────────────────────
lint:  ## Run flake8 (errors only) + black check
	flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics \
	         --exclude=venv,.venv,__pycache__,.git
	flake8 . --count --exit-zero --max-line-length=110 --statistics \
	         --exclude=venv,.venv,__pycache__,.git
	black --check --diff --line-length=110 . \
	      --exclude="/(venv|\.venv|__pycache__|\.git)/"

# ── Test ─────────────────────────────────────────────────────────────────────
test:  ## Run pytest with coverage report (target ≥80%)
	$(PYTEST) tests/ -v --cov=. --cov-report=term-missing \
	          --cov-omit="venv/*,.venv/*,tests/*,dashboard/*"

test-fast:  ## Run only smoke tests (quick CI pre-check)
	$(PYTEST) tests/test_smoke.py tests/test_features.py tests/test_physics.py -v

# ── Data ─────────────────────────────────────────────────────────────────────
data:  ## Validate that all six datasets are present in matrisk_extracted/
	@echo "Checking datasets..."
	@test -f matrisk_extracted/DS1_material_properties_5500.csv \
	  && echo "✓ DS1 present" || echo "✗ DS1 MISSING"
	@test -f matrisk_extracted/DS2_commodity_prices_10yr.csv \
	  && echo "✓ DS2 present" || echo "✗ DS2 MISSING"
	@test -f matrisk_extracted/DS3_infrastructure_bridges_5000.csv \
	  && echo "✓ DS3 present" || echo "✗ DS3 MISSING"
	@test -f matrisk_extracted/DS4_crossdomain_features_daily.csv \
	  && echo "✓ DS4 present" || echo "✗ DS4 MISSING"
	@test -f matrisk_extracted/DS5_element_prices_monthly.csv \
	  && echo "✓ DS5 present" || echo "✗ DS5 MISSING"
	@test -f matrisk_extracted/DS6_historical_failures_2000.csv \
	  && echo "✓ DS6 present" || echo "✗ DS6 MISSING"

# ── Train ─────────────────────────────────────────────────────────────────────
train:  ## Run the full MatRisk AI pipeline (requires DS1-DS6 in matrisk_extracted/)
	$(PYTHON) matrisk_ai.py --all

train-materials:  ## Run material property pipeline only
	$(PYTHON) matrisk_ai.py --materials

train-commodity:  ## Run commodity signal engine + ablation study
	$(PYTHON) matrisk_ai.py --commodity

train-credit:  ## Run infrastructure credit risk model
	$(PYTHON) matrisk_ai.py --credit

train-insurance:  ## Run insurance catastrophe model
	$(PYTHON) matrisk_ai.py --insurance

train-esg:  ## Run ESG analytics module
	$(PYTHON) matrisk_ai.py --esg

train-gan:  ## Run GAN-lite inverse material designer
	$(PYTHON) matrisk_ai.py --gan

train-game:  ## Run MatRisk Lab campaign simulation
	$(PYTHON) matrisk_ai.py --game

# ── Dashboard ─────────────────────────────────────────────────────────────────
dashboard:  ## Launch Streamlit dashboard (http://localhost:8501)
	$(STREAMLIT) run dashboard/app.py \
	             --server.port=8501 --server.address=localhost

# ── Docker ────────────────────────────────────────────────────────────────────
docker-build:  ## Build both Docker images
	$(DOCKER) compose build

docker-up:  ## Start all Docker services
	$(DOCKER) compose up

docker-pipeline:  ## Run the pipeline container once then stop
	$(DOCKER) compose run --rm pipeline

docker-dashboard:  ## Start the dashboard container
	$(DOCKER) compose up dashboard

docker:  ## Build and run Docker compose stack (pipeline + dashboard)
	$(DOCKER) compose build && $(DOCKER) compose up

docker-down:  ## Stop and remove Docker containers
	$(DOCKER) compose down

# ── MLflow ───────────────────────────────────────────────────────────────────
mlflow-ui:  ## Launch MLflow tracking UI (http://localhost:5000)
	mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5000

# ── Syntax checks ─────────────────────────────────────────────────────────────
check-syntax:  ## Run Python syntax check on all .py files
	$(PYTHON) -m py_compile matrisk_ai.py
	$(PYTHON) -m py_compile dashboard/app.py
	@find src tests -name "*.py" -exec $(PYTHON) -m py_compile {} \;
	@echo "Syntax OK"

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:  ## Remove Python caches and test artefacts
	find . -type d -name __pycache__ -not -path "./.git/*" -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -not -path "./.git/*" -delete 2>/dev/null; true
	rm -rf .pytest_cache .coverage htmlcov coverage.xml

clean-outputs:  ## Remove generated output CSVs
	rm -f matrisk_outputs/*.csv

# ── Help ─────────────────────────────────────────────────────────────────────
help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
