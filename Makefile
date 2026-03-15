# Makefile for Healthcare Data De-Identification Engine

.PHONY: help install install-dev install-gpu test test-cov lint format clean build docker docker-build docker-run docs run-api run-ui

# Default target
help:
	@echo "Healthcare Data De-Identification Engine - Available Commands:"
	@echo ""
	@echo "Setup and Installation:"
	@echo "  install      - Install production dependencies"
	@echo "  install-dev  - Install development dependencies"
	@echo "  install-gpu  - Install GPU-enabled dependencies"
	@echo ""
	@echo "Development:"
	@echo "  test         - Run tests"
	@echo "  test-cov     - Run tests with coverage"
	@echo "  lint         - Run linting"
	@echo "  format       - Format code"
	@echo ""
	@echo "Running the Application:"
	@echo "  run-api      - Run FastAPI server"
	@echo "  run-ui       - Run Streamlit interface"
	@echo "  run-all      - Run both API and UI"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build - Build Docker image"
	@echo "  docker-run   - Run Docker container"
	@echo "  docker-compose - Run with docker-compose"
	@echo ""
	@echo "Utilities:"
	@echo "  clean        - Clean up temporary files"
	@echo "  build        - Build package"
	@echo "  docs         - Generate documentation"

# Installation
install:
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm
	python -m spacy download en_core_sci_sm

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"
	python -m spacy download en_core_web_sm
	python -m spacy download en_core_sci_sm

install-gpu:
	pip install -r requirements.txt
	pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
	pip install -e ".[gpu]"
	python -m spacy download en_core_web_sm
	python -m spacy download en_core_sci_sm

# Development
test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=src --cov-report=html --cov-report=term

lint:
	flake8 src/ tests/ main.py app.py
	mypy src/ --ignore-missing-imports

format:
	black src/ tests/ main.py app.py
	isort src/ tests/ main.py app.py

# Running the application
run-api:
	uvicorn main:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	streamlit run app.py --server.port 8501 --server.address 0.0.0.0

run-all:
	@echo "Starting API server on port 8000..."
	@echo "Starting UI on port 8501..."
	@make -j2 run-api & make run-ui

# Docker
docker-build:
	docker build -t healthcare-deidentification .

docker-run:
	docker run -p 8000:8000 -p 8501:8501 -v $(PWD)/outputs:/app/outputs healthcare-deidentification

docker-compose:
	docker-compose up -d

docker-compose-down:
	docker-compose down

# Utilities
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/ .coverage htmlcov/ .pytest_cache/

build:
	python setup.py sdist bdist_wheel

docs:
	@echo "Documentation available at: http://localhost:8000/docs"
	@echo "Or run 'make run-api' and visit the docs URL"

# Setup directories
setup-dirs:
	mkdir -p outputs logs data

# Download models (run after installation)
download-models:
	python -c "import spacy; spacy.cli.download('en_core_web_sm')"
	python -c "import spacy; spacy.cli.download('en_core_sci_sm')"

# Quick start (install and setup)
quick-start:
	make setup-dirs
	make install
	make download-models
	@echo ""
	@echo "Quick start complete!"
	@echo "Run 'make run-api' to start the API server"
	@echo "Run 'make run-ui' to start the web interface"

# Production setup
setup-prod:
	make setup-dirs
	cp .env.example .env
	@echo "Please edit .env file with your configuration"
	@echo "Then run: make install"

# Development setup
setup-dev:
	make setup-dirs
	cp .env.example .env
	make install-dev
	@echo "Development environment ready!"

# CI/CD helpers
ci-test:
	make lint
	make test-cov

ci-build:
	make clean
	make build

# Database setup (if using PostgreSQL)
setup-db:
	@echo "Setting up PostgreSQL database..."
	docker-compose up -d postgres
	sleep 5
	@echo "Database ready!"

# Backup and restore
backup-data:
	@echo "Backing up data..."
	tar -czf backup-$(shell date +%Y%m%d).tar.gz outputs/ logs/ data/

restore-data:
	@echo "Usage: make restore-data BACKUP=backup-YYYYMMDD.tar.gz"
	@if [ -n "$(BACKUP)" ]; then \
		tar -xzf $(BACKUP); \
	else \
		echo "Please specify BACKUP parameter"; \
	fi

# Performance testing
perf-test:
	python -m pytest tests/test_pipeline.py::TestPerformance -v

# Security scanning
security-scan:
	safety check
	bandit -r src/

# Health check
health-check:
	curl -f http://localhost:8000/health || echo "API not running"

# Logs
logs-api:
	tail -f logs/deidentification.log

logs-docker:
	docker-compose logs -f
