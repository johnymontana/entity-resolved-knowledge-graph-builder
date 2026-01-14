# Makefile for Entity-Resolved Knowledge Graph Builder
# ==============================================================================

.PHONY: help install install-dev test test-unit test-integration test-all \
        lint format typecheck check benchmark examples example-news \
        example-scientific example-business example-entertainment \
        clean clean-cache clean-pyc neo4j-clear

# Default target
.DEFAULT_GOAL := help

# Python and package manager
PYTHON := python
UV := uv
PYTEST := $(PYTHON) -m pytest
VENV := .venv
ACTIVATE := source $(VENV)/bin/activate

# Colors for terminal output
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[0;33m
RED := \033[0;31m
NC := \033[0m  # No Color

# ==============================================================================
# Help
# ==============================================================================

help:  ## Show this help message
	@echo "$(BLUE)Entity-Resolved Knowledge Graph Builder$(NC)"
	@echo "=========================================="
	@echo ""
	@echo "$(GREEN)Available targets:$(NC)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  $(YELLOW)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""

# ==============================================================================
# Installation
# ==============================================================================

install:  ## Install package dependencies
	$(UV) venv
	$(UV) pip install -e .

install-dev:  ## Install package with development dependencies
	$(UV) venv
	$(UV) pip install -e ".[dev]"

# ==============================================================================
# Testing
# ==============================================================================

test: test-unit  ## Run unit tests (alias for test-unit)

test-unit:  ## Run unit tests only
	$(ACTIVATE) && $(PYTEST) tests/unit/ -v

test-integration:  ## Run integration tests (requires Neo4j)
	$(ACTIVATE) && $(PYTEST) tests/integration/ -v

test-edge:  ## Run edge case tests
	$(ACTIVATE) && $(PYTEST) tests/edge_cases/ -v

test-all:  ## Run all tests
	$(ACTIVATE) && $(PYTEST) tests/ -v

test-coverage:  ## Run tests with coverage report
	$(ACTIVATE) && $(PYTEST) tests/ -v --cov=src/erkg --cov-report=term-missing --cov-report=html

# ==============================================================================
# Code Quality
# ==============================================================================

lint:  ## Run linter (ruff)
	$(ACTIVATE) && ruff check src/ tests/ examples/

lint-fix:  ## Run linter and fix issues
	$(ACTIVATE) && ruff check --fix src/ tests/ examples/

format:  ## Format code (ruff format)
	$(ACTIVATE) && ruff format src/ tests/ examples/

format-check:  ## Check code formatting without changes
	$(ACTIVATE) && ruff format --check src/ tests/ examples/

typecheck:  ## Run type checker (mypy)
	$(ACTIVATE) && mypy src/erkg/

check: lint-fix format typecheck  ## Run all code quality checks

# ==============================================================================
# Benchmarks
# ==============================================================================

benchmark:  ## Run benchmarks
	$(ACTIVATE) && $(PYTHON) benchmarks/run_benchmarks.py --output-dir benchmark_results

# ==============================================================================
# Examples
# ==============================================================================

examples:  ## Run all examples and save to Neo4j
	$(ACTIVATE) && $(PYTHON) examples/run_all_examples.py --write-to-graph

examples-dry:  ## Run all examples without saving to Neo4j
	$(ACTIVATE) && $(PYTHON) examples/run_all_examples.py

example-news:  ## Run news articles example and save to Neo4j
	$(ACTIVATE) && $(PYTHON) -m examples.news_articles.news_pipeline --write-to-graph

example-news-dry:  ## Run news articles example (dry run)
	$(ACTIVATE) && $(PYTHON) -m examples.news_articles.news_pipeline

example-news-demo:  ## Run news articles demo (no GLiNER2 required)
	$(ACTIVATE) && $(PYTHON) -m examples.news_articles.news_pipeline --demo

example-scientific:  ## Run scientific papers example and save to Neo4j
	$(ACTIVATE) && $(PYTHON) -m examples.scientific_papers.papers_pipeline --write-to-graph

example-scientific-dry:  ## Run scientific papers example (dry run)
	$(ACTIVATE) && $(PYTHON) -m examples.scientific_papers.papers_pipeline

example-business:  ## Run business documents example and save to Neo4j
	$(ACTIVATE) && $(PYTHON) -m examples.business_documents.business_pipeline --write-to-graph

example-business-dry:  ## Run business documents example (dry run)
	$(ACTIVATE) && $(PYTHON) -m examples.business_documents.business_pipeline

example-entertainment:  ## Run entertainment example and save to Neo4j
	$(ACTIVATE) && $(PYTHON) -m examples.entertainment.entertainment_pipeline --write-to-graph

example-entertainment-dry:  ## Run entertainment example (dry run)
	$(ACTIVATE) && $(PYTHON) -m examples.entertainment.entertainment_pipeline

# ==============================================================================
# Neo4j
# ==============================================================================

neo4j-clear:  ## Clear all data from Neo4j (DESTRUCTIVE!)
	@echo "$(RED)WARNING: This will delete all nodes and relationships!$(NC)"
	@read -p "Are you sure? [y/N] " confirm && [ "$$confirm" = "y" ] || exit 1
	$(ACTIVATE) && $(PYTHON) -c "from erkg.config import Neo4jConfig; from erkg.graph.client import Neo4jClient; from erkg.graph.writer import KnowledgeGraphWriter; c = Neo4jClient(Neo4jConfig()); w = KnowledgeGraphWriter(c); w.clear_graph(); c.close(); print('Graph cleared.')"

neo4j-stats:  ## Show Neo4j graph statistics
	$(ACTIVATE) && $(PYTHON) -c "from erkg.config import Neo4jConfig; from erkg.graph.client import Neo4jClient; from erkg.graph.reader import KnowledgeGraphReader; c = Neo4jClient(Neo4jConfig()); r = KnowledgeGraphReader(c); stats = r.get_graph_stats(); c.close(); print('Entity count:', stats['entity_count']); print('Relation count:', stats['relation_count']); print('Entity types:', stats['entity_types']); print('Relation types:', stats['relation_types'])"

neo4j-test:  ## Test Neo4j connection
	$(ACTIVATE) && $(PYTHON) -c "from erkg.config import Neo4jConfig; from erkg.graph.client import Neo4jClient; c = Neo4jClient(Neo4jConfig()); print('Connected:', c.verify_connectivity()); c.close()"

# ==============================================================================
# Cleanup
# ==============================================================================

clean: clean-cache clean-pyc  ## Clean all generated files

clean-cache:  ## Clean cache directories
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf benchmark_results/
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true

clean-pyc:  ## Clean Python compiled files
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type f -name "*~" -delete 2>/dev/null || true

# ==============================================================================
# Development
# ==============================================================================

dev-setup: install-dev  ## Set up development environment
	@echo "$(GREEN)Development environment ready!$(NC)"
	@echo "Run 'source .venv/bin/activate' to activate the virtual environment"

repl:  ## Start Python REPL with project loaded
	$(ACTIVATE) && $(PYTHON) -c "from erkg.config import ERKGConfig; print('ERKG loaded. Config:', ERKGConfig())" && $(PYTHON)
