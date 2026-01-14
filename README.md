# Entity-Resolved Knowledge Graph Builder (ERKG)

A Python library for building entity-resolved knowledge graphs using **GLiNER2** for entity and relationship extraction with **Neo4j** for graph storage.

## Features

- **Entity Extraction**: Extract named entities from text using GLiNER2's zero-shot capabilities
- **Relationship Extraction**: Identify relationships between entities
- **Entity Resolution**: Deduplicate entities using multiple strategies:
  - Exact string matching
  - Fuzzy string matching (RapidFuzz)
  - Semantic embedding similarity (sentence-transformers)
  - Composite resolution combining all strategies
- **Knowledge Graph Storage**: Persist entities and relationships to Neo4j
- **Pre-built Domain Schemas**: Ready-to-use schemas for news, scientific, business, entertainment, medical, and legal domains
- **Evaluation Metrics**: NER and entity resolution quality metrics

## Installation

```bash
pip install erkg
```

Or install from source with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/johnymontana/entity-resolved-knowledge-graph-builder
cd entity-resolved-knowledge-graph-builder
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Or use Make:

```bash
make install-dev
```

### Dependencies

Core dependencies:
- `gliner2` - Entity and relation extraction
- `neo4j` - Graph database driver
- `pydantic` - Configuration management
- `rapidfuzz` - Fuzzy string matching
- `sentence-transformers` - Semantic embeddings
- `nervaluate` - NER evaluation metrics

## Quick Start

```python
from erkg import ERKGConfig, KnowledgeGraphPipeline

# Create configuration
config = ERKGConfig()

# Use the pipeline
with KnowledgeGraphPipeline(config) as pipeline:
    # Set domain schema
    pipeline.set_schema("news")
    
    # Process text
    result = pipeline.process_text("""
        Apple CEO Tim Cook announced the iPhone 15 at the company's
        headquarters in Cupertino, California.
    """, write_to_graph=False)
    
    # Access results
    print(f"Entities extracted: {result.entities_extracted}")
    print(f"Entities after resolution: {result.entities_resolved}")
    
    for entity in result.resolved_entities:
        print(f"  - {entity.canonical_name} ({entity.entity_type})")
```

## Domain Schemas

Pre-built schemas are available for common domains:

| Domain | Entity Types | Use Case |
|--------|--------------|----------|
| `news` | person, organization, location, event, date | News articles |
| `scientific` | author, institution, method, dataset, metric | Research papers |
| `business` | company, person, product, industry | Business documents |
| `entertainment` | actor, director, film, award, studio | Movie/TV content |
| `medical` | disease, drug, symptom, procedure | Healthcare text |
| `legal` | case, person, organization, law, court | Legal documents |

```python
from erkg.extraction.schemas import NEWS_SCHEMA, get_schema

# Use pre-built schema
pipeline.set_schema("news")

# Or access directly
schema = get_schema("scientific")
print(schema.entity_types)
```

## Entity Resolution

Multiple resolution strategies can be combined:

```python
from erkg.resolution import (
    ExactMatchResolver,
    FuzzyMatchResolver,
    SemanticMatchResolver,
    CompositeResolver,
)

# Exact matching (case-insensitive by default)
exact = ExactMatchResolver()

# Fuzzy matching with customizable threshold
fuzzy = FuzzyMatchResolver(threshold=0.85)

# Semantic similarity using embeddings
semantic = SemanticMatchResolver(threshold=0.8)

# Combine all strategies
composite = CompositeResolver()

# Resolve entities
resolved = composite.resolve(extracted_entities)
```

## Neo4j Integration

```python
from erkg.graph import Neo4jClient, KnowledgeGraphWriter, KnowledgeGraphReader

# Connect to Neo4j
client = Neo4jClient(config.neo4j)

# Write entities and relationships
writer = KnowledgeGraphWriter(client)
writer.create_indexes()
writer.write_entities(resolved_entities)
writer.write_relations(relations, entity_name_map)

# Query the graph
reader = KnowledgeGraphReader(client)
entity = reader.get_entity("Tim Cook")
relations = reader.get_entity_relations("Apple")
stats = reader.get_graph_stats()
```

## Evaluation

### NER Metrics

```python
from erkg.evaluation import NERMetricsCalculator, SimpleNERMetrics

# Using nervaluate (if installed)
calculator = NERMetricsCalculator(["person", "organization", "location"])
metrics = calculator.calculate(ground_truth, predictions)
print(f"F1 (strict): {metrics.strict_f1:.3f}")

# Simple metrics (no dependencies)
metrics = SimpleNERMetrics.calculate(true_entities, pred_entities)
print(f"F1: {metrics['f1']:.3f}")
```

### Entity Resolution Metrics

```python
from erkg.evaluation import ResolutionMetricsCalculator

calculator = ResolutionMetricsCalculator()
metrics = calculator.calculate(resolved_entities, ground_truth_clusters)

print(f"Precision: {metrics.precision:.3f}")
print(f"Recall: {metrics.recall:.3f}")
print(f"F1: {metrics.f1:.3f}")
print(f"Cluster Purity: {metrics.cluster_purity:.3f}")
```

## Examples

Run the included examples:

```bash
# News articles
python -m examples.news_articles.news_pipeline

# Scientific papers
python -m examples.scientific_papers.papers_pipeline

# Business documents
python -m examples.business_documents.business_pipeline

# Entertainment
python -m examples.entertainment.entertainment_pipeline

# Run all examples
python examples/run_all_examples.py

# Run all examples and save to Neo4j
make examples
```

## Configuration

Configuration via environment variables or `.env` file:

```bash
# Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j

# GLiNER2
GLINER2_MODEL=fastino/gliner2-base-v1
GLINER2_USE_API=false

# Resolution
RESOLUTION_STRATEGY=composite
RESOLUTION_FUZZY_THRESHOLD=0.85
RESOLUTION_SEMANTIC_THRESHOLD=0.8
```

## Makefile Targets

The project includes a Makefile with common commands:

### Installation

| Target | Description |
|--------|-------------|
| `make install` | Install package dependencies |
| `make install-dev` | Install with development dependencies |
| `make dev-setup` | Set up development environment |

### Testing

| Target | Description |
|--------|-------------|
| `make test` | Run unit tests |
| `make test-unit` | Run unit tests only |
| `make test-integration` | Run integration tests (requires Neo4j) |
| `make test-edge` | Run edge case tests |
| `make test-all` | Run all tests |
| `make test-coverage` | Run tests with coverage report |

### Code Quality

| Target | Description |
|--------|-------------|
| `make lint` | Run linter (ruff) |
| `make lint-fix` | Run linter and fix issues |
| `make format` | Format code (ruff format) |
| `make typecheck` | Run type checker (mypy) |
| `make check` | Run all code quality checks |

### Examples & Benchmarks

| Target | Description |
|--------|-------------|
| `make examples` | Run all examples and save to Neo4j |
| `make examples-dry` | Run all examples without saving to Neo4j |
| `make example-news` | Run news articles example (saves to Neo4j) |
| `make example-scientific` | Run scientific papers example (saves to Neo4j) |
| `make example-business` | Run business documents example (saves to Neo4j) |
| `make example-entertainment` | Run entertainment example (saves to Neo4j) |
| `make benchmark` | Run benchmarks |

### Neo4j

| Target | Description |
|--------|-------------|
| `make neo4j-test` | Test Neo4j connection |
| `make neo4j-stats` | Show graph statistics |
| `make neo4j-clear` | Clear all data from Neo4j (with confirmation) |

### Cleanup

| Target | Description |
|--------|-------------|
| `make clean` | Clean all generated files |
| `make clean-cache` | Clean cache directories |
| `make clean-pyc` | Clean Python compiled files |

## Testing

```bash
# Using Make
make test              # Unit tests
make test-integration  # Integration tests (requires Neo4j)
make test-all          # All tests
make test-coverage     # With coverage report

# Using pytest directly
pytest tests/unit/
pytest tests/integration/
pytest tests/edge_cases/
```

## Benchmarks

```bash
make benchmark
# Or directly:
python benchmarks/run_benchmarks.py
```

## Project Structure

```
entity-resolved-knowledge-graph-builder/
├── src/erkg/
│   ├── config.py              # Configuration management
│   ├── extraction/            # GLiNER2 wrapper, schemas, models
│   ├── resolution/            # Entity resolution strategies
│   ├── graph/                 # Neo4j client, writer, reader
│   ├── pipeline/              # End-to-end processing
│   └── evaluation/            # Metrics and benchmarks
├── examples/                  # Domain-specific examples
├── tests/                     # Test suite
└── benchmarks/                # Evaluation datasets
```

## License

Apache 2.0

## References

- [GLiNER2](https://github.com/fastino/GLiNER2) - Unified schema-based information extraction
- [Neo4j](https://neo4j.com/) - Graph database
- [Entity Resolved Knowledge Graphs](https://neo4j.com/blog/developer/entity-resolved-knowledge-graphs/) - Neo4j tutorial
