# Information Retrieval and Extraction Assignment1

## Overview

This assignment implements and analyzes search indexing systems in two parts:
- **Part 1**: Elasticsearch baseline with preprocessing analysis
- **Part 2**: Custom indexing with systematic exploration of design dimensions

## Dataset

- **Wikipedia**: 100,000 articles from `wikimedia/wikipedia` (split: `20231101.en`)
- **News**: 100,000 articles from webz.io/CNN-DailyMail

## Part 1: Elasticsearch Baseline (ESIndex-v1.0)

### Features
- Text preprocessing pipeline (cleaning, tokenization, stemming, stop word removal)
- Word frequency analysis (with/without preprocessing)
- Elasticsearch indexing and performance baseline

### Results Summary
| Metric | WIKI | NEWS |
|--------|------|------|
| Indexing Speed | 5074 docs/sec | 5595 docs/sec |
| Index Size | 284.59 MB | 235.94 MB |
| p95 Latency | 12.32 ms | 11.54 ms |
| Throughput (QPS) | 115.73 | 115.31 |

## Part 2: Custom Index (SelfIndex-v1.0)

### Implementation Dimensions

Custom indices follow format: `SelfIndex-v1.xyziq`

| Dimension | Options | Description |
|-----------|---------|-------------|
| **x** | 1, 2, 3 | **Information Content**: Boolean, WordCount, TF-IDF |
| **y** | 1, 2 | **Datastore**: Pickle (custom), PostgreSQL (DB) |
| **z** | 1, 2 | **Compression**: VarByte (custom), zlib (library) |
| **i** | 0, 1 | **Optimization**: None, Skip Pointers |
| **q** | T, D | **Query Processing**: Term-at-a-time, Doc-at-a-time |

### Key Findings

#### Information Content (x=n)
- **x=1 (Boolean)**: 3.9× faster but no ranking
- **x=3 (TF-IDF)**: Best ranking quality, acceptable speed
- **Recommendation**: Use x=3 for production

#### Datastore (y=n)
- **Pickle**: 2.4× faster (58ms vs 138ms)
- **PostgreSQL**: Enables concurrency and scale
- **Trade-off**: Speed vs scalability

#### Compression (z=n)
- **VarByte**: 81.7% compression, 70.47 MB
- **zlib**: 73.8% compression, 100.98 MB
- **VarByte wins**: 30% better compression, minimal speed cost

#### Skip Pointers (i=1)
- **Unexpected**: 15× slower instead of faster
- **Lesson**: Implementation quality matters

#### Query Processing (q=T/D)
- **Difference**: Only 1-4% between TAAT and DAAT
- **Winner**: DAAT slightly better (cache locality)

## Repository Structure

```
ire-assignment/
│
├── Part1_Elasticsearch/
│   ├── analysis.py
│   ├── data_preprocessor.py
│   ├── download_data.py
│   ├── indexer_es.py
│   ├── main.py
│   └── metrics.py
│
├── Part2_CustomIndex/
│   ├── compression_utils.py
│   ├── data_preprocessor.py
│   ├── download_data.py
│   ├── index_base.py
│   ├── indexer_self_postgres.py
│   ├── indexer_self_v1i.py
│   ├── indexer_self_v1q.py
│   ├── indexer_self_v1x.py
│   ├── indexer_self_v1z.py
│   ├── metrics.py
│   ├── query_parser.py
│   ├── run_self_i_skip.py
│   ├── run_self_q_compare.py
│   ├── run_self_x_build.py
│   ├── run_self_x_query.py
│   ├── run_self_y_compare.py
│   └── run_self_z_compare.py
│
├── dataset/
│   ├── wikipedia/
│   │   └── wiki_100k.json
│   └── news/
│       └── news_100k.json
│
├── data/
│   └── queries.json
│
└── index_dumps/
    ├── SelfIndex_i1d1c1qTo0/
    ├── SelfIndex_i2d1c1qTo0/
    ├── SelfIndex_i3d1c1qTo0/
    ├── SelfIndex_i2d2c1qTo0/
    ├── SelfIndex_i3d1c2qTo0/
    └── SelfIndex_i3d1c3qTo0/

```

## Setup & Installation

### Prerequisites
```bash
# Python 3.8+
# PostgreSQL 14+ (for y=2 tests)
# Elasticsearch 8+ (for Part 1)
```

### Install Dependencies
```bash
pip install nltk elasticsearch psycopg2-binary numpy
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### PostgreSQL Setup
```bash
# Create database
createdb ire_assignment_1

# Or using psql
psql -U postgres
CREATE DATABASE ire_assignment_1;
```

## Usage

### Part 1: Elasticsearch

```bash
# 1. Download datasets
python Part1_Elasticsearch/download_data.py

# 2. Run File
python Part1_Elasticsearch/main.py


### Part 2: Custom Indices

```bash
cd Part2_CustomIndex

# Build and test x versions (Boolean, WordCount, TF-IDF)
python run_self_x_build.py     # Build indices
python run_self_x_query.py     # Test query performance

# Test PostgreSQL datastore (y=2)
python run_self_y_compare.py

# Test compression methods (z=1 VarByte, z=2 zlib)
python run_self_z_compare.py

# Test optimization
python run_self_i_skip.py
python run_self_q_compare.py
```

## Performance Metrics

All implementations measured using:
- **Metric A**: Query latency (p95, p99 percentiles)
- **Metric B**: Throughput (QPS for read, docs/sec for write)
- **Metric C**: Index size on disk (MB)

## Query Set

18 diverse test queries covering:
- Single term (high/low frequency)
- Boolean operators (AND, OR, NOT)
- Phrase queries
- Complex nested queries

**Example queries**:
```
"govern"
"elect AND presid"
"democrat OR republican"
"artifici AND NOT intellig"
"social media"
"(climat OR global) AND chang"
```

## Results Summary

| Implementation | p95 Latency | QPS | Size (MB) | Best For |
|----------------|-------------|-----|-----------|----------|
| Elasticsearch | 12.32 ms | 115.73 | 284.59 | Production |
| SelfIndex x=1 (Boolean) | 15.08 ms | 39.02 | 385 | Fast filtering |
| SelfIndex x=3 (TF-IDF) | 65.46 ms | 29.68 | 385 | Best ranking |
| SelfIndex z=1 (VarByte) | 98.99 ms | 36.57 | **70.47** | Storage savings |
| SelfIndex i=0 (Baseline) | **7.72 ms** | **146.05** | 376.46 | Simple queries |

## Key Takeaways

1. **Preprocessing**: 40-45% vocabulary reduction, dramatically improved semantic content
2. **Information Content**: TF-IDF recommended despite 4.3× slower—ranking quality essential
3. **Datastore**: Pickle 2.4× faster; PostgreSQL enables production scale
4. **Compression**: VarByte achieves 81.7% compression with minimal query overhead
5. **Optimization**: Skip pointers failed—implementation quality matters more than theory
6. **Query Processing**: TAAT and DAAT nearly equivalent in Python (1-4% difference)

## Configuration Recommendations

| Use Case | Recommended Configuration |
|----------|---------------------------|
| Prototype/Research | x=2, y=1, z=1, q=T, i=0 |
| Single-User App | x=3, y=1, z=1, q=D, i=0 |
| Multi-User Service | x=3, y=2, z=1, q=D, i=0 |
| **Production** | **Elasticsearch** |
| Large Scale (TB+) | x=3, y=2, z=1, q=D + sharding |

## Report

Comprehensive analysis available in `report.pdf`.

## Contact

- **Name**: Dheeraj Makhija
- **Roll Number**: 2024202011