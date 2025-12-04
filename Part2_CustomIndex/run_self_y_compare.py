import os
import json
import time
from typing import Dict, List, Any
from pathlib import Path
import gc
from numpy import percentile

# --- Core Imports ---
from index_base import IndexBase
from data_preprocessor import process_corpus
from query_parser import QueryParser
from metrics import load_queries, QUERY_FILE

try:
    from indexer_self_postgres import SelfIndexPostgres
except ImportError:
    print("FATAL: Cannot import SelfIndexPostgres from indexer_self_postgres.py.")
    print("       Ensure the file exists and is correctly named.")
    exit(1)

# --- Configuration ---
WIKI_INPUT_PATH = Path("dataset/wikipedia/wiki_100k.json")
INDEX_DUMP_DIR = Path("index_dumps")
NUM_QUERY_RUNS = 20

def measure_query_latency(
    indexer: IndexBase, 
    index_label: str, 
    query_set: List[Dict[str, Any]]
) -> Dict[str, float]:
    """
    Measures query latency (Metric A) and throughput (Metric B).
    """
    print(f"\n{'='*70}")
    print(f"Measuring Query Performance: {index_label}")
    print(f"{'='*70}")
    
    all_latencies = []
    queries_executed = 0
    start_total_time = time.time()
    
    print(f"  Running {len(query_set)} queries (x {NUM_QUERY_RUNS} runs each)\n")
    
    for query_data in query_set:
        query_string = query_data['query']
        query_id = query_data['id']
        
        for run in range(NUM_QUERY_RUNS):
            try:
                q_start_time = time.time()
                results_json = indexer.query(query_string)
                latency = time.time() - q_start_time
                
                all_latencies.append(latency)
                queries_executed += 1
                
                # Optional: Check for errors
                try:
                    results_data = json.loads(results_json)
                    if isinstance(results_data, dict) and "error" in results_data:
                        print(f"  ⚠️  Query {query_id} Run {run+1}: {results_data['error']}")
                except json.JSONDecodeError:
                    print(f"  ⚠️  Query {query_id} Run {run+1}: Invalid JSON response")
            
            except Exception as e:
                print(f"  ❌ Query {query_id} ('{query_string}') Run {run+1}: {e}")
    
    end_total_time = time.time()
    total_duration = end_total_time - start_total_time
    
    if not all_latencies:
        print(f"  ❌ No queries executed successfully")
        return {"p95_latency_ms": 0, "p99_latency_ms": 0, "qps": 0}
    
    # Calculate metrics
    p95 = percentile(all_latencies, 95) * 1000  # ms
    p99 = percentile(all_latencies, 99) * 1000  # ms
    qps = queries_executed / total_duration if total_duration > 0 else float('inf')
    
    print(f"\n  📊 Results:")
    print(f"     Total queries executed: {queries_executed:,}")
    print(f"     ➡️  Metric A (p95 Latency): {p95:.2f} ms")
    print(f"     ➡️  Metric A (p99 Latency): {p99:.2f} ms")
    print(f"     ➡️  Metric B (QPS): {qps:.2f} queries/second")
    
    return {"p95_latency_ms": p95, "p99_latency_ms": p99, "qps": qps}

def load_raw_corpus() -> List[Dict[str, Any]]:
    """Loads raw documents from JSON file."""
    try:
        print(f"\n📂 Loading raw data from {WIKI_INPUT_PATH}...")
        with open(WIKI_INPUT_PATH, 'r', encoding='utf-8') as f:
            raw_docs = json.load(f)
        print(f"   ✅ Loaded {len(raw_docs):,} documents")
        return raw_docs
    except Exception as e:
        print(f"   ❌ Error loading data: {e}")
        return []

def run_postgresql_test():
    """
    Builds and tests the PostgreSQL index (y=2).
    """
    print("\n")
    print("="*80)
    print(" "*20 + "PHASE II: PostgreSQL Datastore Test")
    print(" "*30 + "(y=2, DB1)")
    print("="*80)
    
    # Load query set
    query_set = load_queries(QUERY_FILE)
    if not query_set:
        print("\n❌ FATAL: Could not load queries. Aborting.")
        return
    
    print(f"\n✅ Loaded {len(query_set)} test queries")
    
    # Build and test PostgreSQL index
    idx_pg = None
    try:
        # Load raw data
        raw_docs_list = load_raw_corpus()
        if not raw_docs_list:
            raise Exception("Failed to load raw data")
        
        # Create index
        idx_pg = SelfIndexPostgres()
        idx_pg.create_index(index_id=idx_pg.index_id, files=raw_docs_list)
        
        del raw_docs_list
        gc.collect()
        
        # Measure query performance
        pg_metrics = measure_query_latency(idx_pg, "PostgreSQL (y=2)", query_set)
        
        # Print final summary
        print("\n")
        print("="*80)
        print(" "*25 + "POSTGRESQL RESULTS")
        print("="*80)
        print(f"\n  📊 Performance Metrics:")
        print(f"     p95 Latency: {pg_metrics['p95_latency_ms']:.2f} ms")
        print(f"     p99 Latency: {pg_metrics['p99_latency_ms']:.2f} ms")
        print(f"     QPS:         {pg_metrics['qps']:.2f} queries/second")
        print(f"\n  💡 Compare these with x=2 (Pickle) results from Phase 1")
        print("\n" + "="*80)
        
        print("\n✅ PostgreSQL Test Complete")
        print("\n💡 To get database size (Metric C), run this SQL query:")
        print(f"   SELECT pg_size_pretty(pg_total_relation_size('pg_postings_y2'));")
    
    except Exception as e:
        print(f"\n❌ ERROR during PostgreSQL test: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Always clean up
        if idx_pg:
            print("\n🗑️  Cleaning up PostgreSQL index...")
            try:
                idx_pg.delete_index(idx_pg.index_id)
            except Exception as e:
                print(f"   ⚠️  Error during cleanup: {e}")

if __name__ == '__main__':
    # Ensure directories exist
    INDEX_DUMP_DIR.mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    
    run_postgresql_test()