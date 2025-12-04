import os
import json
import time
from typing import Dict, List, Any
from pathlib import Path
import gc
from numpy import percentile

# --- Core Imports ---
from index_base import IndexBase # Base class for type hinting
from indexer_self_v1x import SelfIndexV1x
from metrics import load_queries, QUERY_FILE # Load standard queries

# --- Configuration ---
INDEX_DUMP_DIR = Path("index_dumps")
# Define the IDs of the indexes built in Phase 1
INDEX_ID_X1 = "SelfIndex_i1d1c1qTo0" # x=1 Boolean
INDEX_ID_X2 = "SelfIndex_i2d1c1qTo0" # x=2 WordCount
INDEX_ID_X3 = "SelfIndex_i3d1c1qTo0" # x=3 TF-IDF

NUM_QUERY_RUNS = 20 # Number of times to run each query for stable stats

# --- Helper Function ---
def measure_query_latency(indexer: SelfIndexV1x, index_id_label: str, query_set: List[Dict[str, Any]]) -> Dict[str, float]:
    """Runs queries and measures Metric A (Latency) and B (QPS)."""
    print(f"\n--- Measuring Query Performance for {index_id_label} ---")
    all_latencies = []
    queries_executed = 0
    start_total_time = time.time()

    for query_data in query_set:
        query_string = query_data['query']
        query_id = query_data['id']
        # print(f"  Running query {query_id}: '{query_string}'") # Optional detailed log
        for run in range(NUM_QUERY_RUNS):
            try:
                q_start_time = time.time()
                # Execute query using the indexer's query method
                results_json = indexer.query(query_string)
                latency = time.time() - q_start_time
                all_latencies.append(latency)
                queries_executed += 1

                # Basic check for errors in results (optional)
                try:
                    results_data = json.loads(results_json)
                    if isinstance(results_data, dict) and "error" in results_data:
                       print(f"    WARN: Query {query_id}, Run {run+1} returned error: {results_data['error']}")
                       # Decide if you want to exclude error latencies or keep them
                except json.JSONDecodeError:
                    print(f"    WARN: Query {query_id}, Run {run+1} returned invalid JSON.")


            except Exception as e:
                print(f"  ERROR running query {query_id} ('{query_string}') Run {run+1} on {index_id_label}: {e}")
                # For now, we continue to the next run/query.

    end_total_time = time.time()
    total_duration = end_total_time - start_total_time

    if not all_latencies:
        print(f"  No queries successfully executed for {index_id_label}.")
        return {"p95_latency_ms": 0, "p99_latency_ms": 0, "qps": 0}

    # Calculate metrics
    p95 = percentile(all_latencies, 95) * 1000  # ms
    p99 = percentile(all_latencies, 99) * 1000  # ms
    # QPS based on total time
    qps = queries_executed / total_duration if total_duration > 0 else float('inf')

    print(f"  Total Query Executions Attempted: {len(query_set) * NUM_QUERY_RUNS}")
    print(f"  Successful Query Executions Recorded: {queries_executed}")
    print(f"  ➡️ Metric A (p95 Latency): {p95:.2f} ms")
    print(f"  ➡️ Metric A (p99 Latency): {p99:.2f} ms")
    print(f"  ➡️ Metric B (Read T/P - QPS): {qps:.2f} queries/second")

    return {"p95_latency_ms": p95, "p99_latency_ms": p99, "qps": qps}

# --- Main Execution Logic ---
def run_x_version_query_tests():
    """Loads x=1, 2, 3 indexes and measures their query performance."""
    print("==========================================================")
    print("--- SelfIndex: Measuring Query Performance (Metric A/B) ---")
    print("         Comparing x=1 (Bool) vs x=2 (WC) vs x=3 (TFIDF)  ")
    print("==========================================================")

    # 1. Load Standard Query Set
    query_set = load_queries(QUERY_FILE)
    if not query_set:
        print("FATAL: Could not load queries. Aborting.")
        return

    results = {} # Store metrics for each version

    # --- Test x=1 (Boolean) ---
    print(f"\n--- Loading Index {INDEX_ID_X1} (x=1 Boolean) ---")
    # Use the class method load_index which returns an instance
    idx_x1 = SelfIndexV1x.load_index(INDEX_ID_X1)
    if idx_x1:
        results[INDEX_ID_X1] = measure_query_latency(idx_x1, f"{INDEX_ID_X1} (x=1)", query_set)
        del idx_x1; gc.collect() # Clean up memory
    else:
        print(f"Error: Failed to load index {INDEX_ID_X1}.")
        results[INDEX_ID_X1] = {"p95_latency_ms": -1, "p99_latency_ms": -1, "qps": -1}

    # --- Test x=2 (WordCount) ---
    print(f"\n--- Loading Index {INDEX_ID_X2} (x=2 WordCount) ---")
    idx_x2 = SelfIndexV1x.load_index(INDEX_ID_X2)
    if idx_x2:
        results[INDEX_ID_X2] = measure_query_latency(idx_x2, f"{INDEX_ID_X2} (x=2)", query_set)
        del idx_x2; gc.collect()
    else:
        print(f"Error: Failed to load index {INDEX_ID_X2}.")
        results[INDEX_ID_X2] = {"p95_latency_ms": -1, "p99_latency_ms": -1, "qps": -1}

    # --- Test x=3 (TF-IDF) ---
    print(f"\n--- Loading Index {INDEX_ID_X3} (x=3 TF-IDF) ---")
    idx_x3 = SelfIndexV1x.load_index(INDEX_ID_X3)
    if idx_x3:
        results[INDEX_ID_X3] = measure_query_latency(idx_x3, f"{INDEX_ID_X3} (x=3)", query_set)
        del idx_x3; gc.collect()
    else:
        print(f"Error: Failed to load index {INDEX_ID_X3}.")
        results[INDEX_ID_X3] = {"p95_latency_ms": -1, "p99_latency_ms": -1, "qps": -1}

    # --- 4. Comparison Summary ---
    print("\n=======================================================")
    print("--- Query Performance SUMMARY (Metric A & B) ---")
    print("=======================================================")
    print(f"{'Index ID':<20} | {'p95 Latency (ms)':<18} | {'p99 Latency (ms)':<18} | {'QPS':<15}")
    print("-" * 75)
    for index_id, metrics in results.items():
        if metrics['p95_latency_ms'] != -1:
            print(f"{index_id:<20} | {metrics['p95_latency_ms']:<18.2f} | {metrics['p99_latency_ms']:<18.2f} | {metrics['qps']:<15.2f}")
        else:
            print(f"{index_id:<20} | {'Failed':<18} | {'Failed':<18} | {'Failed':<15}")

    print("\n✅ Query Performance Measurement Complete.")

if __name__ == '__main__':
    # Ensure necessary directories exist
    INDEX_DUMP_DIR.mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True) # For query file, etc.

    run_x_version_query_tests()