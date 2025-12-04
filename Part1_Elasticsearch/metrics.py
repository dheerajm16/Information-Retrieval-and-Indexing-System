from elasticsearch import Elasticsearch
import time
from typing import List, Dict, Any
from numpy import percentile
import json
import os

# --- Configuration ---
INDEX_NAME = "ESIndex-v1.0"
QUERY_FILE = "dataset/queries.json"

# --- Query Loading Function ---

def load_queries(file_path: str = QUERY_FILE) -> List[Dict[str, Any]]:
    """Loads the diverse query set from a JSON file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            queries = json.load(f)
            # Filter for queries that are actually executable (optional: filter out non-query keys)
            return [q for q in queries if 'query' in q]
    except FileNotFoundError:
        print(f"FATAL: Query file not found at {file_path}. Cannot run metrics.")
        return []
    except json.JSONDecodeError:
        print(f"FATAL: Error decoding JSON from {file_path}. Check file format.")
        return []

# --- Core Metrics Functions ---

def run_es_query(es: Elasticsearch, index_name: str, query_string: str) -> float:
    """Executes a single ES query and returns the latency in seconds."""
    
    # Using 'query_string' query type allows ES to parse Boolean and Phrase syntax 
    # directly from the user-defined query string.
    search_body = {
        "query": {
            "query_string": {
                "query": query_string,
                "default_field": "text_terms"
            }
        },
        "size": 100 
    }
    
    start_time = time.time()
    es.search(index=index_name, body=search_body, request_timeout=30) 
    latency = time.time() - start_time
    
    return latency

def run_query_metrics(es: Elasticsearch, index_name: str, query_set: List[Dict[str, Any]]):
    """
    Runs the query set repeatedly to calculate Metric A (Latency/Throughput).
    """
    print(f"\n[METRIC A/B] Starting Latency and Throughput Measurement for {len(query_set)} queries...")
    
    NUM_RUNS = 20 # Run each query 20 times for stable statistics
    all_latencies = []
    
    # --- Execution Loop ---
    for query_data in query_set:
        query_string = query_data['query']
        
        for _ in range(NUM_RUNS):
            try:
                latency = run_es_query(es, index_name, query_string)
                all_latencies.append(latency)
            except Exception as e:
                print(f"⚠️ Query failed: '{query_string}'. Error: {e}")
                
    if not all_latencies:
        print("FATAL: No latencies recorded. Cannot calculate A/B metrics.")
        return

    # --- Calculate METRIC A (Latency) and METRIC B (Read Throughput) ---
    p95 = percentile(all_latencies, 95) * 1000  # ms
    p99 = percentile(all_latencies, 99) * 1000  # ms
    
    total_time = sum(all_latencies)
    total_queries = len(all_latencies)
    qps = total_queries / total_time
    
    print(f"\n[METRIC A/B RESULTS for {index_name}]")
    print(f"Total Test Queries Executed: {total_queries}")
    print(f"➡️ Metric A (p95 Latency): {p95:.2f} ms")
    print(f"➡️ Metric A (p99 Latency): {p99:.2f} ms")
    print(f"➡️ Metric B (Read Throughput - QPS): {qps:.2f} queries/second")

    # --- Metric D Placeholder ---
    print("\n[METRIC D] Functional Metric: Precision/Recall/NDCG (Baseline)")
    print("Baseline scores must be recorded based on human-annotated relevance for the Q-set.")