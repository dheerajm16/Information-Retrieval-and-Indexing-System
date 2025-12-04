import os
import json
import time
from typing import Dict, List, Any, Iterator
from pathlib import Path
import gc
from numpy import percentile

# --- Core Imports ---
from index_base import IndexBase
from data_preprocessor import process_corpus
from query_parser import QueryParser
from metrics import load_queries, QUERY_FILE

# Import query processing indexers
try:
    from indexer_self_v1q import SelfIndexV1q
except ImportError as e:
    print(f"FATAL: Cannot import SelfIndexV1q: {e}")
    exit(1)

# --- Configuration ---
WIKI_INPUT_PATH = Path("dataset/wikipedia/wiki_100k.json")
INDEX_DUMP_DIR = Path("index_dumps")
CHUNK_SIZE = 5000

NUM_QUERY_RUNS = 20

def load_data_in_chunks(
    file_path: Path = WIKI_INPUT_PATH, 
    chunk_size: int = CHUNK_SIZE
) -> Iterator[List[Dict[str, Any]]]:
    """Reads the raw JSON corpus and yields it in chunks."""
    print(f"\n📂 Loading data in {chunk_size}-document chunks from {file_path}...")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            full_raw_corpus = json.load(f)
        
        print(f"   Total documents loaded: {len(full_raw_corpus):,}")
        
        # Yield chunks
        for i in range(0, len(full_raw_corpus), chunk_size):
            yield full_raw_corpus[i : i + chunk_size]
    
    except FileNotFoundError:
        print(f"❌ FATAL: Data file not found at {file_path}")
        return iter([])
    except json.JSONDecodeError:
        print(f"❌ FATAL: Error decoding JSON from {file_path}")
        return iter([])
    except Exception as e:
        print(f"❌ FATAL: Error loading data: {e}")
        return iter([])

def measure_query_latency(
    indexer: IndexBase, 
    index_label: str, 
    query_set: List[Dict[str, Any]]
) -> Dict[str, float]:
    """Measures query latency (Metric A) and throughput (Metric B)."""
    print(f"\n{'='*70}")
    print(f"Measuring Query Performance: {index_label}")
    print(f"{'='*70}")
    
    all_latencies = []
    queries_executed = 0
    start_total_time = time.time()
    
    # Skip phrase queries
    non_phrase_queries = [q for q in query_set if '"' not in q['query']]
    print(f"  Running {len(non_phrase_queries)} queries (x {NUM_QUERY_RUNS} runs each)")
    print(f"  (Skipping {len(query_set) - len(non_phrase_queries)} phrase queries)\n")
    
    for query_data in non_phrase_queries:
        query_string = query_data['query']
        query_id = query_data['id']
        
        # Run each query multiple times
        for run in range(NUM_QUERY_RUNS):
            try:
                q_start_time = time.time()
                results_json = indexer.query(query_string)
                latency = time.time() - q_start_time
                
                all_latencies.append(latency)
                queries_executed += 1
                
                # Optional: Check for errors in results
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
        print(f"  ❌ No queries executed successfully for {index_label}")
        return {"p95_latency_ms": 0, "p99_latency_ms": 0, "qps": 0, "avg_latency_ms": 0}
    
    # Calculate metrics
    p95 = percentile(all_latencies, 95) * 1000  # ms
    p99 = percentile(all_latencies, 99) * 1000  # ms
    avg = sum(all_latencies) / len(all_latencies) * 1000  # ms
    qps = queries_executed / total_duration if total_duration > 0 else float('inf')
    
    print(f"\n  📊 Results:")
    print(f"     Total queries executed: {queries_executed:,}")
    print(f"     ➡️  Metric A (Avg Latency): {avg:.2f} ms")
    print(f"     ➡️  Metric A (p95 Latency): {p95:.2f} ms")
    print(f"     ➡️  Metric A (p99 Latency): {p99:.2f} ms")
    print(f"     ➡️  Metric B (QPS): {qps:.2f} queries/second")
    
    return {"p95_latency_ms": p95, "p99_latency_ms": p99, "avg_latency_ms": avg, "qps": qps}

def run_query_processing_comparison():
    """
    Main function: Builds and tests TAAT (q=T) vs DAAT (q=D).
    """
    print("\n")
    print("="*80)
    print(" "*20 + "QUERY PROCESSING ENGINE COMPARISON")
    print(" "*15 + "(q=T Term-at-a-Time vs q=D Document-at-a-Time)")
    print("="*80)
    
    # Load query set
    query_set = load_queries(QUERY_FILE)
    if not query_set:
        print("❌ FATAL: Could not load queries. Aborting.")
        return
    
    print(f"✅ Loaded {len(query_set)} test queries")
    
    results_data = {}
    
    # ==================== Build & Test q=T (TAAT) ====================
    
    print("\n")
    print("="*80)
    print("BUILDING q=T (Term-at-a-Time)")
    print("="*80)
    
    idx_taat = None
    try:
        idx_taat = SelfIndexV1q(qproc_type='T')
        raw_docs_generator_taat = load_data_in_chunks(WIKI_INPUT_PATH, CHUNK_SIZE)
        
        # Build index (prints Metric B and C)
        idx_taat.create_index(index_id=idx_taat.index_id, files=raw_docs_generator_taat)
        
        del raw_docs_generator_taat
        gc.collect()
        
        # Measure query performance (Metric A/B)
        metrics_taat = measure_query_latency(idx_taat, "q=T (TAAT)", query_set)
        
        # Get index size (Metric C)
        taat_path = idx_taat.index_dir_path
        taat_size_mb = 0
        if taat_path.is_dir():
            try:
                taat_size_bytes = sum(f.stat().st_size for f in taat_path.glob('*.pkl'))
                taat_size_mb = taat_size_bytes / (1024 * 1024)
            except Exception:
                pass
        
        metrics_taat['size_mb'] = taat_size_mb
        results_data['q=T (TAAT)'] = metrics_taat
    
    except Exception as e:
        print(f"\n❌ ERROR during TAAT build or test: {e}")
        import traceback
        traceback.print_exc()
        results_data['q=T (TAAT)'] = None
    
    finally:
        if idx_taat:
            del idx_taat
            gc.collect()
    
    # ==================== Build & Test q=D (DAAT) ====================
    
    print("\n")
    print("="*80)
    print("BUILDING q=D (Document-at-a-Time)")
    print("="*80)
    
    idx_daat = None
    try:
        idx_daat = SelfIndexV1q(qproc_type='D')
        raw_docs_generator_daat = load_data_in_chunks(WIKI_INPUT_PATH, CHUNK_SIZE)
        
        # Build index (prints Metric B and C)
        idx_daat.create_index(index_id=idx_daat.index_id, files=raw_docs_generator_daat)
        
        del raw_docs_generator_daat
        gc.collect()
        
        # Measure query performance (Metric A/B)
        metrics_daat = measure_query_latency(idx_daat, "q=D (DAAT)", query_set)
        
        # Get index size (Metric C)
        daat_path = idx_daat.index_dir_path
        daat_size_mb = 0
        if daat_path.is_dir():
            try:
                daat_size_bytes = sum(f.stat().st_size for f in daat_path.glob('*.pkl'))
                daat_size_mb = daat_size_bytes / (1024 * 1024)
            except Exception:
                pass
        
        metrics_daat['size_mb'] = daat_size_mb
        results_data['q=D (DAAT)'] = metrics_daat
    
    except Exception as e:
        print(f"\n❌ ERROR during DAAT build or test: {e}")
        import traceback
        traceback.print_exc()
        results_data['q=D (DAAT)'] = None
    
    finally:
        if idx_daat:
            del idx_daat
            gc.collect()
    
    # ==================== Comparison Summary ====================
    
    print("\n")
    print("="*80)
    print(" "*20 + "QUERY PROCESSING SUMMARY")
    print(" "*15 + "TAAT vs DAAT Comparison (Metrics A, B, C)")
    print("="*80)
    
    valid_results = {k: v for k, v in results_data.items() if v is not None}
    
    if not valid_results:
        print("\n❌ No valid results to compare.")
        return
    
    # Print comparison table
    print(f"\n{'Method':<15} | {'Avg (ms)':<10} | {'p95 (ms)':<10} | {'p99 (ms)':<10} | {'QPS':<10} | {'Size (MB)':<10}")
    print("-" * 80)
    
    for label, metrics in valid_results.items():
        print(f"{label:<15} | "
              f"{metrics.get('avg_latency_ms', 0):<10.2f} | "
              f"{metrics.get('p95_latency_ms', 0):<10.2f} | "
              f"{metrics.get('p99_latency_ms', 0):<10.2f} | "
              f"{metrics.get('qps', 0):<10.2f} | "
              f"{metrics.get('size_mb', 0):<10.2f}")
    
    # Analysis
    if len(valid_results) == 2:
        taat_metrics = results_data.get('q=T (TAAT)')
        daat_metrics = results_data.get('q=D (DAAT)')
        
        if taat_metrics and daat_metrics:
            print("\n📊 Analysis:")
            
            # Latency comparison
            latency_diff = ((daat_metrics['avg_latency_ms'] - taat_metrics['avg_latency_ms']) / 
                           taat_metrics['avg_latency_ms'] * 100)
            if latency_diff > 0:
                print(f"   • TAAT is {abs(latency_diff):.1f}% faster than DAAT (lower avg latency)")
            else:
                print(f"   • DAAT is {abs(latency_diff):.1f}% faster than TAAT (lower avg latency)")
            
            # QPS comparison
            qps_diff = ((daat_metrics['qps'] - taat_metrics['qps']) / 
                       taat_metrics['qps'] * 100)
            if qps_diff > 0:
                print(f"   • DAAT achieves {qps_diff:.1f}% higher throughput")
            else:
                print(f"   • TAAT achieves {abs(qps_diff):.1f}% higher throughput")
            
            # Memory comparison (should be same)
            size_diff = abs(daat_metrics['size_mb'] - taat_metrics['size_mb'])
            print(f"   • Index size difference: {size_diff:.2f} MB (both use same index)")
            
            print(f"\n   💡 Key Insights:")
            print(f"      - TAAT processes one term at a time across all documents")
            print(f"      - DAAT processes one document at a time across all terms")
            print(f"      - TAAT may have better cache locality for term lookups")
            print(f"      - DAAT may have better cache locality for document scoring")
            print(f"      - Performance depends on query characteristics and corpus size")
    
    print("\n" + "="*80)
    print("✅ Query Processing Comparison Complete")
    print("="*80 + "\n")

if __name__ == '__main__':
    # Ensure directories exist
    INDEX_DUMP_DIR.mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    
    run_query_processing_comparison()