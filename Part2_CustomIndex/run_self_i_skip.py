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

# Import both baseline and skip list indexers
try:
    from indexer_self_v1x import SelfIndexV1x  # Baseline x=1
    from indexer_self_v1i import SelfIndexV1i  # Skip list version
except ImportError as e:
    print(f"FATAL: Cannot import required indexers: {e}")
    exit(1)

# --- Configuration ---
WIKI_INPUT_PATH = Path("dataset/wikipedia/wiki_100k.json")
INDEX_DUMP_DIR = Path("index_dumps")
CHUNK_SIZE = 5000

# Index IDs
INDEX_ID_BASELINE = "SelfIndex_i1d1c1qTo0"  # x=1 without skips
INDEX_ID_SKIP = "SelfIndex_i1d1c1qTsp"      # x=1 with skip pointers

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
    
    # Focus on AND queries to showcase skip pointer benefits
    and_queries = [q for q in query_set if 'AND' in q['query']]
    print(f"  Running {len(and_queries)} AND queries (x {NUM_QUERY_RUNS} runs each)")
    print(f"  (Skip pointers most beneficial for AND operations)\n")
    
    for query_data in and_queries:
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

def run_skip_pointer_comparison():
    """
    Main function: Builds and tests baseline (i=0) vs skip pointers (i=1).
    """
    print("\n")
    print("="*80)
    print(" "*20 + "SKIP POINTER OPTIMIZATION COMPARISON")
    print(" "*25 + "(i=0 Baseline vs i=1 Skip Pointers)")
    print("="*80)
    
    # Load query set
    query_set = load_queries(QUERY_FILE)
    if not query_set:
        print("❌ FATAL: Could not load queries. Aborting.")
        return
    
    print(f"✅ Loaded {len(query_set)} test queries")
    
    results_data = {}
    
    # ==================== Build & Test i=0 (Baseline) ====================
    
    print("\n")
    print("="*80)
    print("BUILDING i=0 (Baseline Boolean Index)")
    print("="*80)
    
    idx_baseline = None
    try:
        idx_baseline = SelfIndexV1x(x_version=1)  # Boolean
        raw_docs_generator_baseline = load_data_in_chunks(WIKI_INPUT_PATH, CHUNK_SIZE)
        
        # Build index (prints Metric B and C)
        idx_baseline.create_index(index_id=idx_baseline.index_id, files=raw_docs_generator_baseline)
        
        del raw_docs_generator_baseline
        gc.collect()
        
        # Measure query performance (Metric A/B)
        metrics_baseline = measure_query_latency(idx_baseline, "i=0 (Baseline)", query_set)
        
        # Get index size (Metric C)
        baseline_path = idx_baseline.index_dir_path
        baseline_size_mb = 0
        if baseline_path.is_dir():
            try:
                baseline_size_bytes = sum(f.stat().st_size for f in baseline_path.glob('*.pkl'))
                baseline_size_mb = baseline_size_bytes / (1024 * 1024)
            except Exception:
                pass
        
        metrics_baseline['size_mb'] = baseline_size_mb
        results_data['i=0 (Baseline)'] = metrics_baseline
    
    except Exception as e:
        print(f"\n❌ ERROR during baseline build or test: {e}")
        import traceback
        traceback.print_exc()
        results_data['i=0 (Baseline)'] = None
    
    finally:
        if idx_baseline:
            del idx_baseline
            gc.collect()
    
    # ==================== Build & Test i=1 (Skip Pointers) ====================
    
    print("\n")
    print("="*80)
    print("BUILDING i=1 (Skip Pointer Optimization)")
    print("="*80)
    
    idx_skip = None
    try:
        idx_skip = SelfIndexV1i()  # Skip pointer version
        raw_docs_generator_skip = load_data_in_chunks(WIKI_INPUT_PATH, CHUNK_SIZE)
        
        # Build index (prints Metric B and C)
        idx_skip.create_index(index_id=idx_skip.index_id, files=raw_docs_generator_skip)
        
        del raw_docs_generator_skip
        gc.collect()
        
        # Measure query performance (Metric A/B)
        metrics_skip = measure_query_latency(idx_skip, "i=1 (Skip Pointers)", query_set)
        
        # Get index size (Metric C)
        skip_path = idx_skip.index_dir_path
        skip_size_mb = 0
        if skip_path.is_dir():
            try:
                skip_size_bytes = sum(f.stat().st_size for f in skip_path.glob('*.pkl'))
                skip_size_mb = skip_size_bytes / (1024 * 1024)
            except Exception:
                pass
        
        metrics_skip['size_mb'] = skip_size_mb
        results_data['i=1 (Skip Pointers)'] = metrics_skip
    
    except Exception as e:
        print(f"\n❌ ERROR during skip pointer build or test: {e}")
        import traceback
        traceback.print_exc()
        results_data['i=1 (Skip Pointers)'] = None
    
    finally:
        if idx_skip:
            del idx_skip
            gc.collect()
    
    # ==================== Comparison Summary ====================
    
    print("\n")
    print("="*80)
    print(" "*25 + "SKIP POINTER SUMMARY")
    print(" "*15 + "Optimization Comparison (Metrics A, B, C)")
    print("="*80)
    
    valid_results = {k: v for k, v in results_data.items() if v is not None}
    
    if not valid_results:
        print("\n❌ No valid results to compare.")
        return
    
    # Print comparison table
    print(f"\n{'Method':<20} | {'p95 (ms)':<12} | {'p99 (ms)':<12} | {'QPS':<12} | {'Size (MB)':<12}")
    print("-" * 80)
    
    for label, metrics in valid_results.items():
        print(f"{label:<20} | "
              f"{metrics.get('p95_latency_ms', 0):<12.2f} | "
              f"{metrics.get('p99_latency_ms', 0):<12.2f} | "
              f"{metrics.get('qps', 0):<12.2f} | "
              f"{metrics.get('size_mb', 0):<12.2f}")
    
    # Analysis
    if len(valid_results) == 2:
        baseline_metrics = results_data.get('i=0 (Baseline)')
        skip_metrics = results_data.get('i=1 (Skip Pointers)')
        
        if baseline_metrics and skip_metrics:
            print("\n📊 Analysis:")
            
            # Speed comparison
            speed_improvement = ((baseline_metrics['p95_latency_ms'] - skip_metrics['p95_latency_ms']) / 
                                baseline_metrics['p95_latency_ms'] * 100)
            if speed_improvement > 0:
                print(f"   • Skip pointers are {speed_improvement:.1f}% faster (lower latency)")
            else:
                print(f"   • Skip pointers are {abs(speed_improvement):.1f}% slower (higher latency)")
            
            # QPS comparison
            qps_improvement = ((skip_metrics['qps'] - baseline_metrics['qps']) / 
                              baseline_metrics['qps'] * 100)
            if qps_improvement > 0:
                print(f"   • Skip pointers achieve {qps_improvement:.1f}% higher throughput")
            else:
                print(f"   • Skip pointers achieve {abs(qps_improvement):.1f}% lower throughput")
            
            # Size overhead
            size_overhead = ((skip_metrics['size_mb'] - baseline_metrics['size_mb']) / 
                           baseline_metrics['size_mb'] * 100)
            print(f"   • Skip pointers add {size_overhead:.1f}% storage overhead")
            
            print(f"\n   💡 Skip pointers trade {size_overhead:.1f}% extra storage for")
            print(f"      {abs(speed_improvement):.1f}% {'faster' if speed_improvement > 0 else 'slower'} query processing")
    
    print("\n" + "="*80)
    print("✅ Skip Pointer Comparison Complete")
    print("="*80 + "\n")

if __name__ == '__main__':
    # Ensure directories exist
    INDEX_DUMP_DIR.mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    
    run_skip_pointer_comparison()