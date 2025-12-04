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

# Import the corrected indexer
try:
    from indexer_self_v1z import SelfIndexV1z
except ImportError:
    print("FATAL: Cannot import SelfIndexV1z from indexer_self_v1z.py.")
    print("       Ensure the file exists and is correctly named.")
    exit(1)

# --- Configuration ---
WIKI_INPUT_PATH = Path("dataset/wikipedia/wiki_100k.json")
INDEX_DUMP_DIR = Path("index_dumps")
CHUNK_SIZE = 5000

# Index IDs
INDEX_ID_Z1 = "SelfIndex_i3d1c2qTo0"  # z=1 VarByte
INDEX_ID_Z2 = "SelfIndex_i3d1c3qTo0"  # z=2 zlib

NUM_QUERY_RUNS = 20

def load_data_in_chunks(
    file_path: Path = WIKI_INPUT_PATH, 
    chunk_size: int = CHUNK_SIZE
) -> Iterator[List[Dict[str, Any]]]:
    """
    Reads the raw JSON corpus and yields it in chunks.
    """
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
    """
    Measures query latency (Metric A) and throughput (Metric B).
    """
    print(f"\n{'='*70}")
    print(f"Measuring Query Performance: {index_label}")
    print(f"{'='*70}")
    
    all_latencies = []
    queries_executed = 0
    start_total_time = time.time()
    
    # Skip phrase queries (not supported in compressed index)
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

def run_phase_3_compression_comparison():
    """
    Main function: Builds and tests z=1 vs z=2 compression.
    """
    print("\n")
    print("="*80)
    print(" "*20 + "PHASE III: COMPRESSION COMPARISON")
    print(" "*25 + "(z=1 VarByte vs z=2 zlib)")
    print("="*80)
    
    # Load query set
    query_set = load_queries(QUERY_FILE)
    if not query_set:
        print("❌ FATAL: Could not load queries. Aborting.")
        return
    
    print(f"✅ Loaded {len(query_set)} test queries")
    
    results_data = {}
    
    # ==================== Build & Test z=1 (VarByte) ====================
    
    print("\n")
    print("="*80)
    print("BUILDING z=1 (VarByte Compression)")
    print("="*80)
    
    idx_z1 = None
    try:
        idx_z1 = SelfIndexV1z(z_version=1)
        raw_docs_generator_z1 = load_data_in_chunks(WIKI_INPUT_PATH, CHUNK_SIZE)
        
        # Build index (prints Metric B and C)
        idx_z1.create_index(index_id=idx_z1.index_id, files=raw_docs_generator_z1)
        
        del raw_docs_generator_z1
        gc.collect()
        
        # Measure query performance (Metric A/B)
        metrics_z1 = measure_query_latency(idx_z1, "z=1 (VarByte)", query_set)
        
        # Get index size (Metric C)
        z1_path = idx_z1.index_dir_path
        z1_size_mb = 0
        if z1_path.is_dir():
            try:
                z1_size_bytes = sum(f.stat().st_size for f in z1_path.glob('*.pkl'))
                z1_size_mb = z1_size_bytes / (1024 * 1024)
            except Exception:
                pass
        
        metrics_z1['size_mb'] = z1_size_mb
        results_data['z=1 (VarByte)'] = metrics_z1
    
    except Exception as e:
        print(f"\n❌ ERROR during z=1 build or test: {e}")
        import traceback
        traceback.print_exc()
        results_data['z=1 (VarByte)'] = None
    
    finally:
        if idx_z1:
            del idx_z1
            gc.collect()
    
    # ==================== Build & Test z=2 (zlib) ====================
    
    print("\n")
    print("="*80)
    print("BUILDING z=2 (zlib Compression)")
    print("="*80)
    
    idx_z2 = None
    try:
        idx_z2 = SelfIndexV1z(z_version=2)
        raw_docs_generator_z2 = load_data_in_chunks(WIKI_INPUT_PATH, CHUNK_SIZE)
        
        # Build index (prints Metric B and C)
        idx_z2.create_index(index_id=idx_z2.index_id, files=raw_docs_generator_z2)
        
        del raw_docs_generator_z2
        gc.collect()
        
        # Measure query performance (Metric A/B)
        metrics_z2 = measure_query_latency(idx_z2, "z=2 (zlib)", query_set)
        
        # Get index size (Metric C)
        z2_path = idx_z2.index_dir_path
        z2_size_mb = 0
        if z2_path.is_dir():
            try:
                z2_size_bytes = sum(f.stat().st_size for f in z2_path.glob('*.pkl'))
                z2_size_mb = z2_size_bytes / (1024 * 1024)
            except Exception:
                pass
        
        metrics_z2['size_mb'] = z2_size_mb
        results_data['z=2 (zlib)'] = metrics_z2
    
    except Exception as e:
        print(f"\n❌ ERROR during z=2 build or test: {e}")
        import traceback
        traceback.print_exc()
        results_data['z=2 (zlib)'] = None
    
    finally:
        if idx_z2:
            del idx_z2
            gc.collect()
    
    # ==================== Comparison Summary ====================
    
    print("\n")
    print("="*80)
    print(" "*25 + "PHASE III SUMMARY")
    print(" "*15 + "Compression Comparison (Metrics A, B, C)")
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
        z1_metrics = results_data.get('z=1 (VarByte)')
        z2_metrics = results_data.get('z=2 (zlib)')
        
        if z1_metrics and z2_metrics:
            print("\n📊 Analysis:")
            
            # Size comparison
            size_diff_pct = ((z2_metrics['size_mb'] - z1_metrics['size_mb']) / 
                            z1_metrics['size_mb'] * 100)
            if size_diff_pct > 0:
                print(f"   • VarByte is {abs(size_diff_pct):.1f}% smaller than zlib")
            else:
                print(f"   • zlib is {abs(size_diff_pct):.1f}% smaller than VarByte")
            
            # Speed comparison
            speed_diff_pct = ((z1_metrics['qps'] - z2_metrics['qps']) / 
                             z2_metrics['qps'] * 100)
            if speed_diff_pct > 0:
                print(f"   • VarByte is {abs(speed_diff_pct):.1f}% faster than zlib")
            else:
                print(f"   • zlib is {abs(speed_diff_pct):.1f}% faster than VarByte")
    
    print("\n" + "="*80)
    print("✅ Phase III Complete")
    print("="*80 + "\n")

if __name__ == '__main__':
    # Ensure directories exist
    INDEX_DUMP_DIR.mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    
    run_phase_3_compression_comparison()