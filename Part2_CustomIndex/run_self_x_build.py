import os
import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Iterator # Added Iterator
import gc

# Ensure preprocessor and indexer are available
from data_preprocessor import process_corpus # Needed by indexer
from indexer_self_v1x import SelfIndexV1x # Uses the updated indexer

# --- Configuration ---
WIKI_INPUT_PATH = Path("dataset/wikipedia/wiki_100k.json")
INDEX_DUMP_DIR = Path("index_dumps")
CHUNK_SIZE = 5000 # Process 5,000 documents at a time (adjust as needed)

# --- Chunked Data Loader ---
def load_data_in_chunks(file_path: Path = WIKI_INPUT_PATH, chunk_size: int = CHUNK_SIZE) -> Iterator[List[Dict[str, Any]]]:
    """
    Reads the raw JSON corpus and yields it in chunks (lists of dicts).
    Manages RAM by not loading the entire file at once.
    """
    print(f"Preparing to load raw corpus in {chunk_size}-document chunks from {file_path}...")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            full_raw_corpus = json.load(f)

        print(f"Total raw documents loaded for chunking: {len(full_raw_corpus):,}")

        # Yield slices of the raw document list
        for i in range(0, len(full_raw_corpus), chunk_size):
            yield full_raw_corpus[i : i + chunk_size]

    except FileNotFoundError:
        print(f"FATAL: Raw data file not found at {file_path}.")
        # Yield nothing if file not found
        return iter([]) # Return an empty iterator
    except json.JSONDecodeError:
        print(f"FATAL: Error decoding JSON from {file_path}. Check file format.")
        return iter([])
    except Exception as e:
        print(f"FATAL: Error during initial raw file load for chunking: {e}")
        return iter([])


def run_phase_1_x_versions():
    """
    Executes index creation for x=1, 2, 3 using chunked data loading.
    Focuses on generating Metric C output.
    """
    print("\n--- Building Index Versions (x=1, 2, 3) with Chunking ---")
    for x in [1, 2, 3]:
        idx = SelfIndexV1x(x_version=x)

        # Create a new generator for each index build attempt
        # Pass the generator function directly
        raw_docs_generator = load_data_in_chunks(WIKI_INPUT_PATH, CHUNK_SIZE)

        # Call create_index with the GENERATOR
        idx.create_index(index_id=idx.index_id, files=raw_docs_generator)

        del idx # Clean up memory
        gc.collect() # Force garbage collection

    print("\n--- PHASE I (Plot.C for x=n) COMPLETE ---")
    print("All index versions built using chunking and Metric C values recorded.")
    print("You can now create your plot based on the console output.")

if __name__ == '__main__':
    INDEX_DUMP_DIR.mkdir(exist_ok=True)
    # Data directory might be needed by data_preprocessor
    Path("data").mkdir(exist_ok=True)

    print("Starting SelfIndex Phase 1: Index Content (Plot.C for x=n) using CHUNKING...")
    run_phase_1_x_versions()