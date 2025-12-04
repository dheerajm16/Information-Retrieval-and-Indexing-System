# run_part1_separate.py
import os
import json
import nltk
from collections import Counter
from typing import List, Dict, Any

# --- Import Core Functionalities ---
try:
    from data_preprocessor import process_corpus, compute_term_frequencies 
    from analysis import (
        # plot_zipf_loglog, plot_top_n_frequencies, # No longer needed
        generate_zipf_data 
        # plot_zipf_linear # No longer needed
    )
    from indexer_es import measure_es_baseline
    from metrics import run_query_metrics, load_queries, QUERY_FILE
except ImportError as e:
    print(f"FATAL: Error importing module. Check file structure: {e}")
    exit()

# --- Configuration (Paths) ---
WIKI_INPUT_PATH = "dataset/wikipedia/wiki_100k.json"
NEWS_INPUT_PATH = "dataset/news/news_100k.json"

WIKI_INDEX_NAME = "esindex-v1.0-wiki"
NEWS_INDEX_NAME = "esindex-v1.0-news"

# --- 1. Data Loading (Single Dataset) ---

def load_single_dataset(file_path: str) -> List[Dict[str, Any]]:
    """Reads a single JSON document corpus from disk."""
    docs = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            docs = json.load(f)
            print(f"Loaded {len(docs):,} documents from {file_path}.")
    except FileNotFoundError:
        print(f"FATAL: File not found at {file_path}. Please run download_data.py")
    return docs

# --- 2. Utility Function for Raw Counts ---
# NOTE: This is still needed if you want to see the count, but we'll skip the call.
def get_raw_counts(docs: List[Dict[str, Any]]) -> Dict[str, int]:
    """Generates raw token counts (no preprocessing)."""
    print("Calculating raw token frequencies (before preprocessing)...")
    all_tokens_counter = Counter()
    for doc in docs:
        raw_text = doc.get('title', '') + " " + doc.get('text', '')
        tokens = [t for t in nltk.word_tokenize(raw_text.lower()) if t.isalnum()]
        all_tokens_counter.update(tokens)
    print(f"Found {len(all_tokens_counter):,} unique raw tokens.")
    return all_tokens_counter

# --- 3. Main Re-usable Pipeline Function ---

def run_baseline_for_dataset(dataset_name: str, file_path: str, index_name: str):
    """
    Runs the complete Part 1 baseline pipeline for a single dataset.
    """
    print(f"\n=========================================================")
    print(f"--- Activity 1: Running Baseline for {dataset_name} ---")
    print(f"=========================================================")
    
    # 1. Load Data
    all_raw_docs = load_single_dataset(file_path)
    if not all_raw_docs:
        print(f"No data loaded for {dataset_name}. Skipping.")
        return
    
    # 2. [ANALYSIS] Plotting (Raw) - SKIPPED
    print(f"\n--- Analysis ({dataset_name}): Plotting Raw Token Frequencies [SKIPPED] ---")
    # raw_counts = get_raw_counts(all_raw_docs)
    # raw_ranks, raw_freqs = generate_zipf_data(raw_counts)
    
    # --- PLOTS COMMENTED OUT ---
    # plot_top_n_frequencies(raw_counts, 30, 
    #     f"Top 30 Raw Tokens ({dataset_name})", 
    #     f"{dataset_name.lower()}_raw_top30")
    # plot_zipf_loglog(raw_ranks, raw_freqs, 
    #     f"Zipf's Law (Raw Tokens, {dataset_name}, Log-Log)", 
    #     f"{dataset_name.lower()}_raw_zipf_loglog")
    # plot_zipf_linear(raw_ranks, raw_freqs,
    #     f"Zipf's Law (Raw Tokens, {dataset_name}, Linear)",
    #     f"{dataset_name.lower()}_raw_zipf_linear")
    
    # 3. Run Preprocessing (Stopping, Stemming, etc.)
    print(f"\n--- Preprocessing ({dataset_name}) ---")
    final_processed_corpus = process_corpus(all_raw_docs)
    
    # AGGRESSIVE MEMORY CLEANUP
    del all_raw_docs
    # del raw_counts, raw_ranks, raw_freqs # No longer created
    print("Memory cleaned: Raw document structures released.")
    
    # 4. [ANALYSIS] Plotting (Processed) - SKIPPED
    print(f"\n--- Analysis ({dataset_name}): Plotting Processed Term Frequencies [SKIPPED] ---")
    # processed_counts = compute_term_frequencies(final_processed_corpus)
    # print(f"Found {len(processed_counts):,} unique processed terms (stems).")
    
    # processed_ranks, processed_freqs = generate_zipf_data(processed_counts)
    
    # --- PLOTS COMMENTED OUT ---
    # plot_top_n_frequencies(processed_counts, 30, 
    #     f"Top 30 Processed Terms ({dataset_name})", 
    #     f"{dataset_name.lower()}_processed_top30")
    # plot_zipf_loglog(processed_ranks, processed_freqs, 
    #     f"Zipf's Law (Processed Terms, {dataset_name}, Log-Log)", 
    #     f"{dataset_name.lower()}_processed_zipf_loglog")
    # plot_zipf_linear(processed_ranks, processed_freqs,
    #     f"Zipf's Law (Processed Terms, {dataset_name}, Linear)",
    #     f"{dataset_name.lower()}_processed_zipf_linear")
    
    # --- 5. Elasticsearch Indexing (Metrics B & C) ---
    print(f"\n--- Indexing ({dataset_name}) into {index_name} ---")
    
    es_client = measure_es_baseline(final_processed_corpus, index_name)
    
    # --- 6. Run Query Metrics (Metric A & D) ---
    if es_client:
        q_set = load_queries(QUERY_FILE)
        if q_set:
            print(f"\n--- Query Metrics ({dataset_name}) on {index_name} ---")
            run_query_metrics(es_client, index_name, q_set)
        else:
            print(f"WARNING: Could not load queries from {QUERY_FILE}. Skipping Metric A/B/D evaluation.")
    
    print(f"\n--- Baseline for {dataset_name} COMPLETE ---")

# --- Main Execution Block ---

if __name__ == "__main__":
    # os.makedirs("data", exist_ok=True) # No longer needed unless metrics save files
    
    # --- RUN FOR WIKIPEDIA ---
    run_baseline_for_dataset(
        dataset_name="WIKI",  # <-- Corrected from 'dataset_tame'
        file_path=WIKI_INPUT_PATH, 
        index_name=WIKI_INDEX_NAME
    )
    
    # --- RUN FOR NEWS ---
    run_baseline_for_dataset(
        dataset_name="NEWS", 
        file_path=NEWS_INPUT_PATH, 
        index_name=NEWS_INDEX_NAME
    )
    
    print("\n=========================================================")
    print("✅ Activity 1 (Separate Baselines) COMPLETE.")
    print("=========================================================")