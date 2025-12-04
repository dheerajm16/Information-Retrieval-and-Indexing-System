# src/indexer_es.py

from elasticsearch import Elasticsearch, helpers
import time
import logging
from typing import Dict, List, Any

# --- Configuration ---
ES_HOST = "http://localhost:9200"
# This is now a default, but our functions will take a parameter
DEFAULT_INDEX_NAME = "esindex-v1.0" 

# Set up logging for output clarity
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def connect_to_es():
    """Initializes and tests connection to Elasticsearch, forcing insecure HTTP."""
    try:
        es = Elasticsearch(
            "http://localhost:9200", 
            verify_certs=False,
            ssl_show_warn=False
        )
        if not es.ping():
            raise ConnectionError(f"Failed to connect to Elasticsearch at {ES_HOST}")
        logger.info(f"✅ Successfully connected to Elasticsearch at {ES_HOST}")
        return es
    except Exception as e:
        logger.error(f"❌ Error connecting to ES: {e}")
        return None

def generate_es_actions(processed_corpus: Dict[str, List[str]], index_name: str):
    """
    Generates bulk API actions for a specific Elasticsearch index.
    """
    for doc_id, terms in processed_corpus.items(): 
        yield {
            "_index": index_name, # Use the provided index_name
            "_id": doc_id,
            "_source": {
                "doc_id": doc_id,
                "text_terms": " ".join(terms) 
            }
        }

def measure_es_baseline(processed_corpus: Dict[str, List[str]], index_name: str):
    """
    Core function: Creates the index, performs bulk indexing, 
    and measures Metric B (Indexing Throughput) and C (Index Size).
    
    Args:
        processed_corpus: The {doc_id: [terms]} dictionary.
        index_name: The name of the ES index to create/use (e.g., "esindex-v1.0-wiki").
    """
    es = connect_to_es()
    if not es:
        return None

    # --- 1. Index Management (Reset and Create) ---
    try:
        if es.indices.exists(index=index_name):
            es.indices.delete(index=index_name)
            logger.info(f"Deleted existing index: {index_name}")
    except Exception as e:
        logger.warning(f"Could not delete index (may not exist): {e}")
    
    mapping = {
        "mappings": {
            "properties": {
                "doc_id": {"type": "keyword"},
                "text_terms": {"type": "text"} 
            }
        }
    }
    es.indices.create(index=index_name, body=mapping)
    logger.info(f"Created new index: {index_name}")

    # --- 2. Metric B (Indexing Throughput) ---
    logger.info(f"Starting bulk indexing for {index_name}...")
    start_time = time.time()
    
    successes, errors = helpers.bulk(
        es,
        # Pass the index_name to the generator
        generate_es_actions(processed_corpus, index_name),
        chunk_size=5000,
        max_retries=3,
        refresh=True 
    )
    
    duration = time.time() - start_time
    total_docs = len(processed_corpus)
    
    logger.info(f"Indexing finished in {duration:.2f} seconds. Successful: {successes}, Errors: {len(errors)}")

    # Calculate and Output METRIC B
    indexing_throughput = total_docs / duration
    print(f"➡️ [METRIC B - {index_name}] Indexing Throughput: {indexing_throughput:.2f} docs/second")

    # --- 3. Metric C (Memory Footprint/Index Size) ---
    stats = es.indices.stats(index=index_name)
    store_size = stats['indices'][index_name]['primaries']['store']['size_in_bytes']
    store_size_mb = store_size / (1024 * 1024)
    
    # Calculate and Output METRIC C
    print(f"➡️ [METRIC C - {index_name}] Index Size on Disk: {store_size_mb:.2f} MB")
    
    return es

if __name__ == '__main__':
    # Simple test execution only
    dummy_corpus = {
        "D1": ["info", "retriev", "cours"],
        "D2": ["big", "data", "cours"],
    }
    measure_es_baseline(dummy_corpus, "test-index")