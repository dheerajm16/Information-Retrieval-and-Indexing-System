# download_data.py
import os
import json
import pandas as pd
from datasets import load_dataset
from datasets import disable_caching 

# --- Configuration ---
WIKI_DOCS_LIMIT = 100_000
NEWS_DOCS_LIMIT = 100_000 
WIKI_OUTPUT_PATH = "dataset/wikipedia/wiki_100k.json"
NEWS_OUTPUT_PATH = "dataset/news/news_100k.json" 

# --- Helper Functions ---

def create_directory_if_not_exists(file_path):
    """Ensures the parent directory for the output file exists."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

def load_and_save_wiki_data():
    """
    Loads 100k English Wikipedia documents and saves them locally.
    Uses the modern 'wikimedia/wikipedia' dataset name.
    """
    print(f"--- 1. Loading and saving {WIKI_DOCS_LIMIT:,} Wikipedia documents ---")
    
    create_directory_if_not_exists(WIKI_OUTPUT_PATH)
    
    DATASET_NAME = "wikimedia/wikipedia" 
    SUBSET_NAME = "20231101.en"
    
    try:
        wiki_data_stream = load_dataset(
            DATASET_NAME, 
            SUBSET_NAME, 
            split="train", 
            streaming=True
        )
        
        documents = []
        print(f"    Starting download from '{DATASET_NAME}'...")
        
        for i, doc in enumerate(wiki_data_stream):
            if i >= WIKI_DOCS_LIMIT:
                break
            documents.append({
                'doc_id': f"WIKI_{i}", 
                'title': doc.get('title', ''),
                'text': doc.get('text', '')
            })

        with open(WIKI_OUTPUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(documents, f, ensure_ascii=False, indent=2)

        print(f"✅ Saved {len(documents):,} Wikipedia documents to {WIKI_OUTPUT_PATH}")
        return len(documents)

    except Exception as e:
        print(f"❌ Error loading Wikipedia data: {e}")
        print("HINT: Try clearing the Hugging Face cache manually via 'huggingface-cli delete-cache'")
        return 0

def load_and_save_news_data():
    """
    Loads 100k News documents using a public placeholder (cnn_dailymail).
    """
    print(f"\n--- 2. Loading and saving {NEWS_DOCS_LIMIT:,} News documents (Using Placeholder Data) ---")

    create_directory_if_not_exists(NEWS_OUTPUT_PATH)
    
    try:
        # Placeholder: Using 'cnn_dailymail' for simulation
        news_data_stream = load_dataset(
            "cnn_dailymail", 
            "3.0.0", 
            split="train", 
            streaming=True
        )
        
        documents = []
        print(f"    Starting download from 'cnn_dailymail' placeholder...")
        for i, doc in enumerate(news_data_stream):
            if i >= NEWS_DOCS_LIMIT:
                break
            documents.append({
                'doc_id': f"NEWS_{i}", 
                'title': doc.get('article', '').split('\n')[0][:100], 
                'text': doc.get('article', ''),
                'summary': doc.get('highlights', '')
            })

        with open(NEWS_OUTPUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(documents, f, ensure_ascii=False, indent=2)
            
        print(f"✅ Saved {len(documents):,} placeholder News documents to {NEWS_OUTPUT_PATH}")
        print("🚨 REMINDER: Replace this placeholder logic with your specific webz.io data loader later.")
        return len(documents)

    except Exception as e:
        print(f"❌ Error loading News data (Placeholder): {e}")
        return 0

# --- Main Execution ---

if __name__ == "__main__":
    
    wiki_count = load_and_save_wiki_data()
    news_count = load_and_save_news_data()
    
    total_count = wiki_count + news_count
    
    print(f"\n=======================================================")
    if total_count == (WIKI_DOCS_LIMIT + NEWS_DOCS_LIMIT):
        print(f"🎉 SUCCESS! Total Documents Loaded: {total_count:,}")
        print("The data is ready for the Preprocessing & Analysis phase.")
    else:
        print(f"⚠️ ATTENTION: Only {total_count:,} documents were loaded.")
        print("Please resolve any errors before proceeding.")
    print(f"=======================================================")