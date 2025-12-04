import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from typing import List, Dict, Any

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    print("NLTK data (punkt, stopwords) not found. Downloading...")
    nltk.download('punkt')
    nltk.download('stopwords')
    
# Initialize NLTK components once for efficiency
STOP_WORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()

# --- Core Preprocessing Functions ---

def clean_text(text: str) -> str:
    """
    Performs initial cleaning: removes HTML/XML tags, converts to lowercase, 
    and handles punctuation/special symbols.
    """
    if not text:
        return ""
    
    # 1. Remove HTML/XML tags (Essential for Wiki/News data)
    # This uses a simple regex to strip anything that looks like an HTML/XML tag
    clean_text = re.sub(r'<[^>]+>', ' ', text)
    
    # 2. Convert to lowercase
    clean_text = clean_text.lower()
    
    # 3. Remove punctuation and non-alphanumeric characters, replacing them with a single space.
    clean_text = re.sub(r'[^\w\s]', ' ', clean_text)
    
    # 4. Remove extra whitespace
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()
    
    return clean_text

def preprocess(text: str) -> List[str]:
    """
    Performs the full preprocessing pipeline: cleaning, tokenization, stopping, and stemming.
    
    Returns:
        A list of processed terms (stems).
    """
    if not text:
        return []

    # 1. Clean and Tokenize
    cleaned_text = clean_text(text)
    tokens = word_tokenize(cleaned_text)

    # 2. Filtering and Stemming
    terms = []
    for token in tokens:
        
        if not token.isalpha():
            continue
            
        # Stop Word Removal
        if token in STOP_WORDS:
            continue
        
        # Stemming (reducing word to its base or root form)
        stemmed_term = STEMMER.stem(token)
        terms.append(stemmed_term)
        
    return terms

# --- Corpus Processing Function ---

def process_corpus(documents: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    Processes all documents in the corpus.
    
    Args:
        documents: A list of document dictionaries, each containing 'doc_id', 'title', and 'text'.
        
    Returns:
        A dictionary mapping {doc_id: list_of_stemmed_terms}.
    """
    processed_corpus = {}
    total_docs = len(documents)
    print(f"Applying preprocessing pipeline to {total_docs:,} documents...")
    
    # Use enumerate for tracking progress
    for i, doc in enumerate(documents):
        doc_id = doc.get('doc_id')
        title = doc.get('title', '')
        text = doc.get('text', '')
        
        # Concatenate title and text, as both contribute to the document's content
        full_text = title + " " + text
        
        terms = preprocess(full_text)
        
        if doc_id:
            processed_corpus[doc_id] = terms
        
        # Optional: Print progress every 10,000 documents
        if (i + 1) % 10000 == 0:
            print(f"    Processed {i + 1:,} documents...")
            
    print(f"Preprocessing complete. Total documents processed: {len(processed_corpus):,}")
    return processed_corpus

# --- Utility Function for Analysis (Term Frequency) ---

def compute_term_frequencies(processed_corpus: Dict[str, List[str]]) -> Dict[str, int]:
    """Computes the total frequency of every unique term across the corpus."""
    term_counts = {}
    
    for terms in processed_corpus.values():
        for term in terms:
            term_counts[term] = term_counts.get(term, 0) + 1
            
    return term_counts
    
