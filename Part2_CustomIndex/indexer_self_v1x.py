import pickle
import os
import time
import json
from typing import Dict, List, Tuple, Any, Iterable, Iterator, Set, Union
from collections import defaultdict
from pathlib import Path
from math import log10
import shutil
import gc

# --- Core Imports ---
from index_base import IndexBase, IndexInfo, DataStore, Compression, QueryProc, Optimizations
# --- USE OUR CUSTOM PARSER ---
from query_parser import QueryParser, QueryNode 
from data_preprocessor import process_corpus, preprocess 

# --- Configuration ---
INDEX_DUMP_DIR = Path("index_dumps")

class SelfIndexV1x(IndexBase):
    """
    Implements SelfIndex-v1.x.1.T.0 (x=1, 2, 3) using the custom QueryParser.
    Uses chunked build and memory fixes.
    """
    def __init__(self, x_version: int):
        info_enum = {1: 'BOOLEAN', 2: 'WORDCOUNT', 3: 'TFIDF'}.get(x_version, 'BOOLEAN')
        super().__init__(
            core='SelfIndex', info=info_enum, dstore='CUSTOM',
            compr='NONE', qproc='TERMatat', optim='Null'
        )
        self.x_version = x_version
        self.index_id = self.identifier_short
        self.index_dir_path = INDEX_DUMP_DIR / self.index_id
        self.index: Dict[str, Dict[str, Tuple[int, List[int]]]] = defaultdict(dict)
        self.doc_lengths: Dict[str, int] = {}
        self.doc_count = 0
        self.df: Dict[str, int] = defaultdict(int)
        # --- Initialize the Custom Parser ---
        self.parser = QueryParser()
        # -----------------------------------
        print(f"Initialized empty index builder with custom parser: {self.identifier_short}")

    # --- Indexing (CHUNKED - No changes) ---
    def create_index(self, index_id: str, files: Iterator[List[Dict[str, Any]]]) -> None:
        # (Implementation remains the same as the working chunked version)
        print(f"\nBuilding {self.index_id} (x={self.x_version})..."); start_time_total = time.time(); docs_processed_total = 0
        for chunk_num, raw_docs_chunk in enumerate(files):
            chunk_start_time = time.time(); print(f"  Processing chunk {chunk_num + 1} ({len(raw_docs_chunk)} docs)...")
            processed_chunk = process_corpus(raw_docs_chunk); docs_in_chunk = len(processed_chunk); docs_processed_total += docs_in_chunk
            for doc_id, terms in processed_chunk.items():
                self.doc_lengths[doc_id] = len(terms); doc_tf_map = defaultdict(lambda: (0, []))
                for position, term in enumerate(terms): tf, positions = doc_tf_map[term]; positions.append(position); doc_tf_map[term] = (tf + 1, positions)
                for term, (tf, positions) in doc_tf_map.items(): self.index[term][doc_id] = (tf, positions)
            chunk_duration = time.time() - chunk_start_time; print(f"  ... Chunk {chunk_num + 1} processed in {chunk_duration:.2f}s.")
            del raw_docs_chunk, processed_chunk; gc.collect()
        self.doc_count = docs_processed_total; print(f"\nTotal documents processed: {self.doc_count}"); print("Calculating document frequencies (if needed)...")
        if self.x_version >= 3:
            for term, postings in self.index.items(): self.df[term] = len(postings)
        total_duration = time.time() - start_time_total; write_tp = self.doc_count / total_duration if total_duration > 0 else float('inf')
        print(f"Full index structure built in {total_duration:.2f} seconds."); print(f"➡️ Metric B (Overall Write T/P): {write_tp:.2f} docs/second")
        self.persist_index()

    # --- Persistence (Chunked, Memory Fix - No changes) ---
    def persist_index(self):
        # (Implementation remains the same)
        self.index_dir_path.mkdir(parents=True, exist_ok=True); total_size_bytes = 0; print(f"Persisting index components to directory {self.index_dir_path}...")
        try:
            index_path = self.index_dir_path / "index.pkl"; print("  Saving main index...");
            with open(index_path, 'wb') as f: pickle.dump(self.index, f) # Save defaultdict
            total_size_bytes += index_path.stat().st_size; print(f"  ... Main index saved ({index_path.stat().st_size / (1024*1024):.2f} MB)")
            metadata = {'doc_lengths': self.doc_lengths, 'doc_count': self.doc_count, 'df': dict(self.df) if self.df else {}, 'version': self.x_version } # Convert df for saving
            meta_path = self.index_dir_path / "metadata.pkl"; print("  Saving metadata...")
            with open(meta_path, 'wb') as f: pickle.dump(metadata, f)
            total_size_bytes += meta_path.stat().st_size; print(f"  ... Metadata saved ({meta_path.stat().st_size / (1024*1024):.2f} MB)")
            size_mb = total_size_bytes / (1024 * 1024); print(f"Index successfully persisted (chunked)."); print(f"➡️ Metric C (Total Index Size): {size_mb:.2f} MB")
        except Exception as e:
            print(f"Error persisting index components: {e}")
            if self.index_dir_path.exists(): shutil.rmtree(self.index_dir_path)

    # --- Loading (Chunked, @classmethod - No changes) ---
    @classmethod
    def load_index(cls, index_id: str):
        """Loads index components from the dedicated directory."""
        # (Implementation remains the same)
        try: x_version = int(index_id.split('_i')[1][0])
        except (IndexError, ValueError): print(f"Invalid index_id format: {index_id}"); return None
        instance = cls(x_version)
        index_dir = instance.index_dir_path
        index_file = index_dir / "index.pkl"; meta_file = index_dir / "metadata.pkl"
        if index_dir.is_dir() and index_file.exists() and meta_file.exists():
            try:
                print(f"Loading index components from {index_dir}...")
                print("  Loading main index...");
                with open(index_file, 'rb') as f: instance.index.update(pickle.load(f))
                print("  Loading metadata...");
                with open(meta_file, 'rb') as f:
                    metadata = pickle.load(f)
                    instance.doc_lengths = metadata['doc_lengths']
                    instance.doc_count = metadata['doc_count']
                    instance.df.update(metadata.get('df', defaultdict(int))) # Load into defaultdict
                print(f"✅ Index {index_id} loaded successfully (v{instance.x_version}).")
                return instance
            except Exception as e: print(f"Error loading index components: {e}")
        else: print(f"Error: Index directory or files not found: {index_dir}")
        return None

    # --- Query Execution (Using Custom Parser) ---
    def query(self, query_str: str) -> str:
        """
        Queries the loaded index using the custom QueryParser and AST executor.
        """
        query_start_time = time.time()
        try:
            # 1. Parse query string using the custom QueryParser
            ast: QueryNode = self.parser.build_ast(query_str) # Use the instance parser
            if ast is None:
                print(f"Query Parse Error for: '{query_str}'")
                return json.dumps({"error": "Query Parse Error"})

            # 2. Execute the AST
            all_docs = set(self.doc_lengths.keys())
            matching_docs = self._execute_ast(ast, all_docs) # Use the AST executor for QueryNode

            # 3. Rank results (if applicable)
            if self.x_version == 1:
                 results = sorted(list(matching_docs)) # Boolean: sorted doc IDs
            else: # x=2 (WordCount) or x=3 (TF-IDF)
                 query_terms_processed = self._get_terms_from_ast(ast) # Get terms from AST
                 ranked_results = self._rank_results(matching_docs, query_terms_processed)
                 results = [[doc_id, score] for doc_id, score in ranked_results[:100]] # Top 100

            # 4. Format and return
            latency_ms = (time.time() - query_start_time) * 1000
            # print(f"Query '{query_str}' -> {len(results)} results ({latency_ms:.2f} ms)") # Optional
            return json.dumps(results)

        except Exception as e:
            print(f"Query Execution Error for '{query_str}': {e}")
            # import traceback; traceback.print_exc() # Uncomment for traceback
            return json.dumps({"error": f"Query Execution Error: {e}"})


    # --- AST Execution Helpers (Using QueryNode) ---
    def _execute_ast(self, node: QueryNode, all_docs: Set[str]) -> Set[str]:
        """Recursively walks the AST (QueryNode tree) to retrieve matching docIDs."""
        # --- Base Cases ---
        if node.operator == 'TERM': return self._get_doc_set(node.left)
        if node.operator == 'PHRASE':
             phrase_terms = [t for t in preprocess(node.left) if t];
             if not phrase_terms: return set(); return self._execute_phrase(phrase_terms)
        # --- Recursive Cases ---
        if node.operator == 'NOT':
            if node.left is None: return set(); left_set = self._execute_ast(node.left, all_docs); return all_docs.difference(left_set)
        # --- Binary ---
        if node.left is None or node.right is None: return set()
        left_set = self._execute_ast(node.left, all_docs); right_set = self._execute_ast(node.right, all_docs)
        if node.operator == 'AND': return left_set.intersection(right_set)
        if node.operator == 'OR': return left_set.union(right_set)
        print(f"Warning: Unknown AST operator '{node.operator}'"); return set()

    # --- (Helper methods _get_doc_set, _execute_phrase remain the same) ---
    def _get_doc_set(self, term: str) -> Set[str]:
        processed_terms = preprocess(term);
        if not processed_terms: return set()
        return set(self.index.get(processed_terms[0], {}).keys())
    def _execute_phrase(self, terms: List[str]) -> Set[str]:
        if not terms: return set(); first_term=terms[0]; first_term_postings=self.index.get(first_term,{})
        if not first_term_postings: return set(); candidate_docs=set(first_term_postings.keys())
        for term in terms[1:]: docs_with_term=set(self.index.get(term,{}).keys()); candidate_docs.intersection_update(docs_with_term);
        if not candidate_docs: return set(); result_docs=set()
        for doc_id in candidate_docs:
            try:
                start_positions=first_term_postings[doc_id][1]; other_term_positions={}; valid_doc=True
                for i in range(1,len(terms)): posting_i=self.index.get(terms[i],{}).get(doc_id);
                if not posting_i: valid_doc=False; break; other_term_positions[i]=set(posting_i[1])
                if not valid_doc: continue
                for pos1 in start_positions:
                    match=True
                    for i in range(1,len(terms)):
                        if(pos1+i) not in other_term_positions[i]: match=False; break
                    if match: result_docs.add(doc_id); break
            except(KeyError,IndexError) as e: print(f"Warning: Data inconsistency phrase check doc '{doc_id}', terms {terms}. Error: {e}"); continue
        return result_docs

    # --- Ranking Helpers (No changes) ---
    def _get_terms_from_ast(self, node: QueryNode) -> List[str]:
        terms = set()
        def traverse(n):
            if not n: return # Base case for recursion
            if n.operator == 'TERM': processed = preprocess(n.left); terms.add(processed[0]) if processed else None
            elif n.operator == 'PHRASE': processed = [s for s in preprocess(n.left) if s]; terms.update(processed)
            elif n.operator in ('AND', 'OR', 'NOT'): traverse(n.left); traverse(n.right) # Recurse
        traverse(node); return list(terms)
    def _rank_results(self, doc_ids: Set[str], query_terms: List[str]) -> List[Tuple[str, float]]:
        ranked_results = [(doc_id, sum(self.get_score(doc_id, term) for term in query_terms)) for doc_id in doc_ids]
        ranked_results = [r for r in ranked_results if r[1] > 0]; return sorted(ranked_results, key=lambda x: (-x[1], x[0]))
    def get_score(self, doc_id: str, term: str) -> float:
        """Calculates score based on x_version (TF or TF-IDF) with added debug print."""
        # Ensure term is valid
        if not term or not isinstance(term, str):
            # print(f"Warning: Invalid term '{term}' passed to get_score.")
            return 0.0

        posting = self.index.get(term, {}).get(doc_id)

        tf = 0 # Initialize tf BEFORE try block

        if posting is None:
             # Term not found in this document for this term
             pass # tf remains 0
        else:
             try:
                 # Ensure posting is a tuple/list and has at least one element
                 if isinstance(posting, (list, tuple)) and len(posting) >= 1:
                      # Check if the first element is numeric
                      if isinstance(posting[0], (int, float)):
                           tf = posting[0] # Assign TF here
                      else:
                           print(f"DEBUG: Non-numeric TF! Term='{term}', Doc='{doc_id}', Posting='{posting}'")
                           # tf remains 0
                 else:
                      print(f"DEBUG: Unexpected posting format! Term='{term}', Doc='{doc_id}', Posting='{posting}'")
                      # tf remains 0
             except Exception as e:
                  print(f"DEBUG: Error extracting TF! Term='{term}', Doc='{doc_id}', Posting='{posting}', Error='{e}'")
                  tf = 0 # Ensure tf is 0 if extraction fails

        # --- Score Calculation (tf should always be defined now) ---
        if self.x_version == 1:
            return 1.0 if tf > 0 else 0.0

        if self.x_version == 2:
            return float(tf)

        if self.x_version == 3: # TF-IDF
            if tf <= 0: return 0.0 # Return early if tf is 0
            df_term = self.df.get(term, 0)
            if df_term <= 0 or self.doc_count <= 0: return 0.0
            if df_term > self.doc_count: df_term = self.doc_count # Clamp DF

            tf_weight = 1 + log10(tf)
            idf_weight = log10((self.doc_count + 1) / (df_term + 1)) # Smoothed
            return tf_weight * idf_weight

        return 0.0 # Fallback

    # --- Abstract Method Implementations (No changes) ---
    def delete_index(self, index_id: str) -> None:
        if self.index_dir_path.exists() and self.index_dir_path.is_dir(): shutil.rmtree(self.index_dir_path); print(f"Index directory {self.index_id} deleted.")
        else: print(f"Index directory not found: {self.index_dir_path}")
    def update_index(self, index_id: str, remove_files: Iterable[tuple[str, str]], add_files: Iterable[tuple[str, str]]) -> None: raise NotImplementedError("Static index")
    @staticmethod
    def list_indices() -> Iterable[str]:
        if not INDEX_DUMP_DIR.exists(): return []; return [d.name for d in INDEX_DUMP_DIR.iterdir() if d.is_dir() and d.name.startswith("SelfIndex_")]
    def list_indexed_files(self, index_id: str) -> Iterable[str]:
        if not self.doc_lengths: print("Warning: Index not loaded."); return []; return list(self.doc_lengths.keys())