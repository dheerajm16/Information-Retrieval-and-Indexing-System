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
import heapq

# --- Core Imports ---
from index_base import IndexBase, IndexInfo, DataStore, Compression, QueryProc, Optimizations
from query_parser import QueryParser, QueryNode
from data_preprocessor import process_corpus, preprocess

# --- Configuration ---
INDEX_DUMP_DIR = Path("index_dumps")


class SelfIndexV1q(IndexBase):
    """
    Implements query processing with Term-at-a-Time (TAAT) or Document-at-a-Time (DAAT).
    Two variants:
    - q=T (TAAT): Process all documents for one term, then next term
    - q=D (DAAT): Process all terms for one document, then next document
    
    This implementation uses TF-IDF (x=3) for meaningful ranking comparisons.
    """
    def __init__(self, qproc_type: str = 'T', optim: str = 'Null'):
        """
        Initialize with query processing type.
        
        Args:
            qproc_type: 'T' for TAAT, 'D' for DAAT
            optim: 'Null' or specific optimization code
        """
        assert qproc_type in ['T', 'D'], "qproc_type must be 'T' (TAAT) or 'D' (DAAT)"
        
        qproc_enum = 'TERMatat' if qproc_type == 'T' else 'DOCatat'
        optim_enum = 'Null' if optim == 'Null' else optim
        
        super().__init__(
            core='SelfIndex',
            info='TFIDF',           # x=3 for ranking
            dstore='CUSTOM',        # d=1
            compr='NONE',           # c=1
            qproc=qproc_enum,       # q=T or q=D
            optim=optim_enum        # o=0 or specific
        )
        
        self.qproc_type = qproc_type
        self.x_version = 3  # TF-IDF
        self.index_id = self.identifier_short
        self.index_dir_path = INDEX_DUMP_DIR / self.index_id
        
        # Index structure: {term: {doc_id: (tf, [positions])}}
        self.index: Dict[str, Dict[str, Tuple[int, List[int]]]] = defaultdict(dict)
        
        # Metadata
        self.doc_lengths: Dict[str, int] = {}
        self.doc_count = 0
        self.df: Dict[str, int] = defaultdict(int)
        
        # Query parser
        self.parser = QueryParser()
        
        print(f"Initialized {'TAAT' if qproc_type == 'T' else 'DAAT'} Index: {self.identifier_short}")
    
    # ==================== INDEXING ====================
    
    def create_index(self, index_id: str, files: Iterator[List[Dict[str, Any]]]) -> None:
        """Creates index (same as x=3 baseline)."""
        print(f"\n{'='*70}")
        print(f"Building {'TAAT' if self.qproc_type == 'T' else 'DAAT'} Index: {self.index_id}")
        print(f"{'='*70}")
        
        start_time_total = time.time()
        docs_processed_total = 0
        
        # Process chunks
        for chunk_num, raw_docs_chunk in enumerate(files):
            chunk_start_time = time.time()
            print(f"\n  📦 Processing chunk {chunk_num + 1} ({len(raw_docs_chunk):,} docs)...")
            
            processed_chunk = process_corpus(raw_docs_chunk)
            docs_in_chunk = len(processed_chunk)
            docs_processed_total += docs_in_chunk
            
            for doc_id, terms in processed_chunk.items():
                self.doc_lengths[doc_id] = len(terms)
                
                # Build TF and positions
                doc_tf_map = defaultdict(lambda: (0, []))
                for position, term in enumerate(terms):
                    tf, positions = doc_tf_map[term]
                    positions.append(position)
                    doc_tf_map[term] = (tf + 1, positions)
                
                for term, (tf, positions) in doc_tf_map.items():
                    self.index[term][doc_id] = (tf, positions)
            
            chunk_duration = time.time() - chunk_start_time
            print(f"     ✓ Chunk {chunk_num + 1} processed in {chunk_duration:.2f}s")
            
            del raw_docs_chunk, processed_chunk
            gc.collect()
        
        self.doc_count = docs_processed_total
        print(f"\n  📊 Total documents processed: {self.doc_count:,}")
        
        # Calculate document frequencies
        print(f"\n  📈 Calculating document frequencies...")
        for term, postings in self.index.items():
            self.df[term] = len(postings)
        
        # Calculate metrics
        total_duration = time.time() - start_time_total
        write_tp = self.doc_count / total_duration if total_duration > 0 else float('inf')
        
        print(f"\n  ⏱️  Build Time: {total_duration:.2f} seconds")
        print(f"  ➡️  Metric B (Write Throughput): {write_tp:.2f} docs/second")
        
        # Persist to disk
        self.persist_index()
    
    # ==================== PERSISTENCE ====================
    
    def persist_index(self):
        """Saves index to disk."""
        self.index_dir_path.mkdir(parents=True, exist_ok=True)
        total_size_bytes = 0
        
        print(f"\n  💾 Persisting index to {self.index_dir_path}...")
        
        try:
            # Save main index
            index_path = self.index_dir_path / "index.pkl"
            print(f"     Saving main index...")
            with open(index_path, 'wb') as f:
                pickle.dump(self.index, f)
            
            index_size = index_path.stat().st_size
            total_size_bytes += index_size
            print(f"     ✓ Main index saved ({index_size / (1024*1024):.2f} MB)")
            
            # Save metadata
            metadata = {
                'doc_lengths': self.doc_lengths,
                'doc_count': self.doc_count,
                'df': dict(self.df),
                'version': self.x_version,
                'qproc_type': self.qproc_type
            }
            
            meta_path = self.index_dir_path / "metadata.pkl"
            print(f"     Saving metadata...")
            with open(meta_path, 'wb') as f:
                pickle.dump(metadata, f)
            
            meta_size = meta_path.stat().st_size
            total_size_bytes += meta_size
            print(f"     ✓ Metadata saved ({meta_size / (1024*1024):.2f} MB)")
            
            # Report Metric C
            size_mb = total_size_bytes / (1024 * 1024)
            print(f"\n  ➡️  Metric C (Total Index Size): {size_mb:.2f} MB")
            print(f"  {'='*70}\n")
            
        except Exception as e:
            print(f"  ❌ Error persisting index: {e}")
            if self.index_dir_path.exists():
                shutil.rmtree(self.index_dir_path)
            raise
    
    @classmethod
    def load_index(cls, index_id: str, qproc_type: str = None):
        """Loads index from disk."""
        print(f"\n{'='*70}")
        print(f"Loading Index: {index_id}")
        print(f"{'='*70}")
        
        # Infer qproc_type from index_id if not provided
        if qproc_type is None:
            qproc_type = 'T' if 'qT' in index_id else 'D'
        
        instance = cls(qproc_type=qproc_type)
        index_dir = instance.index_dir_path
        
        index_file = index_dir / "index.pkl"
        meta_file = index_dir / "metadata.pkl"
        
        if not index_dir.is_dir():
            print(f"  ❌ Index directory not found: {index_dir}")
            return None
        
        if not all([index_file.exists(), meta_file.exists()]):
            print(f"  ❌ Required files not found in {index_dir}")
            return None
        
        try:
            # Load main index
            print(f"  📂 Loading main index...")
            with open(index_file, 'rb') as f:
                instance.index.update(pickle.load(f))
            print(f"     ✓ Loaded {len(instance.index):,} terms")
            
            # Load metadata
            print(f"  📂 Loading metadata...")
            with open(meta_file, 'rb') as f:
                metadata = pickle.load(f)
            
            instance.doc_lengths = metadata['doc_lengths']
            instance.doc_count = metadata['doc_count']
            instance.df.update(metadata.get('df', {}))
            
            print(f"     ✓ Loaded metadata for {instance.doc_count:,} documents")
            print(f"  ✅ Index loaded successfully")
            print(f"{'='*70}\n")
            
            return instance
            
        except Exception as e:
            print(f"  ❌ Error loading index: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    # ==================== QUERY EXECUTION ====================
    
    def query(self, query_str: str) -> str:
        """Executes query using TAAT or DAAT."""
        query_start_time = time.time()
        
        try:
            # Parse query
            ast = self.parser.build_ast(query_str)
            if ast is None:
                return json.dumps({"error": "Query Parse Error"})
            
            # Get query terms
            query_terms = self._get_terms_from_ast(ast)
            
            if not query_terms:
                return json.dumps([])
            
            # Execute AST for boolean filtering
            all_doc_ids = set(self.doc_lengths.keys())
            matching_docs = self._execute_ast(ast, all_doc_ids)
            
            if not matching_docs:
                return json.dumps([])
            
            # Rank using TAAT or DAAT
            if self.qproc_type == 'T':
                ranked_results = self._rank_taat(matching_docs, query_terms)
            else:  # DAAT
                ranked_results = self._rank_daat(matching_docs, query_terms)
            
            # Return top 100
            results = [[doc_id, score] for doc_id, score in ranked_results[:100]]
            
            return json.dumps(results)
            
        except Exception as e:
            print(f"  ⚠️  Query error for '{query_str}': {e}")
            return json.dumps({"error": f"Query Execution Error: {e}"})
    
    def _rank_taat(self, doc_ids: Set[str], query_terms: List[str]) -> List[Tuple[str, float]]:
        """
        Term-at-a-Time (TAAT) ranking.
        Process all documents for one term, accumulate scores, then move to next term.
        """
        # Accumulator for document scores
        doc_scores: Dict[str, float] = defaultdict(float)
        
        # Process one term at a time
        for term in query_terms:
            postings = self.index.get(term, {})
            df_term = self.df.get(term, 0)
            
            if df_term == 0:
                continue
            
            # Calculate IDF once per term
            idf = log10((self.doc_count + 1) / (df_term + 1))
            
            # Process all documents for this term
            for doc_id in doc_ids:
                if doc_id in postings:
                    tf = postings[doc_id][0]
                    tf_weight = 1 + log10(tf) if tf > 0 else 0
                    score = tf_weight * idf
                    doc_scores[doc_id] += score
        
        # Convert to list and sort
        ranked_results = [(doc_id, score) for doc_id, score in doc_scores.items() if score > 0]
        return sorted(ranked_results, key=lambda x: (-x[1], x[0]))
    
    def _rank_daat(self, doc_ids: Set[str], query_terms: List[str]) -> List[Tuple[str, float]]:
        """
        Document-at-a-Time (DAAT) ranking.
        Process all terms for one document, calculate final score, then move to next document.
        Uses a priority queue for efficient top-k retrieval.
        """
        # Pre-calculate IDF for all query terms
        idf_map = {}
        for term in query_terms:
            df_term = self.df.get(term, 0)
            if df_term > 0:
                idf_map[term] = log10((self.doc_count + 1) / (df_term + 1))
            else:
                idf_map[term] = 0
        
        # Process one document at a time
        ranked_results = []
        
        for doc_id in doc_ids:
            # Calculate score for this document across all query terms
            doc_score = 0.0
            
            for term in query_terms:
                postings = self.index.get(term, {})
                
                if doc_id in postings:
                    tf = postings[doc_id][0]
                    tf_weight = 1 + log10(tf) if tf > 0 else 0
                    doc_score += tf_weight * idf_map.get(term, 0)
            
            if doc_score > 0:
                ranked_results.append((doc_id, doc_score))
        
        # Sort results
        return sorted(ranked_results, key=lambda x: (-x[1], x[0]))
    
    def _execute_ast(self, node: QueryNode, all_docs: Set[str]) -> Set[str]:
        """Executes AST for boolean filtering."""
        # Base case: TERM
        if node.operator == 'TERM':
            term = node.left
            processed_terms = preprocess(term)
            if not processed_terms:
                return set()
            
            return set(self.index.get(processed_terms[0], {}).keys())
        
        # PHRASE queries
        if node.operator == 'PHRASE':
            phrase_terms = [t for t in preprocess(node.left) if t]
            if not phrase_terms:
                return set()
            return self._execute_phrase(phrase_terms)
        
        # Unary operator: NOT
        if node.operator == 'NOT':
            if node.left is None:
                return set()
            
            left_set = self._execute_ast(node.left, all_docs)
            return all_docs.difference(left_set)
        
        # Binary operators
        if node.left is None or node.right is None:
            return set()
        
        left_set = self._execute_ast(node.left, all_docs)
        right_set = self._execute_ast(node.right, all_docs)
        
        if node.operator == 'AND':
            return left_set.intersection(right_set)
        if node.operator == 'OR':
            return left_set.union(right_set)
        
        return set()
    
    def _execute_phrase(self, terms: List[str]) -> Set[str]:
        """Execute phrase query."""
        if not terms:
            return set()
        
        first_term = terms[0]
        first_term_postings = self.index.get(first_term, {})
        
        if not first_term_postings:
            return set()
        
        candidate_docs = set(first_term_postings.keys())
        
        # Filter by other terms
        for term in terms[1:]:
            docs_with_term = set(self.index.get(term, {}).keys())
            candidate_docs.intersection_update(docs_with_term)
        
        if not candidate_docs:
            return set()
        
        # Check sequential positions
        result_docs = set()
        for doc_id in candidate_docs:
            try:
                start_positions = first_term_postings[doc_id][1]
                
                # Get positions for other terms
                other_term_positions = {}
                valid_doc = True
                
                for i in range(1, len(terms)):
                    posting_i = self.index.get(terms[i], {}).get(doc_id)
                    if not posting_i:
                        valid_doc = False
                        break
                    other_term_positions[i] = set(posting_i[1])
                
                if not valid_doc:
                    continue
                
                # Check for sequential match
                for pos1 in start_positions:
                    match = True
                    for i in range(1, len(terms)):
                        if (pos1 + i) not in other_term_positions[i]:
                            match = False
                            break
                    
                    if match:
                        result_docs.add(doc_id)
                        break
            
            except Exception:
                continue
        
        return result_docs
    
    def _get_terms_from_ast(self, node: QueryNode) -> List[str]:
        """Extracts unique preprocessed terms from AST."""
        terms = set()
        
        def traverse(n):
            if not n:
                return
            
            if n.operator == 'TERM':
                processed = preprocess(n.left)
                if processed:
                    terms.add(processed[0])
            elif n.operator == 'PHRASE':
                processed = [s for s in preprocess(n.left) if s]
                terms.update(processed)
            elif n.operator in ('AND', 'OR', 'NOT'):
                traverse(n.left)
                traverse(n.right)
        
        traverse(node)
        return list(terms)
    
    # ==================== ABSTRACT METHOD IMPLEMENTATIONS ====================
    
    def delete_index(self, index_id: str) -> None:
        """Deletes the index from disk."""
        if self.index_dir_path.exists() and self.index_dir_path.is_dir():
            shutil.rmtree(self.index_dir_path)
            print(f"  ✅ Index directory {self.index_id} deleted.")
        else:
            print(f"  ⚠️  Index directory not found: {self.index_dir_path}")
    
    def update_index(self, index_id: str, remove_files: Iterable, add_files: Iterable) -> None:
        raise NotImplementedError("Static index - updates not supported")
    
    @staticmethod
    def list_indices() -> Iterable[str]:
        """Lists all query processing indices."""
        if not INDEX_DUMP_DIR.exists():
            return []
        
        return [
            d.name 
            for d in INDEX_DUMP_DIR.iterdir() 
            if d.is_dir() and ('qT' in d.name or 'qD' in d.name)
        ]
    
    def list_indexed_files(self, index_id: str) -> Iterable[str]:
        """Lists all indexed document IDs."""
        if not self.doc_lengths:
            print("  ⚠️  Warning: Index not loaded.")
            return []
        
        return list(self.doc_lengths.keys())