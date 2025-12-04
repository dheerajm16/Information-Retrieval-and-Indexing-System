import pickle
import os
import time
import json
from typing import Dict, List, Tuple, Any, Iterable, Iterator, Set, Union, Optional
from collections import defaultdict
from pathlib import Path
from math import log10, sqrt
import shutil
import gc

# --- Core Imports ---
from index_base import IndexBase, IndexInfo, DataStore, Compression, QueryProc, Optimizations
from query_parser import QueryParser, QueryNode
from data_preprocessor import process_corpus, preprocess

# --- Configuration ---
INDEX_DUMP_DIR = Path("index_dumps")

class SkipPointer:
    """Represents a skip pointer in a posting list."""
    def __init__(self, position: int, doc_id: str, skip_to: Optional[int] = None):
        self.position = position  # Position in the posting list
        self.doc_id = doc_id
        self.skip_to = skip_to  # Position to skip to

class PostingListWithSkips:
    """Posting list with skip pointers for efficient intersection."""
    def __init__(self, doc_ids: List[str], skip_interval: Optional[int] = None):
        self.doc_ids = sorted(doc_ids)
        self.length = len(self.doc_ids)
        
        # Calculate skip interval (typically sqrt(n))
        if skip_interval is None:
            self.skip_interval = max(int(sqrt(self.length)), 1)
        else:
            self.skip_interval = skip_interval
        
        # Build skip pointers
        self.skip_pointers: Dict[int, int] = {}
        self._build_skip_pointers()
    
    def _build_skip_pointers(self):
        """Build skip pointers at regular intervals."""
        for i in range(0, self.length, self.skip_interval):
            next_skip = i + self.skip_interval
            if next_skip < self.length:
                self.skip_pointers[i] = next_skip
    
    def get_doc_id(self, position: int) -> Optional[str]:
        """Get document ID at given position."""
        if 0 <= position < self.length:
            return self.doc_ids[position]
        return None
    
    def has_skip(self, position: int) -> bool:
        """Check if position has a skip pointer."""
        return position in self.skip_pointers
    
    def get_skip_target(self, position: int) -> Optional[int]:
        """Get the target position of skip pointer."""
        return self.skip_pointers.get(position)


class SelfIndexV1i(IndexBase):
    """
    Implements SelfIndex-v1.1.1.T.sp: Boolean index with Skip Pointers.
    x=1 (Boolean), d=1 (Custom), c=1 (None), q=T (Term-at-a-time), o=sp (Skip Pointers)
    """
    def __init__(self):
        super().__init__(
            core='SelfIndex',
            info='BOOLEAN',
            dstore='CUSTOM',
            compr='NONE',
            qproc='TERMatat',
            optim='Skipping'
        )
        self.x_version = 1  # Boolean
        self.index_id = self.identifier_short
        self.index_dir_path = INDEX_DUMP_DIR / self.index_id
        
        # Index with skip pointers: {term: PostingListWithSkips}
        self.index: Dict[str, PostingListWithSkips] = {}
        
        # Also store positions for phrase queries
        self.positions_index: Dict[str, Dict[str, List[int]]] = defaultdict(dict)
        
        self.doc_lengths: Dict[str, int] = {}
        self.doc_count = 0
        
        # Query parser
        self.parser = QueryParser()
        
        print(f"Initialized Skip List Index: {self.identifier_short}")
    
    # ==================== INDEXING ====================
    
    def create_index(self, index_id: str, files: Iterator[List[Dict[str, Any]]]) -> None:
        """Creates index with skip pointers."""
        print(f"\n{'='*70}")
        print(f"Building Skip List Index: {self.index_id}")
        print(f"{'='*70}")
        
        start_time_total = time.time()
        docs_processed_total = 0
        
        # Temporary storage
        term_doc_ids_temp: Dict[str, Set[str]] = defaultdict(set)
        
        # Process chunks
        for chunk_num, raw_docs_chunk in enumerate(files):
            chunk_start_time = time.time()
            print(f"\n  📦 Processing chunk {chunk_num + 1} ({len(raw_docs_chunk):,} docs)...")
            
            processed_chunk = process_corpus(raw_docs_chunk)
            docs_in_chunk = len(processed_chunk)
            docs_processed_total += docs_in_chunk
            
            for doc_id, terms in processed_chunk.items():
                self.doc_lengths[doc_id] = len(terms)
                
                # Track positions for phrase queries
                for position, term in enumerate(terms):
                    term_doc_ids_temp[term].add(doc_id)
                    if doc_id not in self.positions_index[term]:
                        self.positions_index[term][doc_id] = []
                    self.positions_index[term][doc_id].append(position)
            
            chunk_duration = time.time() - chunk_start_time
            print(f"     ✓ Chunk {chunk_num + 1} processed in {chunk_duration:.2f}s")
            
            del raw_docs_chunk, processed_chunk
            gc.collect()
        
        self.doc_count = docs_processed_total
        print(f"\n  📊 Total documents processed: {self.doc_count:,}")
        
        # Build skip pointers for each term
        print(f"\n  🔗 Building skip pointers...")
        start_skip_time = time.time()
        
        terms_with_skips = 0
        total_skip_pointers = 0
        
        for term, doc_ids_set in term_doc_ids_temp.items():
            posting_list = PostingListWithSkips(list(doc_ids_set))
            self.index[term] = posting_list
            
            terms_with_skips += 1
            total_skip_pointers += len(posting_list.skip_pointers)
            
            if terms_with_skips % 10000 == 0:
                print(f"     ... processed {terms_with_skips:,} terms")
        
        skip_duration = time.time() - start_skip_time
        avg_skips_per_term = total_skip_pointers / terms_with_skips if terms_with_skips > 0 else 0
        
        print(f"     ✓ Skip pointers built in {skip_duration:.2f}s")
        print(f"     ✓ Total unique terms: {len(self.index):,}")
        print(f"     ✓ Total skip pointers: {total_skip_pointers:,}")
        print(f"     ✓ Avg skip pointers per term: {avg_skips_per_term:.2f}")
        
        del term_doc_ids_temp
        gc.collect()
        
        # Calculate metrics
        total_duration = time.time() - start_time_total
        write_tp = self.doc_count / total_duration if total_duration > 0 else float('inf')
        
        print(f"\n  ⏱️  Build Time: {total_duration:.2f} seconds")
        print(f"  ➡️  Metric B (Write Throughput): {write_tp:.2f} docs/second")
        
        # Persist to disk
        self.persist_index()
    
    # ==================== PERSISTENCE ====================
    
    def persist_index(self):
        """Saves index with skip pointers to disk."""
        self.index_dir_path.mkdir(parents=True, exist_ok=True)
        total_size_bytes = 0
        
        print(f"\n  💾 Persisting index to {self.index_dir_path}...")
        
        try:
            # Save skip pointer index
            index_path = self.index_dir_path / "index_skip.pkl"
            print(f"     Saving skip pointer index...")
            with open(index_path, 'wb') as f:
                pickle.dump(self.index, f)
            
            index_size = index_path.stat().st_size
            total_size_bytes += index_size
            print(f"     ✓ Skip index saved ({index_size / (1024*1024):.2f} MB)")
            
            # Save positions index
            positions_path = self.index_dir_path / "positions.pkl"
            print(f"     Saving positions index...")
            with open(positions_path, 'wb') as f:
                pickle.dump(self.positions_index, f)
            
            pos_size = positions_path.stat().st_size
            total_size_bytes += pos_size
            print(f"     ✓ Positions saved ({pos_size / (1024*1024):.2f} MB)")
            
            # Save metadata
            metadata = {
                'doc_lengths': self.doc_lengths,
                'doc_count': self.doc_count,
                'version': self.x_version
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
    def load_index(cls, index_id: str):
        """Loads skip pointer index from disk."""
        print(f"\n{'='*70}")
        print(f"Loading Skip List Index: {index_id}")
        print(f"{'='*70}")
        
        instance = cls()
        index_dir = instance.index_dir_path
        
        index_file = index_dir / "index_skip.pkl"
        positions_file = index_dir / "positions.pkl"
        meta_file = index_dir / "metadata.pkl"
        
        if not index_dir.is_dir():
            print(f"  ❌ Index directory not found: {index_dir}")
            return None
        
        if not all([index_file.exists(), positions_file.exists(), meta_file.exists()]):
            print(f"  ❌ Required files not found in {index_dir}")
            return None
        
        try:
            # Load skip pointer index
            print(f"  📂 Loading skip pointer index...")
            with open(index_file, 'rb') as f:
                instance.index = pickle.load(f)
            print(f"     ✓ Loaded {len(instance.index):,} terms")
            
            # Load positions
            print(f"  📂 Loading positions...")
            with open(positions_file, 'rb') as f:
                instance.positions_index = pickle.load(f)
            
            # Load metadata
            print(f"  📂 Loading metadata...")
            with open(meta_file, 'rb') as f:
                metadata = pickle.load(f)
            
            instance.doc_lengths = metadata['doc_lengths']
            instance.doc_count = metadata['doc_count']
            
            print(f"     ✓ Loaded metadata for {instance.doc_count:,} documents")
            print(f"  ✅ Index loaded successfully")
            print(f"{'='*70}\n")
            
            return instance
            
        except Exception as e:
            print(f"  ❌ Error loading index: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    # ==================== QUERY EXECUTION WITH SKIP POINTERS ====================
    
    def query(self, query_str: str) -> str:
        """Executes query using skip pointers for AND operations."""
        query_start_time = time.time()
        
        try:
            # Parse query
            ast = self.parser.build_ast(query_str)
            if ast is None:
                return json.dumps({"error": "Query Parse Error"})
            
            # Execute AST
            all_doc_ids = set(self.doc_lengths.keys())
            matching_docs = self._execute_ast(ast, all_doc_ids)
            
            # Boolean index returns sorted doc IDs
            results = sorted(list(matching_docs))
            
            return json.dumps(results)
            
        except Exception as e:
            print(f"  ⚠️  Query error for '{query_str}': {e}")
            return json.dumps({"error": f"Query Execution Error: {e}"})
    
    def _execute_ast(self, node: QueryNode, all_docs: Set[str]) -> Set[str]:
        """Recursively executes AST with skip pointer optimization."""
        # Base case: TERM
        if node.operator == 'TERM':
            term = node.left
            processed_terms = preprocess(term)
            if not processed_terms:
                return set()
            
            posting_list = self.index.get(processed_terms[0])
            if posting_list:
                return set(posting_list.doc_ids)
            return set()
        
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
            # Use skip pointers for AND if we have PostingListWithSkips
            return self._intersect_with_skips(node.left, node.right, all_docs)
        
        if node.operator == 'OR':
            return left_set.union(right_set)
        
        return set()
    
    def _intersect_with_skips(self, left_node: QueryNode, right_node: QueryNode, all_docs: Set[str]) -> Set[str]:
        """
        Perform intersection using skip pointers for efficiency.
        This is the key optimization for i=1.
        """
        # Get posting lists
        left_list = self._get_posting_list(left_node, all_docs)
        right_list = self._get_posting_list(right_node, all_docs)
        
        if left_list is None or right_list is None:
            return set()
        
        # Use skip pointers for intersection
        result = set()
        
        # Always iterate over the shorter list
        if len(left_list.doc_ids) > len(right_list.doc_ids):
            left_list, right_list = right_list, left_list
        
        p1 = 0  # Pointer for shorter list
        p2 = 0  # Pointer for longer list
        
        skip_count = 0  # Track skip pointer usage
        
        while p1 < left_list.length and p2 < right_list.length:
            doc1 = left_list.get_doc_id(p1)
            doc2 = right_list.get_doc_id(p2)
            
            if doc1 == doc2:
                result.add(doc1)
                p1 += 1
                p2 += 1
            elif doc1 < doc2:
                # Try to use skip pointer on list 1
                if left_list.has_skip(p1):
                    skip_target = left_list.get_skip_target(p1)
                    skip_doc = left_list.get_doc_id(skip_target)
                    
                    if skip_doc and skip_doc <= doc2:
                        p1 = skip_target
                        skip_count += 1
                        continue
                
                p1 += 1
            else:  # doc1 > doc2
                # Try to use skip pointer on list 2
                if right_list.has_skip(p2):
                    skip_target = right_list.get_skip_target(p2)
                    skip_doc = right_list.get_doc_id(skip_target)
                    
                    if skip_doc and skip_doc <= doc1:
                        p2 = skip_target
                        skip_count += 1
                        continue
                
                p2 += 1
        
        return result
    
    def _get_posting_list(self, node: QueryNode, all_docs: Set[str]) -> Optional[PostingListWithSkips]:
        """Get posting list with skip pointers for a node."""
        if node.operator == 'TERM':
            processed_terms = preprocess(node.left)
            if processed_terms:
                return self.index.get(processed_terms[0])
        
        # For complex queries, convert to set and create temporary posting list
        doc_ids = self._execute_ast(node, all_docs)
        if doc_ids:
            return PostingListWithSkips(list(doc_ids))
        
        return None
    
    def _execute_phrase(self, terms: List[str]) -> Set[str]:
        """Execute phrase query using positions index."""
        if not terms:
            return set()
        
        first_term = terms[0]
        first_term_positions = self.positions_index.get(first_term, {})
        
        if not first_term_positions:
            return set()
        
        candidate_docs = set(first_term_positions.keys())
        
        # Filter by other terms
        for term in terms[1:]:
            docs_with_term = set(self.positions_index.get(term, {}).keys())
            candidate_docs.intersection_update(docs_with_term)
        
        if not candidate_docs:
            return set()
        
        # Check sequential positions
        result_docs = set()
        for doc_id in candidate_docs:
            start_positions = first_term_positions[doc_id]
            
            # Get positions for all terms
            other_positions = {}
            valid = True
            
            for i, term in enumerate(terms[1:], 1):
                if doc_id not in self.positions_index.get(term, {}):
                    valid = False
                    break
                other_positions[i] = set(self.positions_index[term][doc_id])
            
            if not valid:
                continue
            
            # Check for sequential match
            for pos1 in start_positions:
                match = True
                for i in range(1, len(terms)):
                    if (pos1 + i) not in other_positions.get(i, set()):
                        match = False
                        break
                
                if match:
                    result_docs.add(doc_id)
                    break
        
        return result_docs
    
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
        """Lists all skip pointer indices."""
        if not INDEX_DUMP_DIR.exists():
            return []
        
        return [
            d.name 
            for d in INDEX_DUMP_DIR.iterdir() 
            if d.is_dir() and 'sp' in d.name
        ]
    
    def list_indexed_files(self, index_id: str) -> Iterable[str]:
        """Lists all indexed document IDs."""
        if not self.doc_lengths:
            print("  ⚠️  Warning: Index not loaded.")
            return []
        
        return list(self.doc_lengths.keys())