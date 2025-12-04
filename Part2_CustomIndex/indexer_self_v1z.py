import pickle
import os
import time
import json
import zlib
from typing import Dict, List, Tuple, Set, Any, Iterable, Iterator, Union
from collections import defaultdict
from pathlib import Path
from math import log10
import shutil
import gc

# --- Core Imports ---
from index_base import IndexBase, IndexInfo, DataStore, Compression, QueryProc, Optimizations
from compression_utils import encode_varbyte, decode_varbyte, convert_to_gaps, convert_from_gaps
from data_preprocessor import process_corpus, preprocess
from query_parser import QueryParser, QueryNode

# --- Configuration ---
INDEX_DUMP_DIR = Path("index_dumps")
X_VERSION = 3  # TF-IDF baseline

class SelfIndexV1z(IndexBase):
    """
    Implements SelfIndex-v1.3.z.T.0: TFIDF (x=3) with Compression.
    z=1: VarByte compression
    z=2: zlib compression
    
    NOTE: This class adapts the base class interface to work with our document format.
    """
    def __init__(self, z_version: int):
        """
        Initialize the index with compression version.
        z_version: 1 (VarByte/CODE) or 2 (zlib/CLIB)
        """
        compr_enum = {1: 'CODE', 2: 'CLIB'}.get(z_version, 'NONE')
        super().__init__(
            core='SelfIndex', 
            info='TFIDF',           # x=3
            dstore='CUSTOM',         # d=1
            compr=compr_enum,        # c=2 or c=3
            qproc='TERMatat',        # q=T
            optim='Null'             # o=0
        )
        self.z_version = z_version
        self.x_version = 3  # Always TF-IDF for z-version indices
        self.index_id = self.identifier_short
        self.index_dir_path = INDEX_DUMP_DIR / self.index_id
        
        # Index stores compressed bytes
        self.index: Dict[str, bytes] = {}
        
        # Metadata
        self.df: Dict[str, int] = defaultdict(int)
        self.doc_count = 0
        self.doc_lengths: Dict[str, int] = {}
        self.int_to_doc_id_map: Dict[int, str] = {}
        
        # Query parser
        self.parser = QueryParser()
        
        print(f"Initialized {self.identifier_short}")

    # ==================== INDEXING ====================
    
    def create_index(self, index_id: str, files: Iterable[tuple[str, str]]) -> None:
        """
        Creates index from files (following base class contract).
        
        Args:
            index_id: The unique identifier for the index
            files: Iterable of tuples (file_id, content) OR 
                   Iterator of chunked document lists (our custom format)
        
        NOTE: We detect the format and handle both cases for flexibility.
        """
        print(f"\n{'='*70}")
        print(f"Building Compressed Index: {self.index_id}")
        print(f"Compression Method: z={self.z_version} ({'VarByte' if self.z_version == 1 else 'zlib'})")
        print(f"{'='*70}")
        
        start_time_total = time.time()
        docs_processed_total = 0
        
        # Temporary storage for building postings
        term_postings_temp = defaultdict(list)
        doc_id_map: Dict[str, int] = {}
        next_doc_id_int = 0
        
        # Convert files to our internal format
        # We support both: Iterator[List[Dict]] (chunked) and Iterable[tuple] (base class format)
        processed_chunks = self._convert_files_to_chunks(files)
        
        # Process chunks
        for chunk_num, processed_chunk in enumerate(processed_chunks):
            chunk_start_time = time.time()
            print(f"\n  📦 Processing chunk {chunk_num + 1} ({len(processed_chunk):,} docs)...")
            
            docs_in_chunk = len(processed_chunk)
            docs_processed_total += docs_in_chunk
            
            # Build postings for this chunk
            for doc_id_str, terms in processed_chunk.items():
                # Assign integer ID if new
                if doc_id_str not in doc_id_map:
                    doc_id_map[doc_id_str] = next_doc_id_int
                    self.int_to_doc_id_map[next_doc_id_int] = doc_id_str
                    next_doc_id_int += 1
                
                doc_id_int = doc_id_map[doc_id_str]
                self.doc_lengths[doc_id_str] = len(terms)
                
                # Count term frequencies in this document
                term_counts_in_doc = defaultdict(int)
                for term in terms:
                    term_counts_in_doc[term] += 1
                
                # Add to postings
                for term, tf in term_counts_in_doc.items():
                    term_postings_temp[term].append((doc_id_int, tf))
            
            chunk_duration = time.time() - chunk_start_time
            print(f"     ✓ Chunk {chunk_num + 1} processed in {chunk_duration:.2f}s")
            
            # Clean up chunk data
            del processed_chunk
            gc.collect()
        
        self.doc_count = docs_processed_total
        print(f"\n  📊 Total documents processed: {self.doc_count:,}")
        
        # Compress postings
        print(f"\n  🗜️  Compressing postings...")
        start_compress_time = time.time()
        
        terms_compressed = 0
        for term, postings in term_postings_temp.items():
            if not postings:
                continue
            
            # Sort by doc_id
            postings.sort(key=lambda x: x[0])
            
            # Extract doc_ids and TFs
            doc_ids_int = [p[0] for p in postings]
            tfs = [p[1] for p in postings]
            
            # Compress
            self.index[term] = self._compress_postings(doc_ids_int, tfs)
            
            # Store document frequency
            self.df[term] = len(postings)
            
            terms_compressed += 1
            if terms_compressed % 10000 == 0:
                print(f"     ... compressed {terms_compressed:,} terms")
        
        compress_duration = time.time() - start_compress_time
        print(f"     ✓ Compression complete in {compress_duration:.2f}s")
        print(f"     ✓ Total unique terms: {len(self.index):,}")
        
        # Clean up temporary structures
        del term_postings_temp, doc_id_map
        gc.collect()
        
        # Calculate metrics
        total_duration = time.time() - start_time_total
        write_tp = self.doc_count / total_duration if total_duration > 0 else float('inf')
        
        print(f"\n  ⏱️  Build Time: {total_duration:.2f} seconds")
        print(f"  ➡️  Metric B (Write Throughput): {write_tp:.2f} docs/second")
        
        # Persist to disk
        self.persist_index()

    def _convert_files_to_chunks(self, files: Iterable) -> Iterator[Dict[str, List[str]]]:
        """
        Converts various input formats to our internal chunked format.
        Handles:
        1. Iterator[List[Dict]] - our chunked format with raw docs
        2. Iterable[tuple[str, str]] - base class format (file_id, content)
        3. List[Dict] - single chunk of raw docs
        """
        # Try to peek at first item to determine format
        try:
            # Check if it's already an iterator of chunks (our format)
            first_item = None
            files_list = list(files) if not isinstance(files, list) else files
            
            if not files_list:
                return iter([])
            
            first_item = files_list[0]
            
            # Case 1: List of dicts with 'doc_id' and 'text' keys (raw documents)
            if isinstance(first_item, dict) and 'doc_id' in first_item:
                print(f"  📥 Processing {len(files_list):,} raw documents...")
                # This is a single chunk of raw documents - preprocess it
                processed = process_corpus(files_list)
                yield processed
                return
            
            # Case 2: Tuple format from base class (file_id, content)
            elif isinstance(first_item, tuple) and len(first_item) == 2:
                print(f"  📥 Converting {len(files_list):,} tuples to document format...")
                # Convert to our document format
                raw_docs = []
                for file_id, content in files_list:
                    raw_docs.append({
                        'doc_id': file_id,
                        'text': content,
                        'title': ''
                    })
                processed = process_corpus(raw_docs)
                yield processed
                return
            
            # Case 3: List of chunks (each chunk is a list of dicts)
            elif isinstance(first_item, list) and len(first_item) > 0 and isinstance(first_item[0], dict):
                print(f"  📥 Processing {len(files_list)} chunks...")
                for chunk in files_list:
                    processed = process_corpus(chunk)
                    yield processed
                return
            
            else:
                raise ValueError(f"Unknown file format: {type(first_item)}")
        
        except Exception as e:
            print(f"  ⚠️  Error converting files format: {e}")
            return iter([])

    def _compress_postings(self, doc_ids_int: List[int], tfs: List[int]) -> bytes:
        """
        Compresses doc IDs and TFs using the selected compression method.
        """
        if self.z_version == 1:  # VarByte
            # Convert doc IDs to gaps for better compression
            doc_id_gaps = convert_to_gaps(doc_ids_int)
            
            # Encode both using VarByte
            compressed_gaps = encode_varbyte(doc_id_gaps)
            compressed_tfs = encode_varbyte(tfs)
            
            # Store with length prefix so we can split them on decompression
            len_gaps_bytes = len(compressed_gaps).to_bytes(4, 'big')
            
            return len_gaps_bytes + compressed_gaps + compressed_tfs
            
        elif self.z_version == 2:  # zlib
            # Simple JSON encoding + zlib compression
            uncompressed_payload = json.dumps([doc_ids_int, tfs]).encode('utf-8')
            return zlib.compress(uncompressed_payload)
        
        return b''

    # ==================== PERSISTENCE ====================
    
    def persist_index(self):
        """
        Saves compressed index and metadata to disk.
        """
        self.index_dir_path.mkdir(parents=True, exist_ok=True)
        total_size_bytes = 0
        
        print(f"\n  💾 Persisting index to {self.index_dir_path}...")
        
        try:
            # Save compressed index
            index_path = self.index_dir_path / "index_compressed.pkl"
            print(f"     Saving compressed index...")
            with open(index_path, 'wb') as f:
                pickle.dump(self.index, f)
            
            index_size = index_path.stat().st_size
            total_size_bytes += index_size
            print(f"     ✓ Compressed index saved ({index_size / (1024*1024):.2f} MB)")
            
            # Save metadata
            metadata = {
                'doc_lengths': self.doc_lengths,
                'doc_count': self.doc_count,
                'df': dict(self.df),
                'int_to_doc_id_map': self.int_to_doc_id_map,
                'version': self.z_version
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
        """
        Loads a compressed index from disk.
        """
        print(f"\n{'='*70}")
        print(f"Loading Index: {index_id}")
        print(f"{'='*70}")
        
        # Parse z_version from index_id
        # Format: SelfIndex_i3d1cZqTo0 where Z is 2 (VarByte) or 3 (zlib)
        try:
            compression_code = int(index_id.split('c')[1][0])
            z_version = compression_code - 1  # c2->z=1, c3->z=2
        except (IndexError, ValueError):
            print(f"  ❌ Invalid index_id format: {index_id}")
            return None
        
        instance = cls(z_version)
        index_dir = instance.index_dir_path
        
        # Correct file names
        index_file = index_dir / "index_compressed.pkl"
        meta_file = index_dir / "metadata.pkl"
        
        if not index_dir.is_dir():
            print(f"  ❌ Index directory not found: {index_dir}")
            return None
        
        if not index_file.exists():
            print(f"  ❌ Index file not found: {index_file}")
            return None
        
        if not meta_file.exists():
            print(f"  ❌ Metadata file not found: {meta_file}")
            return None
        
        try:
            # Load compressed index
            print(f"  📂 Loading compressed index...")
            with open(index_file, 'rb') as f:
                instance.index = pickle.load(f)
            print(f"     ✓ Loaded {len(instance.index):,} terms")
            
            # Load metadata
            print(f"  📂 Loading metadata...")
            with open(meta_file, 'rb') as f:
                metadata = pickle.load(f)
            
            instance.doc_lengths = metadata['doc_lengths']
            instance.doc_count = metadata['doc_count']
            instance.df = defaultdict(int, metadata.get('df', {}))
            instance.int_to_doc_id_map = metadata.get('int_to_doc_id_map', {})
            
            # Verify version
            stored_version = metadata.get('version')
            if stored_version != z_version:
                print(f"  ⚠️  Version mismatch: stored={stored_version}, expected={z_version}")
            
            print(f"     ✓ Loaded metadata for {instance.doc_count:,} documents")
            print(f"  ✅ Index loaded successfully (z={instance.z_version})")
            print(f"{'='*70}\n")
            
            return instance
            
        except Exception as e:
            print(f"  ❌ Error loading index: {e}")
            import traceback
            traceback.print_exc()
            return None

    # ==================== DECOMPRESSION ====================
    
    def _decompress_postings(self, term: str) -> Tuple[List[str], List[int]]:
        """
        Decompresses postings for a term.
        Returns: (doc_ids_as_strings, tfs)
        """
        compressed_bytes = self.index.get(term)
        if not compressed_bytes:
            return [], []
        
        doc_ids_int: List[int] = []
        tfs: List[int] = []
        
        try:
            if self.z_version == 1:  # VarByte
                if len(compressed_bytes) < 4:
                    raise ValueError("VarByte data too short")
                
                # Read length prefix
                len_gaps_bytes = int.from_bytes(compressed_bytes[:4], 'big')
                
                if 4 + len_gaps_bytes > len(compressed_bytes):
                    raise ValueError("VarByte length prefix exceeds data size")
                
                # Split the data
                compressed_gaps = compressed_bytes[4 : 4 + len_gaps_bytes]
                compressed_tfs = compressed_bytes[4 + len_gaps_bytes:]
                
                # Decode
                doc_id_gaps = decode_varbyte(compressed_gaps)
                doc_ids_int = convert_from_gaps(doc_id_gaps)
                tfs = decode_varbyte(compressed_tfs)
                
            elif self.z_version == 2:  # zlib
                decompressed = zlib.decompress(compressed_bytes)
                data = json.loads(decompressed.decode('utf-8'))
                
                if not isinstance(data, list) or len(data) != 2:
                    raise ValueError("Invalid zlib structure")
                
                doc_ids_int, tfs = data
            
            # Convert integer doc IDs to strings
            doc_ids_str = [
                self.int_to_doc_id_map.get(int_id, f"MISSING_{int_id}") 
                for int_id in doc_ids_int
            ]
            
            return doc_ids_str, tfs
            
        except Exception as e:
            print(f"  ⚠️  Error decompressing term '{term}' (z={self.z_version}): {e}")
            return [], []

    # ==================== QUERY EXECUTION ====================
    
    def query(self, query_str: str) -> str:
        """
        Executes a query with decompression caching to prevent hangs.
        """
        query_start_time = time.time()
        
        # Per-query decompression cache
        decompression_cache: Dict[str, Tuple[List[str], List[int]]] = {}
        
        try:
            # Parse query
            ast = self.parser.build_ast(query_str)
            if ast is None:
                return json.dumps({"error": "Query Parse Error"})
            
            # Execute AST
            all_doc_ids_str = set(self.doc_lengths.keys())
            matching_docs = self._execute_ast(ast, all_doc_ids_str, decompression_cache)
            
            # Rank results
            if self.x_version == 1:  # Boolean (shouldn't happen for z version)
                results = sorted(list(matching_docs))
            else:  # WordCount or TF-IDF
                query_terms_processed = self._get_terms_from_ast(ast)
                ranked_results = self._rank_results(
                    matching_docs, 
                    query_terms_processed, 
                    decompression_cache
                )
                results = [[doc_id, score] for doc_id, score in ranked_results[:100]]
            
            return json.dumps(results)
            
        except Exception as e:
            print(f"  ⚠️  Query error for '{query_str}': {e}")
            return json.dumps({"error": f"Query Execution Error: {e}"})

    def _execute_ast(
        self, 
        node: QueryNode, 
        all_docs: Set[str], 
        cache: Dict[str, Tuple[List[str], List[int]]]
    ) -> Set[str]:
        """
        Recursively executes AST, using decompression cache.
        """
        # Base case: TERM
        if node.operator == 'TERM':
            term = node.left
            processed_terms = preprocess(term)
            if not processed_terms:
                return set()
            
            processed_term = processed_terms[0]
            
            # Use cache
            if processed_term not in cache:
                cache[processed_term] = self._decompress_postings(processed_term)
            
            doc_ids, _ = cache[processed_term]
            return set(doc_ids)
        
        # PHRASE queries (not well-supported with TF-only storage)
        if node.operator == 'PHRASE':
            # We don't store positions in compressed index
            return set()
        
        # Unary operator: NOT
        if node.operator == 'NOT':
            if node.left is None:
                return set()
            
            try:
                left_set = self._execute_ast(node.left, all_docs, cache)
            except Exception as e:
                print(f"  ⚠️  Error in NOT operand: {e}")
                return set()
            
            return all_docs.difference(left_set)
        
        # Binary operators: AND, OR
        if node.left is None or node.right is None:
            return set()
        
        try:
            left_set = self._execute_ast(node.left, all_docs, cache)
        except Exception as e:
            print(f"  ⚠️  Error in left operand: {e}")
            left_set = set()
        
        try:
            right_set = self._execute_ast(node.right, all_docs, cache)
        except Exception as e:
            print(f"  ⚠️  Error in right operand: {e}")
            right_set = set()
        
        if node.operator == 'AND':
            return left_set.intersection(right_set)
        if node.operator == 'OR':
            return left_set.union(right_set)
        
        print(f"  ⚠️  Unknown operator: {node.operator}")
        return set()

    def _rank_results(
        self, 
        doc_ids: Set[str], 
        query_terms: List[str],
        cache: Dict[str, Tuple[List[str], List[int]]]
    ) -> List[Tuple[str, float]]:
        """
        Ranks documents using cached decompressed postings.
        """
        # Build doc->index maps for fast lookup
        term_doc_index_maps = {}
        for term in query_terms:
            if term not in cache:
                cache[term] = self._decompress_postings(term)
            
            doc_ids_for_term, _ = cache[term]
            term_doc_index_maps[term] = {
                doc_id: idx 
                for idx, doc_id in enumerate(doc_ids_for_term)
            }
        
        # Calculate scores
        ranked_results = []
        for doc_id in doc_ids:
            aggregate_score = sum(
                self.get_score(doc_id, term, cache, term_doc_index_maps) 
                for term in query_terms
            )
            if aggregate_score > 0:
                ranked_results.append((doc_id, aggregate_score))
        
        return sorted(ranked_results, key=lambda x: (-x[1], x[0]))

    def get_score(
        self, 
        doc_id_str: str, 
        term: str, 
        cache: Dict[str, Tuple[List[str], List[int]]],
        term_doc_index_maps: Dict[str, Dict[str, int]]
    ) -> float:
        """
        Calculates TF-IDF score using cached postings.
        """
        tf = 0
        
        try:
            # Use pre-built index map
            doc_index = term_doc_index_maps.get(term, {}).get(doc_id_str)
            
            if doc_index is not None:
                tfs_list = cache.get(term, ([], []))[1]
                if doc_index < len(tfs_list):
                    tf = tfs_list[doc_index]
        except Exception as e:
            print(f"  ⚠️  Error getting TF for '{term}' in '{doc_id_str}': {e}")
            tf = 0
        
        # Calculate score based on x_version (should be 3 for z version)
        if tf <= 0:
            return 0.0
        
        # TF-IDF calculation
        df_term = self.df.get(term, 0)
        if df_term <= 0 or self.doc_count <= 0:
            return 0.0
        
        if df_term > self.doc_count:
            df_term = self.doc_count
        
        tf_weight = 1 + log10(tf)
        idf_weight = log10((self.doc_count + 1) / (df_term + 1))
        
        return tf_weight * idf_weight

    def _get_terms_from_ast(self, node: QueryNode) -> List[str]:
        """
        Extracts unique preprocessed terms from AST.
        """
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
        """Lists all compressed indices."""
        if not INDEX_DUMP_DIR.exists():
            return []
        
        return [
            d.name 
            for d in INDEX_DUMP_DIR.iterdir() 
            if d.is_dir() and d.name.startswith("SelfIndex_i3d1c")
        ]

    def list_indexed_files(self, index_id: str) -> Iterable[str]:
        """Lists all indexed document IDs."""
        if not self.doc_lengths:
            print("  ⚠️  Warning: Index not loaded.")
            return []
        
        return list(self.doc_lengths.keys())