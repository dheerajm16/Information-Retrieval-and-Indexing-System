import psycopg2
import time
import json
from typing import Dict, List, Tuple, Set, Any, Iterable, Union
from collections import defaultdict
from math import log10
from pathlib import Path
import gc

# --- Core Imports ---
from index_base import IndexBase, IndexInfo, DataStore, Compression, QueryProc, Optimizations
from query_parser import QueryParser, QueryNode
from data_preprocessor import process_corpus, preprocess

# --- Configuration ---
DB_NAME = "ire_assignment_1"
DB_USER = "main"
DB_PASS = "main@123"
DB_HOST = "localhost"
DB_PORT = "5432"

TABLE_NAME_POSTINGS = "pg_postings_y2"
TABLE_NAME_METADATA = "pg_metadata_y2"

class SelfIndexPostgres(IndexBase):
    """
    Implements SelfIndex-v1.2.2.T.0: WordCount (x=2) with PostgreSQL (y=2).
    Stores postings in PostgreSQL with JSONB format.
    No GIN index - performs boolean logic in Python.
    """
    
    def __init__(self):
        super().__init__(
            core='SelfIndex',
            info='WORDCOUNT',    # x=2
            dstore='DB1',        # y=2 (PostgreSQL)
            compr='NONE',        # c=1
            qproc='TERMatat',    # q=T
            optim='Null'         # o=0
        )
        
        self.index_id = self.identifier_short
        self.table_postings = TABLE_NAME_POSTINGS
        self.table_metadata = TABLE_NAME_METADATA
        
        # Database connection
        self.conn = None
        self.cursor = None
        
        # Query parser
        self.parser = QueryParser()
        
        # Metadata cache
        self.doc_count = 0
        self.doc_lengths = {}
        self.x_version = 2  # WordCount
        
        # Initialize connection
        try:
            self.connect()
            self._load_metadata_from_db()
        except Exception as e:
            print(f"⚠️  Warning: Initial DB connection failed: {e}")

    # ==================== DATABASE CONNECTION ====================
    
    def connect(self):
        """Establishes database connection if not already connected."""
        if self.conn and not self.conn.closed:
            if not self.cursor or self.cursor.closed:
                self.cursor = self.conn.cursor()
            return
        
        try:
            self.conn = psycopg2.connect(
                dbname=DB_NAME,
                user=DB_USER,
                password=DB_PASS,
                host=DB_HOST,
                port=DB_PORT
            )
            self.conn.autocommit = False  # Use transactions
            self.cursor = self.conn.cursor()
            
        except psycopg2.OperationalError as e:
            print(f"❌ FATAL: PostgreSQL connection error")
            print(f"   Database: {DB_NAME}")
            print(f"   Host: {DB_HOST}:{DB_PORT}")
            print(f"   Error: {e}")
            raise

    def close_connection(self):
        """Closes database connection."""
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()
        self.cursor = None
        self.conn = None

    def _table_exists(self, table_name: str) -> bool:
        """Checks if a table exists in the database."""
        try:
            self.connect()
            self.cursor.execute(
                "SELECT EXISTS ("
                "  SELECT FROM information_schema.tables "
                "  WHERE table_schema = 'public' AND table_name = %s"
                ");",
                (table_name,)
            )
            return self.cursor.fetchone()[0]
        except Exception:
            return False

    def _load_metadata_from_db(self):
        """Loads metadata from database into memory cache."""
        if not self._table_exists(self.table_metadata):
            return
        
        try:
            self.connect()
            
            # Load doc_count
            self.cursor.execute(
                f"SELECT data FROM {self.table_metadata} WHERE meta_key = 'doc_count';"
            )
            result_dc = self.cursor.fetchone()
            self.doc_count = json.loads(result_dc[0]) if result_dc else 0
            
            # Load doc_lengths
            self.cursor.execute(
                f"SELECT data FROM {self.table_metadata} WHERE meta_key = 'doc_lengths';"
            )
            result_dl = self.cursor.fetchone()
            self.doc_lengths = json.loads(result_dl[0]) if result_dl else {}
            
        except Exception as e:
            print(f"⚠️  Error loading metadata: {e}")
            self.doc_count = 0
            self.doc_lengths = {}

    # ==================== INDEXING ====================
    
    def create_index(self, index_id: str, files: List[Dict[str, Any]]) -> None:
        """
        Creates PostgreSQL index from raw documents.
        Preprocesses data, builds inverted index, and stores in DB.
        """
        print(f"\n{'='*70}")
        print(f"Building PostgreSQL Index: {self.index_id}")
        print(f"{'='*70}")
        
        self.connect()
        
        # Preprocess corpus
        print(f"\n  🔄 Preprocessing {len(files):,} documents...")
        start_time_preprocess = time.time()
        
        processed_corpus = process_corpus(files)
        
        preprocess_duration = time.time() - start_time_preprocess
        
        if not processed_corpus:
            print("  ❌ Preprocessing failed.")
            return
        
        print(f"     ✓ Preprocessing complete ({preprocess_duration:.2f}s)")
        
        self.doc_count = len(processed_corpus)
        print(f"     ✓ Processed {self.doc_count:,} documents")
        
        start_time_db = time.time()
        
        # Reset tables
        print(f"\n  🗑️  Resetting database tables...")
        self.cursor.execute(f"DROP TABLE IF EXISTS {self.table_postings} CASCADE;")
        self.cursor.execute(f"DROP TABLE IF EXISTS {self.table_metadata} CASCADE;")
        
        # Create tables
        self.cursor.execute(f"""
            CREATE TABLE {self.table_postings} (
                term TEXT PRIMARY KEY,
                postings JSONB NOT NULL
            );
        """)
        
        self.cursor.execute(f"""
            CREATE TABLE {self.table_metadata} (
                meta_key TEXT PRIMARY KEY,
                data JSONB NOT NULL
            );
        """)
        
        self.conn.commit()
        print(f"     ✓ Tables created")
        
        # Build inverted index
        print(f"\n  📚 Building inverted index...")
        inverted_index_data = defaultdict(dict)
        doc_lengths_dict = {}
        
        for doc_id, terms in processed_corpus.items():
            doc_lengths_dict[doc_id] = len(terms)
            
            # Count term frequencies and positions
            doc_tf_map = defaultdict(lambda: (0, []))
            for position, term in enumerate(terms):
                tf, positions = doc_tf_map[term]
                positions.append(position)
                doc_tf_map[term] = (tf + 1, positions)
            
            # Add to inverted index
            for term, (tf, positions) in doc_tf_map.items():
                inverted_index_data[term][doc_id] = [tf, positions]
        
        del processed_corpus
        gc.collect()
        
        print(f"     ✓ Built index with {len(inverted_index_data):,} unique terms")
        
        # Insert postings in batches
        print(f"\n  💾 Inserting postings into database...")
        BATCH_SIZE = 10000
        postings_items = list(inverted_index_data.items())
        total_terms = len(postings_items)
        
        query_postings = f"INSERT INTO {self.table_postings} (term, postings) VALUES (%s, %s)"
        
        for i in range(0, total_terms, BATCH_SIZE):
            batch_start_time = time.time()
            batch = postings_items[i : i + BATCH_SIZE]
            
            # Prepare batch data
            insert_batch_data = [
                (term, json.dumps(postings_dict)) 
                for term, postings_dict in batch
            ]
            
            print(f"     Batch {i//BATCH_SIZE + 1}/"
                  f"{(total_terms + BATCH_SIZE - 1)//BATCH_SIZE} "
                  f"({len(batch):,} terms)...", end='')
            
            self.cursor.executemany(query_postings, insert_batch_data)
            self.conn.commit()
            
            batch_duration = time.time() - batch_start_time
            print(f" ✓ ({batch_duration:.2f}s)")
            
            del batch, insert_batch_data
            gc.collect()
        
        del postings_items, inverted_index_data
        gc.collect()
        
        # Insert metadata
        print(f"\n  💾 Inserting metadata...")
        self.cursor.execute(
            f"INSERT INTO {self.table_metadata} (meta_key, data) VALUES (%s, %s)",
            ('doc_lengths', json.dumps(doc_lengths_dict))
        )
        self.cursor.execute(
            f"INSERT INTO {self.table_metadata} (meta_key, data) VALUES (%s, %s)",
            ('doc_count', json.dumps(self.doc_count))
        )
        self.conn.commit()
        
        self.doc_lengths = doc_lengths_dict
        del doc_lengths_dict
        gc.collect()
        
        print(f"     ✓ Metadata inserted")
        
        # Calculate metrics
        duration_db = time.time() - start_time_db
        write_tp = self.doc_count / duration_db if duration_db > 0 else float('inf')
        
        print(f"\n  ⏱️  Database indexing time: {duration_db:.2f}s")
        print(f"  ➡️  Metric B (Write Throughput): {write_tp:.2f} docs/second")
        
        # Get table size
        print(f"\n  📊 Index size:")
        try:
            self.cursor.execute(f"""
                SELECT pg_size_pretty(pg_total_relation_size('{self.table_postings}')) 
                AS table_size;
            """)
            size_result = self.cursor.fetchone()
            if size_result:
                print(f"     ➡️  Metric C (Postings table size): {size_result[0]}")
        except Exception as e:
            print(f"     ⚠️  Could not get table size: {e}")
        
        print(f"\n{'='*70}")
        print("✅ PostgreSQL Index Build Complete")
        print(f"{'='*70}\n")

    # ==================== LOADING ====================
    
    @classmethod
    def load_index(cls, index_id: str):
        """Loads index by connecting to database and loading metadata."""
        print(f"\n{'='*70}")
        print(f"Loading PostgreSQL Index: {index_id}")
        print(f"{'='*70}")
        
        instance = cls()
        
        if not instance.conn or instance.conn.closed:
            print(f"  ❌ Failed to connect to database")
            return None
        
        if not instance._table_exists(instance.table_postings):
            print(f"  ❌ Table '{instance.table_postings}' not found")
            instance.close_connection()
            return None
        
        if instance.doc_count <= 0:
            print(f"  ❌ No metadata found or doc_count is 0")
            instance.close_connection()
            return None
        
        print(f"  ✅ Connected to PostgreSQL")
        print(f"  ✅ Loaded metadata for {instance.doc_count:,} documents")
        print(f"{'='*70}\n")
        
        return instance

    # ==================== QUERY EXECUTION ====================
    
    def query(self, query_str: str) -> str:
        """
        Executes query using custom parser and Python-side merging.
        """
        query_start_time = time.time()
        
        try:
            self.connect()
            
            # Parse query
            ast = self.parser.build_ast(query_str)
            if ast is None:
                return json.dumps({"error": "Query Parse Error"})
            
            # Execute AST
            all_doc_ids_in_index = set(self.doc_lengths.keys())
            matching_docs_info: Dict[str, Dict[str, int]] = self._execute_ast(
                ast, 
                all_doc_ids_in_index
            )
            
            # Rank results
            query_terms_processed = self._get_terms_from_ast(ast)
            ranked_results = self._rank_results(matching_docs_info, query_terms_processed)
            
            # Return top 100
            results = [[doc_id, score] for doc_id, score in ranked_results[:100]]
            
            return json.dumps(results)
            
        except Exception as e:
            print(f"  ⚠️  Query error for '{query_str}': {e}")
            return json.dumps({"error": f"Query Execution Error: {e}"})

    def _execute_ast(
        self, 
        node: QueryNode, 
        all_docs: Set[str]
    ) -> Dict[str, Dict[str, int]]:
        """
        Recursively executes AST, fetching postings from DB.
        Returns: {doc_id: {term: tf}}
        """
        # Base case: TERM
        if node.operator == 'TERM':
            term = node.left
            processed_terms = preprocess(term)
            if not processed_terms:
                return {}
            
            processed_term = processed_terms[0]
            postings = self._get_postings_from_db(processed_term)
            
            if not isinstance(postings, dict):
                return {}
            
            # Build result: {doc_id: {term: tf}}
            result = {}
            for doc_id, tf_pos in postings.items():
                if isinstance(tf_pos, list) and len(tf_pos) > 0:
                    result[doc_id] = {processed_term: tf_pos[0]}
            
            return result
        
        # PHRASE queries
        if node.operator == 'PHRASE':
            phrase_terms = [t for t in preprocess(node.left) if t]
            if not phrase_terms:
                return {}
            
            # Fetch postings for all phrase terms
            term_postings_map = {}
            for t in phrase_terms:
                postings = self._get_postings_from_db(t)
                if not isinstance(postings, dict):
                    return {}
                term_postings_map[t] = postings
            
            # Find matching documents
            matching_doc_ids = self._execute_phrase_python(phrase_terms, term_postings_map)
            
            # Build result
            result = defaultdict(dict)
            for doc_id in matching_doc_ids:
                for term in phrase_terms:
                    tf = term_postings_map.get(term, {}).get(doc_id, [0])[0]
                    result[doc_id][term] = tf
            
            return dict(result)
        
        # Unary operator: NOT
        if node.operator == 'NOT':
            if node.left is None:
                return {}
            
            try:
                left_results = self._execute_ast(node.left, all_docs)
            except Exception as e:
                print(f"  ⚠️  Error in NOT operand: {e}")
                return {}
            
            left_keys = set(left_results.keys()) if isinstance(left_results, dict) else set()
            not_doc_ids = all_docs.difference(left_keys)
            
            return {doc_id: {} for doc_id in not_doc_ids}
        
        # Binary operators: AND, OR
        if node.left is None or node.right is None:
            return {}
        
        # Execute children
        try:
            left_results = self._execute_ast(node.left, all_docs)
        except Exception as e:
            print(f"  ⚠️  Error in left operand: {e}")
            left_results = {}
        
        try:
            right_results = self._execute_ast(node.right, all_docs)
        except Exception as e:
            print(f"  ⚠️  Error in right operand: {e}")
            right_results = {}
        
        left_keys = set(left_results.keys()) if isinstance(left_results, dict) else set()
        right_keys = set(right_results.keys()) if isinstance(right_results, dict) else set()
        
        if node.operator == 'AND':
            intersect_ids = left_keys.intersection(right_keys)
            result = defaultdict(dict)
            for doc_id in intersect_ids:
                result[doc_id].update(left_results.get(doc_id, {}))
                result[doc_id].update(right_results.get(doc_id, {}))
            return dict(result)
        
        if node.operator == 'OR':
            union_ids = left_keys.union(right_keys)
            result = defaultdict(dict)
            for doc_id in union_ids:
                result[doc_id].update(left_results.get(doc_id, {}))
                result[doc_id].update(right_results.get(doc_id, {}))
            return dict(result)
        
        print(f"  ⚠️  Unknown operator: {node.operator}")
        return {}

    def _get_postings_from_db(self, term: str) -> Dict[str, List[Union[int, List[int]]]]:
        """
        Fetches postings for a term from PostgreSQL.
        Returns: {doc_id: [tf, [positions]]}
        """
        try:
            query = f"SELECT postings FROM {self.table_postings} WHERE term = %s;"
            self.cursor.execute(query, (term,))
            result = self.cursor.fetchone()
            
            if result and result[0]:
                return result[0]
            else:
                return {}
        
        except Exception as e:
            print(f"  ⚠️  Error fetching postings for '{term}': {e}")
            return {}

    def _execute_phrase_python(
        self, 
        terms: List[str], 
        term_postings_map: Dict[str, Dict[str, List]]
    ) -> Set[str]:
        """
        Finds documents where terms appear sequentially.
        """
        if not terms or not term_postings_map:
            return set()
        
        first_term = terms[0]
        first_term_postings = term_postings_map.get(first_term)
        
        if not isinstance(first_term_postings, dict):
            return set()
        
        candidate_docs = set(first_term_postings.keys())
        if not candidate_docs:
            return set()
        
        # Filter candidates
        for term in terms[1:]:
            postings_for_term = term_postings_map.get(term)
            if not isinstance(postings_for_term, dict):
                return set()
            candidate_docs.intersection_update(postings_for_term.keys())
            if not candidate_docs:
                return set()
        
        # Check sequential positions
        result_docs = set()
        for doc_id in candidate_docs:
            try:
                posting_first = first_term_postings.get(doc_id)
                if not isinstance(posting_first, list) or len(posting_first) < 2:
                    continue
                
                start_positions = posting_first[1]
                if not isinstance(start_positions, list):
                    continue
                
                # Get positions for other terms
                other_term_positions = {}
                valid_doc = True
                
                for i in range(1, len(terms)):
                    posting_i = term_postings_map.get(terms[i], {}).get(doc_id)
                    if not isinstance(posting_i, list) or len(posting_i) < 2:
                        valid_doc = False
                        break
                    
                    positions_i = posting_i[1]
                    if not isinstance(positions_i, list):
                        valid_doc = False
                        break
                    
                    other_term_positions[i] = set(positions_i)
                
                if not valid_doc:
                    continue
                
                # Check for sequential match
                for pos1 in start_positions:
                    match = True
                    for i in range(1, len(terms)):
                        if (pos1 + i) not in other_term_positions.get(i, set()):
                            match = False
                            break
                    
                    if match:
                        result_docs.add(doc_id)
                        break
            
            except Exception as e:
                print(f"  ⚠️  Error checking phrase in doc '{doc_id}': {e}")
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

    def _rank_results(
        self, 
        doc_term_tfs: Dict[str, Dict[str, int]], 
        query_terms: List[str]
    ) -> List[Tuple[str, float]]:
        """
        Ranks documents based on WordCount (sum of TFs).
        """
        ranked_results = []
        
        for doc_id, term_tf_map in doc_term_tfs.items():
            aggregate_score = sum(term_tf_map.get(term, 0) for term in query_terms)
            if aggregate_score > 0:
                ranked_results.append((doc_id, float(aggregate_score)))
        
        return sorted(ranked_results, key=lambda x: (-x[1], x[0]))

    # ==================== ABSTRACT METHOD IMPLEMENTATIONS ====================
    
    def delete_index(self, index_id: str) -> None:
        """Drops the PostgreSQL tables."""
        try:
            self.connect()
            print(f"\n🗑️  Dropping PostgreSQL tables...")
            
            self.cursor.execute(f"DROP TABLE IF EXISTS {self.table_postings} CASCADE;")
            self.cursor.execute(f"DROP TABLE IF EXISTS {self.table_metadata} CASCADE;")
            self.conn.commit()
            
            print(f"  ✅ Tables dropped")
        
        except Exception as e:
            print(f"  ❌ Error dropping tables: {e}")
            if self.conn:
                self.conn.rollback()
        
        finally:
            self.close_connection()

    def update_index(self, index_id: str, remove_files: Iterable, add_files: Iterable) -> None:
        raise NotImplementedError("PostgreSQL index updates not implemented")

    @staticmethod
    def list_indices() -> Iterable[str]:
        """Lists all PostgreSQL indices."""
        temp_instance = None
        indices = []
        
        try:
            temp_instance = SelfIndexPostgres()
            if temp_instance._table_exists(TABLE_NAME_POSTINGS):
                indices.append(temp_instance.index_id)
        except Exception:
            pass
        finally:
            if temp_instance:
                temp_instance.close_connection()
        
        return indices

    def list_indexed_files(self, index_id: str) -> Iterable[str]:
        """Lists all indexed document IDs."""
        if not self.doc_lengths and self.conn and not self.conn.closed:
            self._load_metadata_from_db()
        elif not self.doc_lengths:
            print("  ⚠️  Warning: Index not loaded/connected")
            return []
        
        return list(self.doc_lengths.keys())

    def __del__(self):
        """Cleanup: close connection."""
        self.close_connection()