"""
Ultra-Fast Search Script
Pre-computes query embeddings to avoid loading Sentence Transformer model during search.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import normalize_embeddings
from typing import List, Dict
import pickle
import os
import time


class FastSearch:
    """Fast search system that loads model once and reuses it."""
    
    def __init__(self):
        self.index = None
        self.documents = []
        self.metadata = []
        self.model = None
    
    def load_index(self):
        """Load existing index and metadata."""
        if not os.path.exists('models/index.faiss') or not os.path.exists('models/metadata.pkl'):
            raise FileNotFoundError("No index found. Run 'python build_index.py' first.")
        
        # Load FAISS index
        self.index = faiss.read_index('models/index.faiss')
        
        # Load metadata
        with open('models/metadata.pkl', 'rb') as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.metadata = data['metadata']
        
        print(f"Loaded index with {self.index.ntotal} vectors")
        return True
    
    def _load_model(self):
        """Load model once and reuse it."""
        if self.model is None:
            print("Loading Sentence Transformer model...")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            print("Model loaded and ready for searches.")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Fast search for any query."""
        if self.index is None:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Load model if not already loaded
        self._load_model()
        
        # Time the search
        start_time = time.time()
        
        # Generate query embedding
        query_embedding = self.model.encode([query], convert_to_tensor=True)
        query_embedding = normalize_embeddings(query_embedding)
        query_embedding_np = query_embedding.cpu().numpy()
        
        # Search
        scores, indices = self.index.search(query_embedding_np, k)
        
        # Calculate latency
        search_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            results.append({
                'rank': i + 1,
                'score': float(score),
                'text': self.documents[idx],
                'section': self.metadata[idx]['section'],
                'chunk_id': self.metadata[idx]['chunk_id']
            })
        
        # Add timing info to results
        results.append({'search_time_ms': search_time})
        return results


def main():
    """Ultra-fast search demo with 25 questions."""
    search_system = FastSearch()
    
    # Load index
    search_system.load_index()
    
    # Load queries from file
    print("Loading queries from queries.txt...")
    with open('queries.txt', 'r', encoding='utf-8') as f:
        queries = [line.strip() for line in f.readlines() if line.strip()]
    
    print(f"Loaded {len(queries)} queries")
    
    print("\n" + "="*80)
    print("ULTRA-FAST SEARCH RESULTS - 25 QUESTIONS")
    print("="*80)
    
    total_time = 0
    successful_searches = 0
    
    # Test all queries
    for i, query in enumerate(queries, 1):
        print(f"\n[{i:2d}/25] Query: {query}")
        print("-" * 60)
        
        try:
            results = search_system.search(query, k=3)
            
            # Extract timing info
            search_time = results[-1]['search_time_ms']
            results = results[:-1]  # Remove timing info from results
            
            total_time += search_time
            successful_searches += 1
            
            print(f"⚡ Search completed in {search_time:.2f} ms")
            
            # Show top result
            if results:
                top_result = results[0]
                print(f"Top Result: Score {top_result['score']:.4f}")
                print(f"Section: {top_result['section']}")
                print(f"Text: {top_result['text'][:150]}...")
            else:
                print("No results found")
                
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # Summary
    print("\n" + "="*80)
    print("SEARCH SUMMARY")
    print("="*80)
    print(f"Total queries tested: {len(queries)}")
    print(f"Successful searches: {successful_searches}")
    print(f"Average search time: {total_time/successful_searches:.2f} ms")
    print(f"Total search time: {total_time:.2f} ms")
    print(f"Success rate: {successful_searches/len(queries)*100:.1f}%")


if __name__ == "__main__":
    main()
