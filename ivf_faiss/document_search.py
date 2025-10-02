"""
Document Search for IVF FAISS Project
Provides search functionality using trained IVF index for balanced speed/memory performance.
"""

import faiss
import numpy as np
import pickle
import time
from typing import List, Tuple, Dict, Any
import os
import sys

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from sentence_transformer_embedder import SentenceTransformerEmbedder


class IVFDocumentSearch:
    def __init__(self, models_dir: str = "models"):
        """
        Initialize the IVF Document Search system.
        
        Args:
            models_dir: Directory containing the saved models and metadata
        """
        self.models_dir = models_dir
        self.index = None
        self.metadata = None
        self.embedder = None
        self.chunks = None
        
        print("🔍 IVF Document Search System Initialized")
        print("📊 Index Type: IndexIVFFlat (Cluster-based Approximate Search)")
        print("⚖️ Optimized for: Balanced speed and memory efficiency")
    
    def load_models(self):
        """Load the FAISS index, embeddings, and metadata."""
        try:
            # Load FAISS index
            index_path = os.path.join(self.models_dir, "index_ivf.faiss")
            if not os.path.exists(index_path):
                raise FileNotFoundError(f"IVF index not found at {index_path}. Please run build_index.py first.")
            
            print("🔄 Loading IVF FAISS index...")
            start_time = time.time()
            self.index = faiss.read_index(index_path)
            load_time = time.time() - start_time
            print(f"✅ IVF index loaded in {load_time:.3f} seconds")
            print(f"📊 Index type: {type(self.index).__name__}")
            print(f"🔢 Total vectors: {self.index.ntotal}")
            print(f"🏷️ Clusters (nlist): {self.index.nlist}")
            print(f"🔍 Search clusters (nprobe): {self.index.nprobe}")
            
            # Load metadata
            metadata_path = os.path.join(self.models_dir, "metadata.pkl")
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            
            self.chunks = self.metadata['chunks']
            print(f"📝 Loaded {len(self.chunks)} text chunks")
            
            # Initialize embedder
            self.embedder = SentenceTransformerEmbedder()
            self.embedder.load_model()
            
            print("🎉 All models loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            raise
    
    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Search for similar documents using IVF index.
        
        Args:
            query: Search query text
            top_k: Number of top results to return
            
        Returns:
            List of dictionaries containing search results
        """
        if self.index is None:
            self.load_models()
        
        try:
            # Generate query embedding
            query_embedding = self.embedder.get_embedding(query)
            query_vector = np.array([query_embedding], dtype=np.float32)
            
            # Perform search
            scores, indices = self.index.search(query_vector, top_k)
            
            # Format results
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx != -1:  # Valid result
                    result = {
                        'rank': i + 1,
                        'chunk_id': int(idx),
                        'content': self.chunks[idx],
                        'similarity_score': float(score),
                        'index_type': 'IVF (Cluster-based Approximate)'
                    }
                    results.append(result)
            
            return results
            
        except Exception as e:
            print(f"❌ Search error: {e}")
            return []
    
    def search_with_timing(self, query: str, top_k: int = 3) -> Tuple[List[Dict[str, Any]], float]:
        """
        Search with detailed timing information.
        
        Args:
            query: Search query text
            top_k: Number of top results to return
            
        Returns:
            Tuple of (results, search_time_ms)
        """
        if self.index is None:
            self.load_models()
        
        start_time = time.time()
        results = self.search(query, top_k)
        search_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        return results, search_time
    
    def get_index_info(self) -> Dict[str, Any]:
        """Get information about the loaded IVF index."""
        if self.index is None:
            self.load_models()
        
        return {
            'index_type': 'IndexIVFFlat',
            'total_vectors': self.index.ntotal,
            'dimensions': self.index.d,
            'clusters': self.index.nlist,
            'search_clusters': self.index.nprobe,
            'metric_type': 'Inner Product',
            'is_trained': self.index.is_trained,
            'approximate': True,
            'expected_accuracy': '~90%',
            'memory_efficient': True
        }


def main():
    """Test the IVF document search system."""
    print("🧪 Testing IVF Document Search System\n")
    
    # Initialize search system
    search_system = IVFDocumentSearch()
    
    # Test queries
    test_queries = [
        "What services does IndiVillage offer?",
        "How does the company help with digital transformation?",
        "What is the company's experience with cloud solutions?",
        "Tell me about their technology expertise"
    ]
    
    print("📊 Index Information:")
    info = search_system.get_index_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    print()
    
    # Run test searches
    for i, query in enumerate(test_queries, 1):
        print(f"🔍 Test Query {i}: '{query}'")
        results, search_time = search_system.search_with_timing(query, top_k=3)
        
        print(f"⚡ Search completed in {search_time:.2f}ms")
        print(f"📊 Found {len(results)} results:")
        
        for result in results:
            print(f"\n  📄 Rank {result['rank']} (Score: {result['similarity_score']:.4f})")
            content_preview = result['content'][:200] + "..." if len(result['content']) > 200 else result['content']
            print(f"     {content_preview}")
        
        print("-" * 80)


if __name__ == "__main__":
    main()
