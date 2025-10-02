"""
FAISS + Sentence Transformers Document Search
Clean search implementation that loads pre-built indexes.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import normalize_embeddings
from typing import List, Dict
import pickle
import os


class DocumentSearch:
    """Clean document search implementation."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = None  # Load model only when needed
        self.model_name = model_name
        self.index = None
        self.documents = []
        self.metadata = []
    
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
        """Load model only when needed."""
        if self.model is None:
            print("Loading Sentence Transformer model...")
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded.")
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for similar documents."""
        if self.index is None:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Load model only when searching
        self._load_model()
        
        # Generate query embedding
        query_embedding = self.model.encode([query], convert_to_tensor=True)
        query_embedding = normalize_embeddings(query_embedding)
        query_embedding_np = query_embedding.cpu().numpy()
        
        # Search
        scores, indices = self.index.search(query_embedding_np, k)
        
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
        
        return results


def main():
    """Test the document search system."""
    search_system = DocumentSearch()
    
    # Load existing index
    search_system.load_index()
    
    # Test searches
    queries = [
        "What services does IndiVillage offer?",
        "Who is the CEO?",
        "What awards has the company won?",
        "How do I contact IndiVillage?"
    ]
    
    print("\n" + "="*60)
    print("SEARCH RESULTS")
    print("="*60)
    
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 40)
        
        results = search_system.search(query, k=3)
        
        for result in results:
            doc_type = result.get('document_type', 'unknown')
            print(f"Rank {result['rank']}: Score {result['score']:.4f}")
            print(f"Document Type: {doc_type.upper()}")
            print(f"Section: {result['section']}")
            print(f"Text: {result['text'][:200]}...")
            print()


if __name__ == "__main__":
    main()