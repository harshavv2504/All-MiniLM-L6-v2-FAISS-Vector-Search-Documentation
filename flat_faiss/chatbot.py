"""
FAISS Search Chatbot
Interactive chatbot for searching IndiVillage document with latency tracking.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import normalize_embeddings
from typing import List, Dict
import pickle
import os
import time


class SearchChatbot:
    """Interactive search chatbot."""
    
    def __init__(self):
        self.model = None
        self.index = None
        self.documents = []
        self.metadata = []
        self.is_ready = False
    
    def initialize(self):
        """Load index and model once."""
        print("🤖 Initializing Search Chatbot...")
        
        # Load index
        if not os.path.exists('models/index.faiss') or not os.path.exists('models/metadata.pkl'):
            print("❌ No index found. Run 'python build_index.py' first.")
            return False
        
        print("📚 Loading search index...")
        self.index = faiss.read_index('models/index.faiss')
        
        with open('models/metadata.pkl', 'rb') as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.metadata = data['metadata']
        
        print(f"✅ Index loaded with {self.index.ntotal} vectors")
        
        # Load model
        print("🧠 Loading Sentence Transformer model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Model loaded and ready")
        
        self.is_ready = True
        print("🚀 Chatbot ready! Ask me anything about IndiVillage.")
        return True
    
    def search(self, query: str) -> Dict:
        """Search for relevant content."""
        if not self.is_ready:
            return {"error": "Chatbot not initialized"}
        
        # Time the search
        start_time = time.time()
        
        # Generate query embedding
        query_embedding = self.model.encode([query], convert_to_tensor=True)
        query_embedding = normalize_embeddings(query_embedding)
        query_embedding_np = query_embedding.cpu().numpy()
        
        # Search for top 3 results
        scores, indices = self.index.search(query_embedding_np, 3)
        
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
                'document_type': self.metadata[idx].get('document_type', 'unknown')
            })
        
        return {
            'query': query,
            'results': results,
            'latency_ms': search_time,
            'total_results': len(results)
        }
    
    def format_response(self, search_result: Dict) -> str:
        """Format search results for display."""
        if 'error' in search_result:
            return f"❌ {search_result['error']}"
        
        response = f"🔍 **Query:** {search_result['query']}\n"
        response += f"⚡ **Search Time:** {search_result['latency_ms']:.2f} ms\n"
        response += f"📊 **Found:** {search_result['total_results']} results\n\n"
        
        for result in search_result['results']:
            doc_type = result.get('document_type', 'unknown')
            response += f"**{result['rank']}. Score: {result['score']:.4f}**\n"
            response += f"📄 Document Type: {doc_type.upper()}\n"
            response += f"📁 Section: {result['section']}\n"
            response += f"📝 Full Content:\n{result['text']}\n"
            response += "=" * 80 + "\n\n"
        
        return response


def main():
    """Run the interactive chatbot."""
    chatbot = SearchChatbot()
    
    # Initialize
    if not chatbot.initialize():
        return
    
    print("\n" + "="*60)
    print("🤖 INDIVILLAGE SEARCH CHATBOT")
    print("="*60)
    print("Ask me anything about IndiVillage!")
    print("Type 'quit' to exit, 'help' for examples")
    print("-" * 60)
    
    while True:
        try:
            # Get user input
            query = input("\n❓ Your question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if query.lower() == 'help':
                print("\n📋 Example questions:")
                print("• What services does IndiVillage offer?")
                print("• Who is the CEO?")
                print("• What awards has the company won?")
                print("• How do I contact IndiVillage?")
                print("• What is IndiVillage's social impact?")
                continue
            
            if not query:
                print("Please enter a question.")
                continue
            
            # Search and display results
            print("\n🔍 Searching...")
            result = chatbot.search(query)
            response = chatbot.format_response(result)
            print(response)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
