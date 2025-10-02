"""
HNSW Document Search System
Ultra-fast document search using HNSW (Hierarchical Navigable Small World) graph-based indexing.
"""

import os
import sys
import time
from typing import List, Dict, Optional

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from sentence_transformer_embedder import SentenceTransformerEmbedder
from hnsw_faiss_indexer import HNSWFAISSIndexer


class HNSWDocumentSearch:
    def __init__(self):
        """Initialize the ultra-fast HNSW document search system."""
        self.embedder = None
        self.indexer = None
        self.metadata = None
        self.is_loaded = False

    def load_index(self):
        """Load the HNSW index and pre-load the Sentence Transformer model."""
        if not os.path.exists('models/hnsw_index.faiss'):
            raise FileNotFoundError("HNSW index not found. Please run 'python build_index.py' first.")
        
        if not os.path.exists('models/hnsw_metadata.pkl'):
            raise FileNotFoundError("HNSW metadata not found. Please run 'python build_index.py' first.")
        
        # Initialize and pre-load embedder
        print("🔄 Initializing Sentence Transformer embedder...")
        self.embedder = SentenceTransformerEmbedder()
        self.embedder.load_model()  # Pre-load for fast queries
        
        # Initialize HNSW indexer
        self.indexer = HNSWFAISSIndexer(embedding_dim=384)
        
        # Load HNSW index and metadata
        self.metadata = self.indexer.load_index('models/hnsw_index.faiss', 'models/hnsw_metadata.pkl')
        
        self.is_loaded = True
        print("✅ Ultra-fast HNSW search system loaded and ready!")

    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Ultra-fast search using HNSW graph.
        
        Args:
            query: Search query string
            k: Number of results to return
            
        Returns:
            List of search results
        """
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        # Generate query embedding (fast local processing)
        query_embedding = self.embedder.get_embedding(query)
        
        # Search using HNSW graph (ultra-fast)
        results = self.indexer.search(query_embedding, k=k)
        
        return results

    def search_with_timing(self, query: str, k: int = 5) -> Dict:
        """
        Ultra-fast search with detailed timing information.
        
        Args:
            query: Search query string
            k: Number of results to return
            
        Returns:
            Dictionary with results and timing info
        """
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        # Measure total search time
        start_time = time.time()
        
        # Generate query embedding
        embedding_start = time.time()
        query_embedding = self.embedder.get_embedding(query)
        embedding_time = (time.time() - embedding_start) * 1000
        
        # Search using HNSW
        search_start = time.time()
        results = self.indexer.search(query_embedding, k=k)
        search_time = (time.time() - search_start) * 1000
        
        total_time = (time.time() - start_time) * 1000
        
        return {
            'query': query,
            'results': results,
            'search_time_ms': total_time,
            'embedding_time_ms': embedding_time,
            'hnsw_search_time_ms': search_time,
            'total_results': len(results),
            'model_info': {
                'model': 'all-MiniLM-L6-v2',
                'dimensions': 384,
                'index_type': 'HNSW',
                'local_processing': True
            },
            'hnsw_info': self.indexer.get_index_info()['hnsw_parameters']
        }

    def get_system_info(self) -> Dict:
        """Get information about the HNSW search system."""
        if not self.is_loaded:
            return {"status": "Not loaded"}
        
        index_info = self.indexer.get_index_info()
        
        return {
            "model": "all-MiniLM-L6-v2",
            "dimensions": 384,
            "index_type": "HNSW (Hierarchical Navigable Small World)",
            "local_processing": True,
            "api_cost": "Free",
            "index_info": index_info,
            "total_documents": len(self.metadata) if self.metadata else 0,
            "optimization": "Ultra-fast graph-based search",
            "status": "Ready"
        }

    def benchmark_hnsw_search(self, queries: List[str], k: int = 5) -> Dict:
        """Benchmark ultra-fast HNSW search performance."""
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        print(f"🚀 Benchmarking ultra-fast HNSW search with {len(queries)} queries...")
        
        total_time = 0
        total_embedding_time = 0
        total_search_time = 0
        all_results = []
        
        for i, query in enumerate(queries):
            result = self.search_with_timing(query, k=k)
            total_time += result['search_time_ms']
            total_embedding_time += result['embedding_time_ms']
            total_search_time += result['hnsw_search_time_ms']
            all_results.append(result)
            
            if (i + 1) % 10 == 0:
                print(f"   Processed {i + 1}/{len(queries)} queries...")
        
        avg_time = total_time / len(queries)
        avg_embedding_time = total_embedding_time / len(queries)
        avg_search_time = total_search_time / len(queries)
        
        benchmark_results = {
            'total_queries': len(queries),
            'total_time_ms': total_time,
            'average_time_ms': avg_time,
            'average_embedding_time_ms': avg_embedding_time,
            'average_hnsw_search_time_ms': avg_search_time,
            'min_time_ms': min(r['search_time_ms'] for r in all_results),
            'max_time_ms': max(r['search_time_ms'] for r in all_results),
            'queries_per_second': 1000 / avg_time if avg_time > 0 else 0,
            'model': 'all-MiniLM-L6-v2 + HNSW',
            'performance_class': 'Ultra-fast local',
            'results': all_results
        }
        
        return benchmark_results

    def optimize_hnsw_parameters(self, test_query: str = "What services does IndiVillage offer?") -> Dict:
        """Optimize HNSW parameters for speed vs accuracy."""
        if not self.is_loaded:
            raise ValueError("System not loaded. Call load_index() first.")
        
        print(f"🎯 Optimizing HNSW parameters...")
        
        # Generate test query embedding
        query_embedding = self.embedder.get_embedding(test_query)
        
        # Run optimization
        optimization_results = self.indexer.optimize_hnsw_params(query_embedding, target_accuracy=0.95)
        
        return {
            'test_query': test_query,
            'optimization_results': optimization_results,
            'current_params': self.indexer.get_index_info()['hnsw_parameters'],
            'recommendation': 'Parameters optimized for 95% accuracy'
        }


def main():
    """Test the ultra-fast HNSW document search system."""
    print(f"\n{'='*70}")
    print(f"🚀 TESTING ULTRA-FAST HNSW SEARCH SYSTEM")
    print(f"{'='*70}")
    
    try:
        # Initialize search system
        search_system = HNSWDocumentSearch()
        search_system.load_index()
        
        # Get system info
        info = search_system.get_system_info()
        print(f"\n📊 HNSW System Information:")
        print(f"   Model: {info['model']}")
        print(f"   Dimensions: {info['dimensions']}")
        print(f"   Index type: {info['index_type']}")
        print(f"   Local processing: {info['local_processing']}")
        print(f"   API cost: {info['api_cost']}")
        print(f"   Total documents: {info['total_documents']}")
        print(f"   Memory usage: {info['index_info']['memory_usage_mb']:.2f} MB")
        print(f"   Expected speed: {info['index_info']['performance_characteristics']['expected_search_time']}")
        print(f"   Search complexity: {info['index_info']['performance_characteristics']['search_complexity']}")
        
        # Test ultra-fast searches
        test_queries = [
            "What services does IndiVillage offer?",
            "Who is the CEO of the company?",
            "What awards has IndiVillage won?",
            "How can I contact IndiVillage?",
            "What makes IndiVillage different from competitors?",
            "What is the company's experience in technology?",
            "What industries does IndiVillage serve?",
            "What are the company's core values?"
        ]
        
        print(f"\n🔍 Testing {len(test_queries)} ultra-fast HNSW queries...")
        print(f"{'='*70}")
        
        total_time = 0
        total_embedding_time = 0
        total_search_time = 0
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{i}. Query: {query}")
            print("-" * 60)
            
            search_result = search_system.search_with_timing(query, k=3)
            total_time += search_result['search_time_ms']
            total_embedding_time += search_result['embedding_time_ms']
            total_search_time += search_result['hnsw_search_time_ms']
            
            print(f"⚡ Total Time: {search_result['search_time_ms']:.2f} ms")
            print(f"🧠 Embedding: {search_result['embedding_time_ms']:.2f} ms")
            print(f"🎯 HNSW Search: {search_result['hnsw_search_time_ms']:.2f} ms")
            print(f"🚀 Speed: {1000/search_result['search_time_ms']:.1f} queries/sec")
            print(f"🤖 Model: {search_result['model_info']['model']} ({search_result['model_info']['dimensions']}D)")
            print(f"📊 Results: {search_result['total_results']}")
            
            for result in search_result['results']:
                doc_type = result.get('document_type', 'unknown')
                print(f"\n  📄 Rank {result['rank']}: Score {result['score']:.4f}")
                print(f"  📁 Document Type: {doc_type.upper()}")
                print(f"  📂 Section: {result['section']}")
                print(f"  📝 Text: {result['text'][:150]}...")
        
        # Ultra-fast performance summary
        avg_time = total_time / len(test_queries)
        avg_embedding_time = total_embedding_time / len(test_queries)
        avg_search_time = total_search_time / len(test_queries)
        
        print(f"\n{'='*70}")
        print(f"📊 ULTRA-FAST HNSW PERFORMANCE SUMMARY")
        print(f"{'='*70}")
        print(f"Total queries: {len(test_queries)}")
        print(f"Total time: {total_time:.2f} ms")
        print(f"Average total time: {avg_time:.2f} ms")
        print(f"Average embedding time: {avg_embedding_time:.2f} ms")
        print(f"Average HNSW search time: {avg_search_time:.2f} ms")
        print(f"Queries per second: {1000/avg_time:.2f}")
        print(f"Model: all-MiniLM-L6-v2 (384D) + HNSW")
        print(f"Performance class: Ultra-fast local processing")
        print(f"Graph-based search: O(log N) complexity")
        
        # HNSW parameter optimization
        print(f"\n🎯 Testing HNSW parameter optimization...")
        optimization = search_system.optimize_hnsw_parameters()
        
        print(f"Current HNSW parameters:")
        params = optimization['current_params']
        print(f"  M: {params['M']} (connections per node)")
        print(f"  efConstruction: {params['efConstruction']} (build quality)")
        print(f"  efSearch: {params['efSearch']} (search quality)")
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Please run 'python build_index.py' first to create the HNSW index.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
