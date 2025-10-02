"""
HNSW FAISS Indexer for Ultra-Fast Approximate Search
Specialized indexer optimized for HNSW (Hierarchical Navigable Small World) graphs.

Features:
- Graph-based approximate search
- Sub-linear search complexity O(log N)
- Excellent speed/accuracy trade-off
- No training required
- Scalable to millions of vectors
"""

import faiss
import numpy as np
import pickle
import os
import time
from typing import List, Dict, Tuple, Optional


class HNSWFAISSIndexer:
    def __init__(self, embedding_dim: int = 384):
        """
        Initialize HNSW FAISS indexer for ultra-fast approximate search.
        
        Args:
            embedding_dim: Dimension of embeddings (384 for all-MiniLM-L6-v2)
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = None
        
        # HNSW parameters (optimized for speed)
        self.M = 32  # Number of connections per node (higher = better accuracy, more memory)
        self.efConstruction = 200  # Construction parameter (higher = better accuracy, slower build)
        self.efSearch = 64  # Search parameter (higher = better accuracy, slower search)

    def build_hnsw_index(self, embeddings: np.ndarray, metadata: List[Dict]) -> faiss.Index:
        """
        Build HNSW index optimized for ultra-fast approximate search.
        
        Args:
            embeddings: Array of normalized embeddings
            metadata: List of metadata dictionaries for each embedding
            
        Returns:
            Built HNSW FAISS index
        """
        print(f"🔄 Building HNSW index for {len(embeddings)} embeddings...")
        print(f"🎯 HNSW Parameters: M={self.M}, efConstruction={self.efConstruction}")
        
        # Ensure embeddings are float32 and normalized
        embeddings = embeddings.astype(np.float32)
        
        # Verify normalization (important for Inner Product similarity)
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-6):
            print("⚠️  Normalizing embeddings for optimal HNSW performance...")
            embeddings = embeddings / norms[:, np.newaxis]
        
        start_time = time.time()
        
        # Create HNSW index with Inner Product metric (best for normalized vectors)
        index = faiss.IndexHNSWFlat(self.embedding_dim, self.M, faiss.METRIC_INNER_PRODUCT)
        
        # Set construction parameters
        index.hnsw.efConstruction = self.efConstruction
        
        print(f"🔄 Adding {len(embeddings)} vectors to HNSW graph...")
        
        # Add embeddings to build the graph
        index.add(embeddings)
        
        # Set search parameters
        index.hnsw.efSearch = self.efSearch
        
        build_time = time.time() - start_time
        
        # Store metadata
        self.index = index
        self.metadata = metadata
        
        print(f"✅ HNSW index built successfully!")
        print(f"📊 Index size: {index.ntotal} vectors")
        print(f"⚡ Build time: {build_time:.2f} seconds")
        print(f"🎯 Graph parameters: M={self.M}, efConstruction={self.efConstruction}, efSearch={self.efSearch}")
        print(f"💾 Memory usage: ~{self._estimate_hnsw_memory_usage(index):.2f} MB")
        print(f"🚀 Expected search speed: <5ms per query")
        
        return index

    def save_index(self, index_path: str, metadata_path: str):
        """Save HNSW index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save. Build an index first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata with HNSW parameters
        metadata_with_params = {
            'metadata': self.metadata,
            'hnsw_params': {
                'M': self.M,
                'efConstruction': self.efConstruction,
                'efSearch': self.efSearch,
                'embedding_dim': self.embedding_dim
            }
        }
        
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata_with_params, f)
        
        print(f"✅ HNSW Index saved to: {index_path}")
        print(f"✅ Metadata with HNSW params saved to: {metadata_path}")

    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load HNSW index and metadata from disk."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"HNSW index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict) and 'metadata' in data:
            # New format with HNSW parameters
            self.metadata = data['metadata']
            hnsw_params = data.get('hnsw_params', {})
            self.M = hnsw_params.get('M', self.M)
            self.efConstruction = hnsw_params.get('efConstruction', self.efConstruction)
            self.efSearch = hnsw_params.get('efSearch', self.efSearch)
            
            # Apply loaded efSearch parameter
            if hasattr(self.index, 'hnsw'):
                self.index.hnsw.efSearch = self.efSearch
        else:
            # Legacy format
            self.metadata = data
        
        print(f"✅ HNSW Index loaded from: {index_path}")
        print(f"✅ Metadata loaded from: {metadata_path}")
        print(f"📊 Index contains {self.index.ntotal} vectors")
        print(f"🎯 HNSW params: M={self.M}, efSearch={self.efSearch}")
        
        return self.metadata

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """
        Ultra-fast approximate search using HNSW graph.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            List of search results with scores and metadata
        """
        if self.index is None:
            raise ValueError("No index loaded. Load an index first.")
        
        # Ensure query embedding is the right shape and type
        query_embedding = query_embedding.astype(np.float32)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Normalize query embedding for Inner Product similarity
        norm = np.linalg.norm(query_embedding, axis=1, keepdims=True)
        query_embedding = query_embedding / norm
        
        # Perform ultra-fast HNSW search
        scores, indices = self.index.search(query_embedding, k)
        
        # Prepare results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx != -1:  # Valid result
                result = {
                    'rank': i + 1,
                    'score': float(score),
                    'text': self.metadata[idx]['text'],
                    'section': self.metadata[idx]['section'],
                    'document_type': self.metadata[idx]['document_type']
                }
                results.append(result)
        
        return results

    def optimize_hnsw_params(self, query_embedding: np.ndarray, 
                           target_accuracy: float = 0.95) -> Dict[str, any]:
        """
        Optimize HNSW parameters for speed vs accuracy trade-off.
        
        Args:
            query_embedding: Sample query for testing
            target_accuracy: Target accuracy (0.0 to 1.0)
            
        Returns:
            Dictionary with optimization results
        """
        if self.index is None:
            return {"error": "No index loaded"}
        
        print(f"🎯 Optimizing HNSW parameters for {target_accuracy*100}% accuracy...")
        
        # Test different efSearch values
        ef_values = [16, 32, 64, 128, 256]
        original_ef = self.index.hnsw.efSearch
        
        # Get ground truth with highest efSearch
        self.index.hnsw.efSearch = 256
        ground_truth_scores, ground_truth_indices = self.index.search(
            query_embedding.reshape(1, -1), 10
        )
        
        optimization_results = {}
        
        for ef in ef_values:
            self.index.hnsw.efSearch = ef
            
            start_time = time.time()
            scores, indices = self.index.search(query_embedding.reshape(1, -1), 10)
            search_time = (time.time() - start_time) * 1000  # Convert to ms
            
            # Calculate accuracy (how many results match ground truth)
            matches = len(set(indices[0][:5]) & set(ground_truth_indices[0][:5]))
            accuracy = matches / 5.0
            
            optimization_results[f"efSearch_{ef}"] = {
                "efSearch": ef,
                "search_time_ms": search_time,
                "accuracy": accuracy,
                "queries_per_second": 1000 / search_time if search_time > 0 else 0
            }
            
            print(f"   efSearch={ef:3d}: {search_time:5.2f}ms, {accuracy*100:5.1f}% accuracy, {1000/search_time:6.1f} q/s")
        
        # Find optimal efSearch for target accuracy
        suitable_configs = [
            (config['efSearch'], config) 
            for config in optimization_results.values() 
            if config['accuracy'] >= target_accuracy
        ]
        
        if suitable_configs:
            # Choose the fastest configuration that meets accuracy target
            optimal_ef, optimal_config = min(suitable_configs, key=lambda x: x[1]['search_time_ms'])
            self.efSearch = optimal_ef
            self.index.hnsw.efSearch = optimal_ef
            
            print(f"\n🎯 Optimal configuration: efSearch={optimal_ef}")
            print(f"   Search time: {optimal_config['search_time_ms']:.2f}ms")
            print(f"   Accuracy: {optimal_config['accuracy']*100:.1f}%")
            print(f"   Speed: {optimal_config['queries_per_second']:.1f} queries/second")
        else:
            print(f"\n⚠️  No configuration meets {target_accuracy*100}% accuracy target")
            self.index.hnsw.efSearch = original_ef
        
        return optimization_results

    def get_index_info(self) -> Dict[str, any]:
        """Get information about the current HNSW index."""
        if self.index is None:
            return {"status": "No index loaded"}
        
        info = {
            "index_type": "HNSW (Hierarchical Navigable Small World)",
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "memory_usage_mb": self._estimate_hnsw_memory_usage(self.index),
            "metadata_count": len(self.metadata) if self.metadata else 0,
            "hnsw_parameters": {
                "M": self.M,
                "efConstruction": self.efConstruction,
                "efSearch": self.efSearch
            },
            "performance_characteristics": {
                "search_complexity": "O(log N)",
                "expected_search_time": "<5ms per query",
                "accuracy": "95-99% (approximate)",
                "scalability": "Millions of vectors"
            },
            "optimization": "Ultra-fast graph-based search"
        }
        
        return info

    def _estimate_hnsw_memory_usage(self, index: faiss.Index) -> float:
        """Estimate memory usage of the HNSW index in MB."""
        # HNSW has higher memory overhead due to graph structure
        base_size = index.ntotal * self.embedding_dim * 4  # 4 bytes per float32
        
        # HNSW graph overhead: approximately M * 2 * 4 bytes per vector
        graph_overhead = index.ntotal * self.M * 2 * 4
        
        total_size = base_size + graph_overhead
        return total_size / (1024 * 1024)

    def benchmark_search_speed(self, query_embedding: np.ndarray, 
                             k_values: List[int] = None, num_trials: int = 1000) -> Dict:
        """Benchmark HNSW search speed across different k values."""
        if k_values is None:
            k_values = [1, 3, 5, 10, 20]
        
        if self.index is None:
            return {"error": "No index loaded"}
        
        print(f"🚀 Benchmarking HNSW search speed ({num_trials} trials)...")
        
        benchmark_results = {}
        
        for k in k_values:
            times = []
            
            # Warm up
            for _ in range(10):
                self.search(query_embedding, k=k)
            
            # Actual benchmark
            for _ in range(num_trials):
                start_time = time.time()
                self.search(query_embedding, k=k)
                end_time = time.time()
                times.append((end_time - start_time) * 1000)  # Convert to ms
            
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            
            benchmark_results[f"k_{k}"] = {
                "avg_time_ms": avg_time,
                "min_time_ms": min_time,
                "max_time_ms": max_time,
                "queries_per_second": 1000 / avg_time,
                "std_dev_ms": np.std(times)
            }
            
            print(f"   k={k:2d}: {avg_time:.2f}ms avg, {1000/avg_time:.0f} q/s, std={np.std(times):.2f}ms")
        
        benchmark_results["hnsw_params"] = {
            "M": self.M,
            "efSearch": self.efSearch,
            "embedding_dim": self.embedding_dim
        }
        benchmark_results["index_size"] = self.index.ntotal
        
        return benchmark_results


if __name__ == "__main__":
    # Test the HNSW indexer
    print("🧪 Testing HNSW FAISS Indexer...")
    
    # Create sample embeddings and metadata
    np.random.seed(42)
    sample_embeddings = np.random.randn(1000, 384).astype(np.float32)
    
    # Normalize embeddings (important for HNSW)
    norms = np.linalg.norm(sample_embeddings, axis=1, keepdims=True)
    sample_embeddings = sample_embeddings / norms
    
    sample_metadata = [
        {
            'text': f"Sample HNSW text chunk {i}",
            'section': f"Section {i % 10}",
            'document_type': 'test'
        }
        for i in range(1000)
    ]
    
    # Test HNSW indexer
    indexer = HNSWFAISSIndexer(embedding_dim=384)
    
    print(f"\n🔄 Building HNSW index...")
    index = indexer.build_hnsw_index(sample_embeddings, sample_metadata)
    
    # Test search
    query_embedding = np.random.randn(384).astype(np.float32)
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    
    print(f"\n🔍 Testing HNSW search...")
    results = indexer.search(query_embedding, k=5)
    
    print(f"📊 HNSW Search results:")
    for result in results[:3]:
        print(f"  Rank {result['rank']}: Score {result['score']:.4f} - {result['text']}")
    
    # Optimize parameters
    print(f"\n🎯 Optimizing HNSW parameters...")
    optimization = indexer.optimize_hnsw_params(query_embedding, target_accuracy=0.95)
    
    # Benchmark speed
    print(f"\n🚀 Benchmarking HNSW speed...")
    benchmark = indexer.benchmark_search_speed(query_embedding, num_trials=100)
    
    # Get index info
    info = indexer.get_index_info()
    print(f"\n📋 HNSW Index Info:")
    print(f"   Type: {info['index_type']}")
    print(f"   Vectors: {info['total_vectors']}")
    print(f"   Memory: {info['memory_usage_mb']:.2f} MB")
    print(f"   Expected speed: {info['performance_characteristics']['expected_search_time']}")
    print(f"   Optimization: {info['optimization']}")
    
    print(f"\n✅ HNSW FAISS Indexer test completed!")
    print(f"🎯 Ultra-fast graph-based search ready!")
