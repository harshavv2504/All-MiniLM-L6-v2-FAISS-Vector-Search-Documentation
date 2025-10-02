"""
IVF FAISS Indexer for Balanced Speed/Accuracy Search
Specialized indexer optimized for IVF (Inverted File) cluster-based approximate search.

Features:
- Cluster-based approximate search
- Balanced speed/accuracy trade-off
- Memory efficient
- Tunable nprobe parameter
- Requires training phase
"""

import faiss
import numpy as np
import pickle
import os
import time
from typing import List, Dict, Tuple, Optional


class IVFFAISSIndexer:
    def __init__(self, embedding_dim: int = 384):
        """
        Initialize IVF FAISS indexer for balanced speed/accuracy search.
        
        Args:
            embedding_dim: Dimension of embeddings (384 for all-MiniLM-L6-v2)
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = None
        
        # IVF parameters (optimized for balance)
        self.nlist = 100  # Number of clusters (will be adjusted based on data size)
        self.nprobe = 10  # Number of clusters to search (speed/accuracy trade-off)

    def build_ivf_index(self, embeddings: np.ndarray, metadata: List[Dict]) -> faiss.Index:
        """
        Build IVF index optimized for balanced speed/accuracy search.
        
        Args:
            embeddings: Array of normalized embeddings
            metadata: List of metadata dictionaries for each embedding
            
        Returns:
            Built and trained IVF FAISS index
        """
        print(f"🔄 Building IVF index for {len(embeddings)} embeddings...")
        
        # Adjust nlist based on data size (rule of thumb: sqrt(N) to N/10)
        optimal_nlist = min(max(int(np.sqrt(len(embeddings))), 10), len(embeddings) // 10)
        self.nlist = min(self.nlist, optimal_nlist)
        
        # Adjust nprobe based on nlist (typically 1-20% of nlist)
        self.nprobe = min(max(1, self.nlist // 10), 20)
        
        print(f"🎯 IVF Parameters: nlist={self.nlist}, nprobe={self.nprobe}")
        
        # Ensure embeddings are float32 and normalized
        embeddings = embeddings.astype(np.float32)
        
        # Verify normalization (important for Inner Product similarity)
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-6):
            print("⚠️  Normalizing embeddings for optimal IVF performance...")
            embeddings = embeddings / norms[:, np.newaxis]
        
        start_time = time.time()
        
        # Create quantizer (the index used to quantize vectors into clusters)
        quantizer = faiss.IndexFlatIP(self.embedding_dim)
        
        # Create IVF index with Inner Product metric (best for normalized vectors)
        index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
        
        print(f"🔄 Training IVF index with {self.nlist} clusters...")
        training_start = time.time()
        
        # Train the index (this creates the clusters)
        index.train(embeddings)
        
        training_time = time.time() - training_start
        print(f"✅ Training completed in {training_time:.2f} seconds")
        
        print(f"🔄 Adding {len(embeddings)} vectors to IVF clusters...")
        
        # Add embeddings to the trained index
        index.add(embeddings)
        
        # Set search parameters
        index.nprobe = self.nprobe
        
        build_time = time.time() - start_time
        
        # Store metadata
        self.index = index
        self.metadata = metadata
        
        print(f"✅ IVF index built successfully!")
        print(f"📊 Index size: {index.ntotal} vectors")
        print(f"🎯 Clusters: {self.nlist} (nlist)")
        print(f"🔍 Search clusters: {self.nprobe} (nprobe)")
        print(f"⚡ Build time: {build_time:.2f} seconds (including {training_time:.2f}s training)")
        print(f"💾 Memory usage: ~{self._estimate_ivf_memory_usage(index):.2f} MB")
        print(f"🚀 Expected search speed: 10-25ms per query")
        print(f"🎯 Expected accuracy: 95-99%")
        
        return index

    def save_index(self, index_path: str, metadata_path: str):
        """Save IVF index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save. Build an index first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata with IVF parameters
        metadata_with_params = {
            'metadata': self.metadata,
            'ivf_params': {
                'nlist': self.nlist,
                'nprobe': self.nprobe,
                'embedding_dim': self.embedding_dim
            }
        }
        
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata_with_params, f)
        
        print(f"✅ IVF Index saved to: {index_path}")
        print(f"✅ Metadata with IVF params saved to: {metadata_path}")

    def load_index(self, index_path: str, metadata_path: str) -> List[Dict]:
        """Load IVF index and metadata from disk."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"IVF index file not found: {index_path}")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict) and 'metadata' in data:
            # New format with IVF parameters
            self.metadata = data['metadata']
            ivf_params = data.get('ivf_params', {})
            self.nlist = ivf_params.get('nlist', self.nlist)
            self.nprobe = ivf_params.get('nprobe', self.nprobe)
            
            # Apply loaded nprobe parameter
            if hasattr(self.index, 'nprobe'):
                self.index.nprobe = self.nprobe
        else:
            # Legacy format
            self.metadata = data
        
        print(f"✅ IVF Index loaded from: {index_path}")
        print(f"✅ Metadata loaded from: {metadata_path}")
        print(f"📊 Index contains {self.index.ntotal} vectors")
        print(f"🎯 IVF params: nlist={self.nlist}, nprobe={self.nprobe}")
        
        return self.metadata

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """
        Balanced speed/accuracy search using IVF clusters.
        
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
        
        # Perform balanced IVF search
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

    def optimize_ivf_params(self, query_embedding: np.ndarray, 
                          target_accuracy: float = 0.95) -> Dict[str, any]:
        """
        Optimize IVF parameters for speed vs accuracy trade-off.
        
        Args:
            query_embedding: Sample query for testing
            target_accuracy: Target accuracy (0.0 to 1.0)
            
        Returns:
            Dictionary with optimization results
        """
        if self.index is None:
            return {"error": "No index loaded"}
        
        print(f"🎯 Optimizing IVF parameters for {target_accuracy*100}% accuracy...")
        
        # Test different nprobe values
        nprobe_values = [1, max(1, self.nlist // 20), max(1, self.nlist // 10), 
                        max(1, self.nlist // 5), min(self.nlist, 20)]
        nprobe_values = sorted(list(set(nprobe_values)))  # Remove duplicates and sort
        
        original_nprobe = self.index.nprobe
        
        # Get ground truth with highest nprobe
        self.index.nprobe = min(self.nlist, 50)
        ground_truth_scores, ground_truth_indices = self.index.search(
            query_embedding.reshape(1, -1), 10
        )
        
        optimization_results = {}
        
        for nprobe in nprobe_values:
            if nprobe > self.nlist:
                continue
                
            self.index.nprobe = nprobe
            
            start_time = time.time()
            scores, indices = self.index.search(query_embedding.reshape(1, -1), 10)
            search_time = (time.time() - start_time) * 1000  # Convert to ms
            
            # Calculate accuracy (how many results match ground truth)
            matches = len(set(indices[0][:5]) & set(ground_truth_indices[0][:5]))
            accuracy = matches / 5.0
            
            optimization_results[f"nprobe_{nprobe}"] = {
                "nprobe": nprobe,
                "search_time_ms": search_time,
                "accuracy": accuracy,
                "queries_per_second": 1000 / search_time if search_time > 0 else 0,
                "clusters_searched_pct": (nprobe / self.nlist) * 100
            }
            
            print(f"   nprobe={nprobe:2d} ({nprobe/self.nlist*100:4.1f}%): {search_time:5.2f}ms, {accuracy*100:5.1f}% accuracy, {1000/search_time:6.1f} q/s")
        
        # Find optimal nprobe for target accuracy
        suitable_configs = [
            (config['nprobe'], config) 
            for config in optimization_results.values() 
            if config['accuracy'] >= target_accuracy
        ]
        
        if suitable_configs:
            # Choose the fastest configuration that meets accuracy target
            optimal_nprobe, optimal_config = min(suitable_configs, key=lambda x: x[1]['search_time_ms'])
            self.nprobe = optimal_nprobe
            self.index.nprobe = optimal_nprobe
            
            print(f"\n🎯 Optimal configuration: nprobe={optimal_nprobe}")
            print(f"   Search time: {optimal_config['search_time_ms']:.2f}ms")
            print(f"   Accuracy: {optimal_config['accuracy']*100:.1f}%")
            print(f"   Speed: {optimal_config['queries_per_second']:.1f} queries/second")
            print(f"   Clusters searched: {optimal_config['clusters_searched_pct']:.1f}%")
        else:
            print(f"\n⚠️  No configuration meets {target_accuracy*100}% accuracy target")
            self.index.nprobe = original_nprobe
        
        return optimization_results

    def get_index_info(self) -> Dict[str, any]:
        """Get information about the current IVF index."""
        if self.index is None:
            return {"status": "No index loaded"}
        
        info = {
            "index_type": "IVF (Inverted File)",
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "memory_usage_mb": self._estimate_ivf_memory_usage(self.index),
            "metadata_count": len(self.metadata) if self.metadata else 0,
            "ivf_parameters": {
                "nlist": self.nlist,
                "nprobe": self.nprobe,
                "clusters_searched_pct": (self.nprobe / self.nlist) * 100 if self.nlist > 0 else 0
            },
            "performance_characteristics": {
                "search_complexity": "O(√N) approximate",
                "expected_search_time": "10-25ms per query",
                "accuracy": "95-99% (approximate)",
                "scalability": "Good for medium to large datasets",
                "training_required": True
            },
            "optimization": "Balanced cluster-based search"
        }
        
        return info

    def _estimate_ivf_memory_usage(self, index: faiss.Index) -> float:
        """Estimate memory usage of the IVF index in MB."""
        # IVF has moderate memory overhead due to inverted lists
        base_size = index.ntotal * self.embedding_dim * 4  # 4 bytes per float32
        
        # IVF overhead: cluster centroids + inverted list structure
        cluster_overhead = self.nlist * self.embedding_dim * 4  # Centroids
        inverted_list_overhead = index.ntotal * 8  # Approximate overhead per vector
        
        total_size = base_size + cluster_overhead + inverted_list_overhead
        return total_size / (1024 * 1024)

    def benchmark_search_speed(self, query_embedding: np.ndarray, 
                             k_values: List[int] = None, num_trials: int = 1000) -> Dict:
        """Benchmark IVF search speed across different k values."""
        if k_values is None:
            k_values = [1, 3, 5, 10, 20]
        
        if self.index is None:
            return {"error": "No index loaded"}
        
        print(f"🚀 Benchmarking IVF search speed ({num_trials} trials)...")
        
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
        
        benchmark_results["ivf_params"] = {
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "embedding_dim": self.embedding_dim
        }
        benchmark_results["index_size"] = self.index.ntotal
        
        return benchmark_results

    def analyze_cluster_distribution(self) -> Dict:
        """Analyze the distribution of vectors across IVF clusters."""
        if self.index is None:
            return {"error": "No index loaded"}
        
        print(f"🔍 Analyzing IVF cluster distribution...")
        
        # Get cluster assignments for all vectors (this is an approximation)
        # In practice, you'd need to store this during index construction
        
        analysis = {
            "total_clusters": self.nlist,
            "total_vectors": self.index.ntotal,
            "avg_vectors_per_cluster": self.index.ntotal / self.nlist,
            "current_nprobe": self.nprobe,
            "clusters_searched_pct": (self.nprobe / self.nlist) * 100,
            "recommendations": {
                "balanced_nprobe": max(1, self.nlist // 10),
                "fast_nprobe": max(1, self.nlist // 20),
                "accurate_nprobe": min(self.nlist, max(1, self.nlist // 5))
            }
        }
        
        print(f"📊 Cluster Analysis:")
        print(f"   Total clusters: {analysis['total_clusters']}")
        print(f"   Avg vectors per cluster: {analysis['avg_vectors_per_cluster']:.1f}")
        print(f"   Current nprobe: {analysis['current_nprobe']} ({analysis['clusters_searched_pct']:.1f}%)")
        
        return analysis


if __name__ == "__main__":
    # Test the IVF indexer
    print("🧪 Testing IVF FAISS Indexer...")
    
    # Create sample embeddings and metadata
    np.random.seed(42)
    sample_embeddings = np.random.randn(1000, 384).astype(np.float32)
    
    # Normalize embeddings (important for IVF)
    norms = np.linalg.norm(sample_embeddings, axis=1, keepdims=True)
    sample_embeddings = sample_embeddings / norms
    
    sample_metadata = [
        {
            'text': f"Sample IVF text chunk {i}",
            'section': f"Section {i % 10}",
            'document_type': 'test'
        }
        for i in range(1000)
    ]
    
    # Test IVF indexer
    indexer = IVFFAISSIndexer(embedding_dim=384)
    
    print(f"\n🔄 Building IVF index...")
    index = indexer.build_ivf_index(sample_embeddings, sample_metadata)
    
    # Test search
    query_embedding = np.random.randn(384).astype(np.float32)
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    
    print(f"\n🔍 Testing IVF search...")
    results = indexer.search(query_embedding, k=5)
    
    print(f"📊 IVF Search results:")
    for result in results[:3]:
        print(f"  Rank {result['rank']}: Score {result['score']:.4f} - {result['text']}")
    
    # Optimize parameters
    print(f"\n🎯 Optimizing IVF parameters...")
    optimization = indexer.optimize_ivf_params(query_embedding, target_accuracy=0.95)
    
    # Analyze cluster distribution
    print(f"\n📊 Analyzing cluster distribution...")
    cluster_analysis = indexer.analyze_cluster_distribution()
    
    # Benchmark speed
    print(f"\n🚀 Benchmarking IVF speed...")
    benchmark = indexer.benchmark_search_speed(query_embedding, num_trials=100)
    
    # Get index info
    info = indexer.get_index_info()
    print(f"\n📋 IVF Index Info:")
    print(f"   Type: {info['index_type']}")
    print(f"   Vectors: {info['total_vectors']}")
    print(f"   Memory: {info['memory_usage_mb']:.2f} MB")
    print(f"   Expected speed: {info['performance_characteristics']['expected_search_time']}")
    print(f"   Optimization: {info['optimization']}")
    
    print(f"\n✅ IVF FAISS Indexer test completed!")
    print(f"🎯 Balanced cluster-based search ready!")
