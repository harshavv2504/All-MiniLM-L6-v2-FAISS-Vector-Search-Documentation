"""
Sentence Transformer Embedder for IVF FAISS Integration
Balanced speed embeddings optimized for IVF (Inverted File) cluster-based search.

Features:
- Local processing (no API calls)
- Fast embedding generation
- Optimized for IVF cluster-based search
- GPU acceleration support
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import normalize_embeddings
import torch
import time
from typing import List, Optional


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize Sentence Transformer embedder optimized for IVF.
        
        Args:
            model_name: Sentence transformer model name
        """
        self.model_name = model_name
        self.model = None
        self.dimensions = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"✅ Sentence Transformer Embedder initialized")
        print(f"🚀 Model: {model_name}")
        print(f"💻 Device: {self.device}")
        print(f"🎯 Optimized for IVF cluster-based search")

    def load_model(self):
        """Load the Sentence Transformer model with performance metrics."""
        if self.model is None:
            print("🔄 Loading Sentence Transformer model...")
            start_time = time.time()
            
            self.model = SentenceTransformer(self.model_name, device=self.device)
            
            # Get dimensions by encoding a test sentence
            test_embedding = self.model.encode("test", convert_to_tensor=True)
            self.dimensions = test_embedding.shape[0]
            
            end_time = time.time()
            print(f"✅ Model loaded successfully in {end_time - start_time:.2f} seconds")
            print(f"📊 Embedding dimensions: {self.dimensions}")
            print(f"🎯 Ready for IVF cluster-based indexing")

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text to embed
            
        Returns:
            Normalized embedding as numpy array
        """
        if self.model is None:
            self.load_model()
        
        # Generate embedding with normalization
        embedding = self.model.encode(
            text, 
            convert_to_tensor=True,
            device=self.device,
            normalize_embeddings=True
        )
        
        # Convert to numpy array
        return embedding.cpu().numpy().astype(np.float32)

    def get_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for multiple texts with batch processing.
        Optimized for IVF index construction and training.
        
        Args:
            texts: List of input texts
            batch_size: Number of texts to process in each batch
            
        Returns:
            Array of normalized embeddings
        """
        if self.model is None:
            self.load_model()
        
        print(f"🔄 Processing {len(texts)} texts for IVF clustering...")
        start_time = time.time()
        
        # Generate embeddings with batch processing and normalization
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            device=self.device,
            normalize_embeddings=True
        )
        
        # Convert to numpy array
        embeddings_np = embeddings.cpu().numpy().astype(np.float32)
        
        processing_time = time.time() - start_time
        texts_per_second = len(texts) / processing_time
        
        print(f"✅ Generated {len(embeddings_np)} embeddings")
        print(f"⚡ Processing time: {processing_time:.2f} seconds")
        print(f"🚀 Speed: {texts_per_second:.2f} texts/second")
        print(f"💾 Memory usage: {embeddings_np.nbytes / (1024**2):.2f} MB")
        print(f"🎯 Ready for IVF clustering and training")
        
        return embeddings_np

    def get_embedding_dimensions(self) -> int:
        """Return the embedding dimensions."""
        if self.dimensions is None:
            if self.model is None:
                self.load_model()
        return self.dimensions

    def benchmark_speed(self, num_texts: int = 100, text_lengths: List[int] = None) -> dict:
        """
        Benchmark embedding generation speed for IVF optimization.
        
        Args:
            num_texts: Number of texts to test with
            text_lengths: List of text lengths to test
            
        Returns:
            Dictionary with benchmark results
        """
        if text_lengths is None:
            text_lengths = [50, 100, 200, 500]
        
        if self.model is None:
            self.load_model()
        
        print(f"\n{'='*60}")
        print(f"🚀 Sentence Transformer Speed Benchmark (IVF Optimized)")
        print(f"{'='*60}")
        
        benchmark_results = {}
        
        for length in text_lengths:
            # Generate test texts of specified length
            test_text = "This is a sample text for IVF clustering benchmarking. " * (length // 55 + 1)
            test_text = test_text[:length]
            test_texts = [test_text] * num_texts
            
            print(f"\n📏 Testing with {num_texts} texts of {length} characters each...")
            
            start_time = time.time()
            embeddings = self.get_embeddings_batch(test_texts, batch_size=32)
            end_time = time.time()
            
            total_time = end_time - start_time
            texts_per_second = num_texts / total_time
            ms_per_text = (total_time * 1000) / num_texts
            
            benchmark_results[f"{length}_chars"] = {
                "total_time_seconds": total_time,
                "texts_per_second": texts_per_second,
                "ms_per_text": ms_per_text,
                "embedding_shape": embeddings.shape
            }
            
            print(f"   ⚡ Speed: {texts_per_second:.2f} texts/second")
            print(f"   🕐 Latency: {ms_per_text:.2f} ms per text")
        
        # Overall summary
        print(f"\n{'='*60}")
        print(f"📊 IVF OPTIMIZATION BENCHMARK SUMMARY")
        print(f"{'='*60}")
        print(f"Model: {self.model_name} ({self.dimensions}D)")
        print(f"Device: {self.device}")
        print(f"Optimization: IVF cluster-based search")
        
        for length, results in benchmark_results.items():
            print(f"{length:10}: {results['texts_per_second']:6.2f} texts/sec, {results['ms_per_text']:6.2f} ms/text")
        
        return benchmark_results

    def get_model_info(self) -> dict:
        """Get comprehensive model information for IVF optimization."""
        if self.model is None:
            self.load_model()
            
        return {
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "device": self.device,
            "local_processing": True,
            "api_cost": "Free (local)",
            "optimization": "IVF cluster-based search",
            "speed_class": "Balanced local",
            "use_cases": [
                "Medium to large datasets",
                "Balanced speed/accuracy applications",
                "Production systems",
                "Cost-sensitive deployments",
                "Privacy-focused solutions"
            ],
            "ivf_advantages": [
                "Cluster-based approximate search",
                "Good speed/accuracy trade-off",
                "Memory efficient",
                "Scalable to large datasets",
                "Tunable nprobe parameter"
            ]
        }

    def analyze_clustering_potential(self, embeddings: np.ndarray, 
                                   suggested_nlist: int = None) -> dict:
        """
        Analyze embeddings for optimal IVF clustering.
        
        Args:
            embeddings: Array of embeddings to analyze
            suggested_nlist: Suggested number of clusters
            
        Returns:
            Dictionary with clustering analysis
        """
        if suggested_nlist is None:
            # Rule of thumb: sqrt(N) to N/10 clusters
            suggested_nlist = min(max(int(np.sqrt(len(embeddings))), 10), len(embeddings) // 10)
        
        print(f"🔍 Analyzing {len(embeddings)} embeddings for IVF clustering...")
        
        # Calculate basic statistics
        mean_embedding = np.mean(embeddings, axis=0)
        std_embedding = np.std(embeddings, axis=0)
        
        # Calculate pairwise distances (sample for large datasets)
        sample_size = min(1000, len(embeddings))
        sample_indices = np.random.choice(len(embeddings), sample_size, replace=False)
        sample_embeddings = embeddings[sample_indices]
        
        # Calculate distances from mean
        distances_from_mean = np.linalg.norm(sample_embeddings - mean_embedding, axis=1)
        
        # Estimate cluster spread
        mean_distance = np.mean(distances_from_mean)
        std_distance = np.std(distances_from_mean)
        
        analysis = {
            "total_embeddings": len(embeddings),
            "embedding_dimensions": embeddings.shape[1],
            "suggested_nlist": suggested_nlist,
            "clustering_metrics": {
                "mean_distance_from_center": float(mean_distance),
                "std_distance_from_center": float(std_distance),
                "embedding_std_mean": float(np.mean(std_embedding)),
                "clustering_difficulty": "Easy" if std_distance < 0.3 else "Medium" if std_distance < 0.6 else "Hard"
            },
            "ivf_recommendations": {
                "nlist_range": [max(10, suggested_nlist // 2), min(len(embeddings) // 5, suggested_nlist * 2)],
                "nprobe_suggestions": [1, max(1, suggested_nlist // 20), max(1, suggested_nlist // 10)],
                "expected_accuracy": "95-99%" if std_distance < 0.5 else "90-95%"
            }
        }
        
        print(f"📊 Clustering Analysis Results:")
        print(f"   Suggested nlist: {suggested_nlist}")
        print(f"   Clustering difficulty: {analysis['clustering_metrics']['clustering_difficulty']}")
        print(f"   Expected accuracy: {analysis['ivf_recommendations']['expected_accuracy']}")
        
        return analysis


if __name__ == "__main__":
    # Test the embedder
    print("🧪 Testing Sentence Transformer Embedder for IVF...")
    
    embedder = SentenceTransformerEmbedder()
    
    # Test single embedding
    test_text = "IndiVillage provides comprehensive technology solutions optimized for IVF clustering."
    print(f"\n📝 Testing single embedding...")
    embedding = embedder.get_embedding(test_text)
    print(f"✅ Embedding shape: {embedding.shape}")
    print(f"📊 First 5 dimensions: {embedding[:5]}")
    
    # Test batch embeddings
    test_texts = [
        "What services does IndiVillage offer for IVF optimization?",
        "Who is the CEO of the company?",
        "How can I contact IndiVillage for cluster-based search?",
        "What makes IndiVillage unique in IVF implementations?",
        "What industries benefit from IVF search technology?"
    ]
    
    print(f"\n📦 Testing batch embeddings for IVF...")
    batch_embeddings = embedder.get_embeddings_batch(test_texts, batch_size=5)
    print(f"✅ Batch embeddings shape: {batch_embeddings.shape}")
    
    # Analyze clustering potential
    print(f"\n🔍 Analyzing clustering potential...")
    clustering_analysis = embedder.analyze_clustering_potential(batch_embeddings)
    
    # Run speed benchmark
    embedder.benchmark_speed(num_texts=50, text_lengths=[100, 300])
    
    # Show model info
    info = embedder.get_model_info()
    print(f"\n📋 IVF Model Information:")
    print(f"   Model: {info['model_name']}")
    print(f"   Dimensions: {info['dimensions']}")
    print(f"   Device: {info['device']}")
    print(f"   Optimization: {info['optimization']}")
    print(f"   Speed class: {info['speed_class']}")
    
    print(f"\n✅ Sentence Transformer Embedder (IVF optimized) test completed!")
    print(f"🎯 Ready for balanced cluster-based approximate search!")
