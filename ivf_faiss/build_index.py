"""
Build IVF FAISS Index for Balanced Speed/Accuracy Search
Creates and saves the IVF index using Sentence Transformers with cluster-based optimization.
"""

import os
import sys
import time
import argparse
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from sentence_transformer_embedder import SentenceTransformerEmbedder
from document_chunker import DocumentChunker
from ivf_faiss_indexer import IVFFAISSIndexer


def build_and_save_ivf_index(main_doc_path: str, faq_doc_path: str, 
                            nlist: int = None, nprobe: int = None, 
                            force_rebuild: bool = False):
    """
    Build and save the balanced IVF FAISS index.
    
    Args:
        main_doc_path: Path to the main document
        faq_doc_path: Path to the FAQ document
        nlist: Number of clusters (auto-calculated if None)
        nprobe: Number of clusters to search (auto-calculated if None)
        force_rebuild: Whether to rebuild even if index exists
    """
    
    # Check if index already exists
    index_path = "models/ivf_index.faiss"
    metadata_path = "models/ivf_metadata.pkl"
    
    if os.path.exists(index_path) and os.path.exists(metadata_path) and not force_rebuild:
        print("✅ IVF index already exists. Use --force to rebuild.")
        return
    
    print(f"\n{'='*70}")
    print(f"🚀 BUILDING BALANCED IVF FAISS INDEX")
    print(f"{'='*70}")
    print(f"📄 Main document: {main_doc_path}")
    print(f"❓ FAQ document: {faq_doc_path}")
    print(f"🎯 Index type: IVF (Inverted File)")
    print(f"📊 Model: all-MiniLM-L6-v2 (384D)")
    print(f"⚖️  Optimization: Balanced speed/accuracy")
    
    start_time = time.time()
    
    # Step 1: Initialize components
    print(f"\n🔄 Step 1: Initializing IVF components...")
    embedder = SentenceTransformerEmbedder()
    chunker = DocumentChunker()
    indexer = IVFFAISSIndexer(embedding_dim=384)
    
    # Step 2: Chunk documents (IVF optimized)
    print(f"\n🔄 Step 2: Chunking documents (IVF optimized)...")
    
    # Chunk main document
    print(f"📄 Processing main document...")
    main_chunks = chunker.chunk_main_document(main_doc_path)
    
    # Chunk FAQ document
    print(f"❓ Processing FAQ document...")
    faq_chunks = chunker.chunk_faq_document(faq_doc_path)
    
    # Combine and optimize for IVF
    all_chunks = main_chunks + faq_chunks
    ivf_optimized_chunks = chunker.optimize_for_ivf(all_chunks)
    
    if not ivf_optimized_chunks:
        print("❌ No chunks found. Please check your input files.")
        return
    
    print(f"✅ Total IVF-optimized chunks: {len(ivf_optimized_chunks)}")
    print(f"   📄 Main document: {len(main_chunks)} chunks")
    print(f"   ❓ FAQ document: {len(faq_chunks)} chunks")
    print(f"   🎯 IVF optimized: {len(ivf_optimized_chunks)} final chunks")
    
    # Get chunking statistics
    stats = chunker.get_chunk_statistics(ivf_optimized_chunks)
    ivf_stats = stats.get('ivf_optimization', {})
    print(f"\n📊 IVF Optimization Statistics:")
    print(f"   Average length: {stats['avg_length']:.1f} characters")
    print(f"   Min/Max length: {stats['min_length']}/{stats['max_length']} characters")
    print(f"   Optimal size chunks: {ivf_stats.get('optimal_size_chunks', 0)}")
    print(f"   Optimal percentage: {ivf_stats.get('optimal_percentage', 0):.1f}%")
    print(f"   Target range: {ivf_stats.get('target_range', 'N/A')}")
    
    # Analyze clustering potential
    clustering_analysis = chunker.analyze_clustering_potential(ivf_optimized_chunks)
    if clustering_analysis:
        recs = clustering_analysis.get('clustering_recommendations', {})
        suggested_nlist = recs.get('suggested_nlist', 100)
        
        # Use provided nlist or calculated suggestion
        if nlist is None:
            nlist = suggested_nlist
        
        print(f"\n🔍 Clustering Analysis:")
        print(f"   Suggested nlist: {suggested_nlist}")
        print(f"   Using nlist: {nlist}")
        print(f"   Clustering difficulty: {recs.get('clustering_difficulty', 'N/A')}")
        print(f"   Expected quality: {recs.get('expected_cluster_quality', 'N/A')}")
    else:
        if nlist is None:
            nlist = min(100, len(ivf_optimized_chunks) // 10)
    
    # Set IVF parameters
    if nprobe is None:
        nprobe = max(1, min(nlist // 10, 20))
    
    indexer.nlist = nlist
    indexer.nprobe = nprobe
    
    # Step 3: Generate embeddings
    print(f"\n🔄 Step 3: Generating embeddings with Sentence Transformers...")
    
    # Extract texts for embedding
    texts = [chunk['text'] for chunk in ivf_optimized_chunks]
    
    # Generate embeddings
    embeddings = embedder.get_embeddings_batch(texts, batch_size=32)
    
    print(f"✅ Generated {len(embeddings)} embeddings")
    print(f"📊 Embedding shape: {embeddings.shape}")
    
    # Analyze clustering potential with actual embeddings
    print(f"\n🔍 Analyzing embedding clustering potential...")
    embedding_analysis = embedder.analyze_clustering_potential(embeddings, nlist)
    
    # Step 4: Build IVF index with training
    print(f"\n🔄 Step 4: Building and training IVF index...")
    
    # Prepare metadata
    metadata = []
    for chunk in ivf_optimized_chunks:
        metadata.append({
            'text': chunk['text'],
            'section': chunk['section'],
            'document_type': chunk['document_type']
        })
    
    # Build the IVF index (includes training phase)
    index = indexer.build_ivf_index(embeddings, metadata)
    
    # Step 5: Optimize IVF parameters
    print(f"\n🔄 Step 5: Optimizing IVF parameters...")
    
    # Use first embedding as test query for optimization
    test_query = embeddings[0]
    optimization_results = indexer.optimize_ivf_params(test_query, target_accuracy=0.95)
    
    print(f"🎯 IVF parameter optimization completed")
    
    # Step 6: Save index and metadata
    print(f"\n🔄 Step 6: Saving IVF index and metadata...")
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    # Save the index
    indexer.save_index(index_path, metadata_path)
    
    # Calculate total time
    total_time = time.time() - start_time
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"✅ BALANCED IVF INDEX BUILD COMPLETE!")
    print(f"{'='*70}")
    print(f"📊 Total chunks: {len(ivf_optimized_chunks)}")
    print(f"🚀 Model: all-MiniLM-L6-v2 (384D)")
    print(f"🎯 Index type: IVF (Cluster-based)")
    print(f"🔧 IVF params: nlist={indexer.nlist}, nprobe={indexer.nprobe}")
    print(f"⚡ Build time: {total_time:.2f} seconds")
    print(f"💾 Index saved: {index_path}")
    print(f"📋 Metadata saved: {metadata_path}")
    
    # Get index info
    info = indexer.get_index_info()
    print(f"📈 Memory usage: ~{info['memory_usage_mb']:.2f} MB")
    print(f"🎯 Expected search time: {info['performance_characteristics']['expected_search_time']}")
    print(f"📊 Search complexity: {info['performance_characteristics']['search_complexity']}")
    print(f"🎯 Expected accuracy: {info['performance_characteristics']['accuracy']}")
    
    # Performance preview
    print(f"\n🚀 IVF PERFORMANCE PREVIEW:")
    print(f"   Expected search speed: 10-25ms per query")
    print(f"   Throughput: 40-100 queries/second")
    print(f"   Accuracy: 95-99% (approximate)")
    print(f"   Memory efficiency: Good")
    print(f"   Scalability: Medium to large datasets")
    print(f"   Training: Required (completed)")
    
    print(f"\n🎯 Ready for balanced cluster-based searches!")
    print(f"   Run: python document_search.py")
    print(f"   Run: python chatbot.py")


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(description="Build balanced IVF FAISS index")
    parser.add_argument("--nlist", type=int, default=None,
                       help="Number of clusters (auto-calculated if not provided)")
    parser.add_argument("--nprobe", type=int, default=None,
                       help="Number of clusters to search (auto-calculated if not provided)")
    parser.add_argument("--force", action="store_true",
                       help="Force rebuild even if index exists")
    parser.add_argument("--main-doc", default="data/IndiVillage_Tech_Solutions_Overview.txt",
                       help="Path to main document")
    parser.add_argument("--faq-doc", default="data/faq.txt",
                       help="Path to FAQ document")
    
    args = parser.parse_args()
    
    # Check if input files exist
    if not os.path.exists(args.main_doc):
        print(f"❌ Main document not found: {args.main_doc}")
        return
    
    if not os.path.exists(args.faq_doc):
        print(f"❌ FAQ document not found: {args.faq_doc}")
        return
    
    # Validate IVF parameters
    if args.nlist is not None:
        if args.nlist < 1:
            print(f"❌ nlist must be >= 1, got {args.nlist}")
            return
        if args.nlist > 10000:
            print(f"⚠️  Warning: nlist={args.nlist} is very large, may be slow")
    
    if args.nprobe is not None:
        if args.nprobe < 1:
            print(f"❌ nprobe must be >= 1, got {args.nprobe}")
            return
        if args.nlist is not None and args.nprobe > args.nlist:
            print(f"❌ nprobe ({args.nprobe}) cannot be larger than nlist ({args.nlist})")
            return
    
    # Build the index
    try:
        build_and_save_ivf_index(
            main_doc_path=args.main_doc,
            faq_doc_path=args.faq_doc,
            nlist=args.nlist,
            nprobe=args.nprobe,
            force_rebuild=args.force
        )
    except KeyboardInterrupt:
        print(f"\n⚠️ Build interrupted by user")
    except Exception as e:
        print(f"\n❌ Error building IVF index: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
