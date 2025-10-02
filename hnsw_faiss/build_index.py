"""
Build HNSW FAISS Index for Ultra-Fast Approximate Search
Creates and saves the HNSW index using Sentence Transformers with graph-based optimization.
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
from hnsw_faiss_indexer import HNSWFAISSIndexer


def build_and_save_hnsw_index(main_doc_path: str, faq_doc_path: str, 
                             M: int = 32, efConstruction: int = 200, 
                             efSearch: int = 64, force_rebuild: bool = False):
    """
    Build and save the ultra-fast HNSW FAISS index.
    
    Args:
        main_doc_path: Path to the main document
        faq_doc_path: Path to the FAQ document
        M: HNSW parameter - number of connections per node
        efConstruction: HNSW parameter - construction quality
        efSearch: HNSW parameter - search quality
        force_rebuild: Whether to rebuild even if index exists
    """
    
    # Check if index already exists
    index_path = "models/hnsw_index.faiss"
    metadata_path = "models/hnsw_metadata.pkl"
    
    if os.path.exists(index_path) and os.path.exists(metadata_path) and not force_rebuild:
        print("✅ HNSW index already exists. Use --force to rebuild.")
        return
    
    print(f"\n{'='*70}")
    print(f"🚀 BUILDING ULTRA-FAST HNSW FAISS INDEX")
    print(f"{'='*70}")
    print(f"📄 Main document: {main_doc_path}")
    print(f"❓ FAQ document: {faq_doc_path}")
    print(f"🎯 Index type: HNSW (Hierarchical Navigable Small World)")
    print(f"📊 Model: all-MiniLM-L6-v2 (384D)")
    print(f"🔧 HNSW params: M={M}, efConstruction={efConstruction}, efSearch={efSearch}")
    
    start_time = time.time()
    
    # Step 1: Initialize components
    print(f"\n🔄 Step 1: Initializing HNSW components...")
    embedder = SentenceTransformerEmbedder()
    chunker = DocumentChunker()
    indexer = HNSWFAISSIndexer(embedding_dim=384)
    
    # Set HNSW parameters
    indexer.M = M
    indexer.efConstruction = efConstruction
    indexer.efSearch = efSearch
    
    # Step 2: Chunk documents (HNSW optimized)
    print(f"\n🔄 Step 2: Chunking documents (HNSW optimized)...")
    
    # Chunk main document
    print(f"📄 Processing main document...")
    main_chunks = chunker.chunk_main_document(main_doc_path)
    
    # Chunk FAQ document
    print(f"❓ Processing FAQ document...")
    faq_chunks = chunker.chunk_faq_document(faq_doc_path)
    
    # Combine and optimize for HNSW
    all_chunks = main_chunks + faq_chunks
    hnsw_optimized_chunks = chunker.optimize_for_hnsw(all_chunks)
    
    if not hnsw_optimized_chunks:
        print("❌ No chunks found. Please check your input files.")
        return
    
    print(f"✅ Total HNSW-optimized chunks: {len(hnsw_optimized_chunks)}")
    print(f"   📄 Main document: {len(main_chunks)} chunks")
    print(f"   ❓ FAQ document: {len(faq_chunks)} chunks")
    print(f"   🎯 HNSW optimized: {len(hnsw_optimized_chunks)} final chunks")
    
    # Get chunking statistics
    stats = chunker.get_chunk_statistics(hnsw_optimized_chunks)
    hnsw_stats = stats.get('hnsw_optimization', {})
    print(f"\n📊 HNSW Optimization Statistics:")
    print(f"   Average length: {stats['avg_length']:.1f} characters")
    print(f"   Min/Max length: {stats['min_length']}/{stats['max_length']} characters")
    print(f"   Optimal size chunks: {hnsw_stats.get('optimal_size_chunks', 0)}")
    print(f"   Optimal percentage: {hnsw_stats.get('optimal_percentage', 0):.1f}%")
    print(f"   Target range: {hnsw_stats.get('target_range', 'N/A')}")
    
    # Step 3: Generate embeddings
    print(f"\n🔄 Step 3: Generating embeddings with Sentence Transformers...")
    
    # Extract texts for embedding
    texts = [chunk['text'] for chunk in hnsw_optimized_chunks]
    
    # Generate embeddings
    embeddings = embedder.get_embeddings_batch(texts, batch_size=32)
    
    print(f"✅ Generated {len(embeddings)} embeddings")
    print(f"📊 Embedding shape: {embeddings.shape}")
    
    # Step 4: Build HNSW index
    print(f"\n🔄 Step 4: Building HNSW graph index...")
    
    # Prepare metadata
    metadata = []
    for chunk in hnsw_optimized_chunks:
        metadata.append({
            'text': chunk['text'],
            'section': chunk['section'],
            'document_type': chunk['document_type']
        })
    
    # Build the HNSW index
    index = indexer.build_hnsw_index(embeddings, metadata)
    
    # Step 5: Optimize HNSW parameters
    print(f"\n🔄 Step 5: Optimizing HNSW parameters...")
    
    # Use first embedding as test query for optimization
    test_query = embeddings[0]
    optimization_results = indexer.optimize_hnsw_params(test_query, target_accuracy=0.95)
    
    print(f"🎯 HNSW optimization completed")
    
    # Step 6: Save index and metadata
    print(f"\n🔄 Step 6: Saving HNSW index and metadata...")
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    # Save the index
    indexer.save_index(index_path, metadata_path)
    
    # Calculate total time
    total_time = time.time() - start_time
    
    # Final summary
    print(f"\n{'='*70}")
    print(f"✅ ULTRA-FAST HNSW INDEX BUILD COMPLETE!")
    print(f"{'='*70}")
    print(f"📊 Total chunks: {len(hnsw_optimized_chunks)}")
    print(f"🚀 Model: all-MiniLM-L6-v2 (384D)")
    print(f"🎯 Index type: HNSW (Graph-based)")
    print(f"🔧 HNSW params: M={indexer.M}, efConstruction={indexer.efConstruction}, efSearch={indexer.efSearch}")
    print(f"⚡ Build time: {total_time:.2f} seconds")
    print(f"💾 Index saved: {index_path}")
    print(f"📋 Metadata saved: {metadata_path}")
    
    # Get index info
    info = indexer.get_index_info()
    print(f"📈 Memory usage: ~{info['memory_usage_mb']:.2f} MB")
    print(f"🎯 Expected search time: {info['performance_characteristics']['expected_search_time']}")
    print(f"📊 Search complexity: {info['performance_characteristics']['search_complexity']}")
    
    # Performance preview
    print(f"\n🚀 HNSW PERFORMANCE PREVIEW:")
    print(f"   Expected search speed: <5ms per query")
    print(f"   Throughput: >200 queries/second")
    print(f"   Accuracy: 95-99% (approximate)")
    print(f"   Scalability: Millions of vectors")
    print(f"   Graph connectivity: Optimized")
    
    print(f"\n🎯 Ready for ultra-fast graph-based searches!")
    print(f"   Run: python document_search.py")
    print(f"   Run: python chatbot.py")


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(description="Build ultra-fast HNSW FAISS index")
    parser.add_argument("--M", type=int, default=32,
                       help="HNSW M parameter (connections per node)")
    parser.add_argument("--efConstruction", type=int, default=200,
                       help="HNSW efConstruction parameter (build quality)")
    parser.add_argument("--efSearch", type=int, default=64,
                       help="HNSW efSearch parameter (search quality)")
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
    
    # Validate HNSW parameters
    if args.M < 4 or args.M > 128:
        print(f"⚠️  Warning: M={args.M} is outside recommended range (4-128)")
    
    if args.efConstruction < 40 or args.efConstruction > 1000:
        print(f"⚠️  Warning: efConstruction={args.efConstruction} is outside recommended range (40-1000)")
    
    if args.efSearch < 10 or args.efSearch > 500:
        print(f"⚠️  Warning: efSearch={args.efSearch} is outside recommended range (10-500)")
    
    # Build the index
    try:
        build_and_save_hnsw_index(
            main_doc_path=args.main_doc,
            faq_doc_path=args.faq_doc,
            M=args.M,
            efConstruction=args.efConstruction,
            efSearch=args.efSearch,
            force_rebuild=args.force
        )
    except KeyboardInterrupt:
        print(f"\n⚠️ Build interrupted by user")
    except Exception as e:
        print(f"\n❌ Error building HNSW index: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
