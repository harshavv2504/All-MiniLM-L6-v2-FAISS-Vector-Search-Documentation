"""
Document Chunker for IVF FAISS Project
Handles text preprocessing and chunking optimized for IVF cluster-based search.
"""

import re
import numpy as np
from typing import List, Dict, Tuple


class DocumentChunker:
    def __init__(self, min_chunk_size: int = 50, max_chunk_size: int = 600):
        """
        Initialize the document chunker optimized for IVF clustering.
        
        Args:
            min_chunk_size: Minimum characters per chunk
            max_chunk_size: Maximum characters per chunk (larger for IVF clustering)
        """
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def clean_text(self, text: str) -> str:
        """Clean and normalize text for IVF optimization."""
        # Remove extra whitespace and normalize line breaks
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text

    def chunk_main_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Chunk the main document optimized for IVF clustering.
        
        Args:
            file_path: Path to the main document
            
        Returns:
            List of chunk dictionaries with text, section, and document_type
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
        except FileNotFoundError:
            print(f"❌ File not found: {file_path}")
            return []
        
        chunks = []
        current_section = "Introduction"
        
        # Split by paragraphs
        paragraphs = content.split('\n\n')
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # Check if this is a section header (short line ending with colon)
            if len(paragraph) < 100 and paragraph.endswith(':'):
                current_section = paragraph.replace(':', '').strip()
                continue
            
            # Clean the paragraph
            clean_paragraph = self.clean_text(paragraph)
            
            # Skip very short paragraphs
            if len(clean_paragraph) < self.min_chunk_size:
                continue
            
            # For IVF, allow larger chunks for better clustering
            if len(clean_paragraph) > self.max_chunk_size:
                sub_chunks = self._split_long_text_ivf_optimized(clean_paragraph)
                for sub_chunk in sub_chunks:
                    chunks.append({
                        'text': sub_chunk,
                        'section': current_section,
                        'document_type': 'main_doc'
                    })
            else:
                chunks.append({
                    'text': clean_paragraph,
                    'section': current_section,
                    'document_type': 'main_doc'
                })
        
        print(f"✅ Main document chunked into {len(chunks)} chunks (IVF optimized)")
        return chunks

    def chunk_faq_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Chunk the FAQ document optimized for IVF clustering.
        
        Args:
            file_path: Path to the FAQ document
            
        Returns:
            List of chunk dictionaries with text, section, and document_type
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
        except FileNotFoundError:
            print(f"❌ FAQ file not found: {file_path}")
            return []
        
        chunks = []
        lines = content.split('\n')
        current_qa = []
        current_section = "FAQ"
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for section headers
            if line.endswith(':') and not line.startswith(('Q:', 'A:')):
                if current_qa:
                    # Process the previous Q&A pair
                    qa_text = ' '.join(current_qa)
                    if len(qa_text) >= self.min_chunk_size:
                        # For IVF, prefer keeping Q&A pairs together for better clustering
                        if len(qa_text) > self.max_chunk_size:
                            qa_chunks = self._split_qa_pair_ivf_optimized(qa_text)
                            for qa_chunk in qa_chunks:
                                chunks.append({
                                    'text': self.clean_text(qa_chunk),
                                    'section': current_section,
                                    'document_type': 'faq'
                                })
                        else:
                            chunks.append({
                                'text': self.clean_text(qa_text),
                                'section': current_section,
                                'document_type': 'faq'
                            })
                    current_qa = []
                
                current_section = line.replace(':', '').strip()
                continue
            
            # Handle Q: and A: lines
            if line.startswith('Q:') or line.startswith('A:'):
                if line.startswith('Q:') and current_qa:
                    # Save previous Q&A pair
                    qa_text = ' '.join(current_qa)
                    if len(qa_text) >= self.min_chunk_size:
                        if len(qa_text) > self.max_chunk_size:
                            qa_chunks = self._split_qa_pair_ivf_optimized(qa_text)
                            for qa_chunk in qa_chunks:
                                chunks.append({
                                    'text': self.clean_text(qa_chunk),
                                    'section': current_section,
                                    'document_type': 'faq'
                                })
                        else:
                            chunks.append({
                                'text': self.clean_text(qa_text),
                                'section': current_section,
                                'document_type': 'faq'
                            })
                    current_qa = []
                
                current_qa.append(line)
        
        # Don't forget the last Q&A pair
        if current_qa:
            qa_text = ' '.join(current_qa)
            if len(qa_text) >= self.min_chunk_size:
                if len(qa_text) > self.max_chunk_size:
                    qa_chunks = self._split_qa_pair_ivf_optimized(qa_text)
                    for qa_chunk in qa_chunks:
                        chunks.append({
                            'text': self.clean_text(qa_chunk),
                            'section': current_section,
                            'document_type': 'faq'
                        })
                else:
                    chunks.append({
                        'text': self.clean_text(qa_text),
                        'section': current_section,
                        'document_type': 'faq'
                    })
        
        print(f"✅ FAQ document chunked into {len(chunks)} Q&A pairs (IVF optimized)")
        return chunks

    def _split_long_text_ivf_optimized(self, text: str) -> List[str]:
        """Split long text optimized for IVF clustering."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        
        # For IVF, aim for chunks between 300-500 characters for good clustering
        target_size = 400
        
        for sentence in sentences:
            if len(current_chunk + sentence) <= target_size:
                current_chunk += sentence + " "
            elif len(current_chunk + sentence) <= self.max_chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks

    def _split_qa_pair_ivf_optimized(self, qa_text: str) -> List[str]:
        """Split long Q&A pairs optimized for IVF clustering."""
        # For IVF, strongly prefer keeping Q&A together for semantic clustering
        if 'A:' in qa_text:
            parts = qa_text.split('A:', 1)
            if len(parts) == 2:
                question = parts[0].strip()
                answer = 'A:' + parts[1].strip()
                
                # Try to keep Q&A together if possible
                combined = f"{question} {answer}"
                if len(combined) <= self.max_chunk_size:
                    return [combined]
                
                # If too long, split but prefer meaningful chunks
                chunks = []
                
                if len(question) >= self.min_chunk_size and len(question) <= self.max_chunk_size:
                    chunks.append(question)
                
                if len(answer) >= self.min_chunk_size:
                    if len(answer) <= self.max_chunk_size:
                        chunks.append(answer)
                    else:
                        # Split long answer
                        answer_chunks = self._split_long_text_ivf_optimized(answer)
                        chunks.extend(answer_chunks)
                
                return chunks
        
        # Fallback to regular text splitting
        return self._split_long_text_ivf_optimized(qa_text)

    def get_chunk_statistics(self, chunks: List[Dict[str, str]]) -> Dict[str, any]:
        """Get statistics about the chunks optimized for IVF."""
        if not chunks:
            return {}
        
        chunk_lengths = [len(chunk['text']) for chunk in chunks]
        sections = {}
        doc_types = {}
        
        for chunk in chunks:
            section = chunk['section']
            doc_type = chunk['document_type']
            
            sections[section] = sections.get(section, 0) + 1
            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1
        
        # IVF-specific statistics
        optimal_size_chunks = sum(1 for length in chunk_lengths if 300 <= length <= 500)
        large_chunks = sum(1 for length in chunk_lengths if length > 400)
        
        return {
            'total_chunks': len(chunks),
            'avg_length': sum(chunk_lengths) / len(chunk_lengths),
            'min_length': min(chunk_lengths),
            'max_length': max(chunk_lengths),
            'sections': sections,
            'document_types': doc_types,
            'ivf_optimization': {
                'optimal_size_chunks': optimal_size_chunks,
                'optimal_percentage': (optimal_size_chunks / len(chunks)) * 100,
                'large_chunks': large_chunks,
                'large_chunks_percentage': (large_chunks / len(chunks)) * 100,
                'target_range': '300-500 characters',
                'clustering_benefit': 'Larger chunks for better semantic clustering'
            }
        }

    def optimize_for_ivf(self, chunks: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Further optimize chunks specifically for IVF clustering.
        
        Args:
            chunks: List of existing chunks
            
        Returns:
            IVF-optimized chunks
        """
        optimized_chunks = []
        
        for chunk in chunks:
            text = chunk['text']
            
            # For IVF, prefer larger chunks (300-500 chars) for better clustering
            if len(text) < 200:
                # Keep smaller chunks but note they may cluster poorly
                if len(text) >= self.min_chunk_size:
                    optimized_chunks.append(chunk)
            elif len(text) > 600:
                # Split very large chunks
                sub_chunks = self._split_long_text_ivf_optimized(text)
                for sub_text in sub_chunks:
                    if len(sub_text) >= self.min_chunk_size:
                        optimized_chunks.append({
                            'text': sub_text,
                            'section': chunk['section'],
                            'document_type': chunk['document_type']
                        })
            else:
                # Good size for IVF clustering
                optimized_chunks.append(chunk)
        
        print(f"🎯 IVF optimized {len(chunks)} → {len(optimized_chunks)} chunks for clustering")
        return optimized_chunks

    def analyze_clustering_potential(self, chunks: List[Dict[str, str]]) -> Dict[str, any]:
        """
        Analyze chunks for IVF clustering potential.
        
        Args:
            chunks: List of chunks to analyze
            
        Returns:
            Dictionary with clustering analysis
        """
        if not chunks:
            return {}
        
        # Analyze by section and document type
        section_distribution = {}
        doc_type_distribution = {}
        length_distribution = {'small': 0, 'medium': 0, 'large': 0}
        
        for chunk in chunks:
            section = chunk['section']
            doc_type = chunk['document_type']
            length = len(chunk['text'])
            
            section_distribution[section] = section_distribution.get(section, 0) + 1
            doc_type_distribution[doc_type] = doc_type_distribution.get(doc_type, 0) + 1
            
            if length < 200:
                length_distribution['small'] += 1
            elif length < 400:
                length_distribution['medium'] += 1
            else:
                length_distribution['large'] += 1
        
        # Calculate clustering metrics
        total_chunks = len(chunks)
        section_diversity = len(section_distribution)
        doc_type_diversity = len(doc_type_distribution)
        
        # Estimate optimal number of clusters
        suggested_nlist = min(max(int(np.sqrt(total_chunks)), 10), total_chunks // 10)
        
        analysis = {
            'total_chunks': total_chunks,
            'section_diversity': section_diversity,
            'doc_type_diversity': doc_type_diversity,
            'length_distribution': length_distribution,
            'section_distribution': section_distribution,
            'doc_type_distribution': doc_type_distribution,
            'clustering_recommendations': {
                'suggested_nlist': suggested_nlist,
                'clustering_difficulty': 'Easy' if section_diversity <= 5 else 'Medium' if section_diversity <= 10 else 'Hard',
                'expected_cluster_quality': 'Good' if length_distribution['large'] > total_chunks * 0.3 else 'Fair',
                'semantic_coherence': 'High' if doc_type_diversity <= 3 else 'Medium'
            }
        }
        
        return analysis


if __name__ == "__main__":
    # Test the IVF document chunker
    print("🧪 Testing IVF Document Chunker...")
    
    chunker = DocumentChunker()
    
    # Test with sample data paths
    main_doc_path = "data/IndiVillage_Tech_Solutions_Overview.txt"
    faq_doc_path = "data/faq.txt"
    
    print(f"\n📄 Testing main document chunking (IVF optimized)...")
    main_chunks = chunker.chunk_main_document(main_doc_path)
    
    print(f"\n❓ Testing FAQ document chunking (IVF optimized)...")
    faq_chunks = chunker.chunk_faq_document(faq_doc_path)
    
    # Combine all chunks
    all_chunks = main_chunks + faq_chunks
    
    # Optimize for IVF
    ivf_optimized_chunks = chunker.optimize_for_ivf(all_chunks)
    
    # Get statistics
    stats = chunker.get_chunk_statistics(ivf_optimized_chunks)
    
    print(f"\n📊 IVF Optimized Chunking Statistics:")
    print(f"{'='*60}")
    print(f"Total chunks: {stats.get('total_chunks', 0)}")
    print(f"Average length: {stats.get('avg_length', 0):.1f} characters")
    print(f"Min length: {stats.get('min_length', 0)}")
    print(f"Max length: {stats.get('max_length', 0)}")
    
    ivf_stats = stats.get('ivf_optimization', {})
    print(f"\n🎯 IVF Clustering Optimization:")
    print(f"Optimal size chunks: {ivf_stats.get('optimal_size_chunks', 0)}")
    print(f"Optimal percentage: {ivf_stats.get('optimal_percentage', 0):.1f}%")
    print(f"Large chunks: {ivf_stats.get('large_chunks', 0)}")
    print(f"Large chunks percentage: {ivf_stats.get('large_chunks_percentage', 0):.1f}%")
    print(f"Target range: {ivf_stats.get('target_range', 'N/A')}")
    print(f"Clustering benefit: {ivf_stats.get('clustering_benefit', 'N/A')}")
    
    # Analyze clustering potential
    print(f"\n🔍 Analyzing clustering potential...")
    clustering_analysis = chunker.analyze_clustering_potential(ivf_optimized_chunks)
    
    if clustering_analysis:
        recs = clustering_analysis.get('clustering_recommendations', {})
        print(f"Suggested clusters (nlist): {recs.get('suggested_nlist', 'N/A')}")
        print(f"Clustering difficulty: {recs.get('clustering_difficulty', 'N/A')}")
        print(f"Expected cluster quality: {recs.get('expected_cluster_quality', 'N/A')}")
        print(f"Semantic coherence: {recs.get('semantic_coherence', 'N/A')}")
    
    print(f"\n📑 Sections:")
    for section, count in stats.get('sections', {}).items():
        print(f"  {section}: {count} chunks")
    
    print(f"\n📄 Document Types:")
    for doc_type, count in stats.get('document_types', {}).items():
        print(f"  {doc_type}: {count} chunks")
    
    # Show sample IVF optimized chunks
    if ivf_optimized_chunks:
        print(f"\n📝 Sample IVF Optimized Chunks:")
        print(f"{'='*60}")
        for i, chunk in enumerate(ivf_optimized_chunks[:3]):
            print(f"\nChunk {i+1} ({len(chunk['text'])} chars - IVF optimal):")
            print(f"Section: {chunk['section']}")
            print(f"Type: {chunk['document_type']}")
            print(f"Text: {chunk['text'][:150]}...")
    
    print(f"\n✅ IVF Document Chunker test completed!")
    print(f"🎯 Chunks optimized for balanced cluster-based search!")
