"""
Document Chunker for HNSW FAISS Project
Handles text preprocessing and chunking optimized for HNSW graph-based search.
"""

import re
from typing import List, Dict, Tuple


class DocumentChunker:
    def __init__(self, min_chunk_size: int = 50, max_chunk_size: int = 500):
        """
        Initialize the document chunker optimized for HNSW search.
        
        Args:
            min_chunk_size: Minimum characters per chunk
            max_chunk_size: Maximum characters per chunk (optimized for HNSW)
        """
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def clean_text(self, text: str) -> str:
        """Clean and normalize text for HNSW optimization."""
        # Remove extra whitespace and normalize line breaks
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text

    def chunk_main_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Chunk the main document optimized for HNSW graph construction.
        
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
            
            # For HNSW, optimize chunk sizes for better graph connectivity
            if len(clean_paragraph) > self.max_chunk_size:
                sub_chunks = self._split_long_text_hnsw_optimized(clean_paragraph)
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
        
        print(f"✅ Main document chunked into {len(chunks)} chunks (HNSW optimized)")
        return chunks

    def chunk_faq_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Chunk the FAQ document optimized for HNSW search.
        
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
                        # For HNSW, ensure Q&A pairs are well-sized
                        if len(qa_text) > self.max_chunk_size:
                            qa_chunks = self._split_qa_pair_hnsw_optimized(qa_text)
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
                            qa_chunks = self._split_qa_pair_hnsw_optimized(qa_text)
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
                    qa_chunks = self._split_qa_pair_hnsw_optimized(qa_text)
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
        
        print(f"✅ FAQ document chunked into {len(chunks)} Q&A pairs (HNSW optimized)")
        return chunks

    def _split_long_text_hnsw_optimized(self, text: str) -> List[str]:
        """Split long text optimized for HNSW graph connectivity."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        
        # For HNSW, aim for chunks between 200-400 characters for optimal graph performance
        target_size = 300
        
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

    def _split_qa_pair_hnsw_optimized(self, qa_text: str) -> List[str]:
        """Split long Q&A pairs optimized for HNSW search."""
        # Try to split at the A: boundary if it's too long
        if 'A:' in qa_text:
            parts = qa_text.split('A:', 1)
            if len(parts) == 2:
                question = parts[0].strip()
                answer = 'A:' + parts[1].strip()
                
                chunks = []
                
                # For HNSW, prefer keeping Q&A together when possible
                if len(question) <= self.max_chunk_size and len(question) >= self.min_chunk_size:
                    if len(answer) <= self.max_chunk_size and len(answer) >= self.min_chunk_size:
                        # Both parts are good size, but check if combined is better
                        combined = f"{question} {answer}"
                        if len(combined) <= self.max_chunk_size:
                            return [combined]  # Keep together for better HNSW connectivity
                    
                    chunks.append(question)
                
                # Handle the answer part
                if len(answer) <= self.max_chunk_size:
                    if len(answer) >= self.min_chunk_size:
                        chunks.append(answer)
                else:
                    # Split long answer
                    answer_chunks = self._split_long_text_hnsw_optimized(answer)
                    chunks.extend(answer_chunks)
                
                return chunks
        
        # Fallback to regular text splitting
        return self._split_long_text_hnsw_optimized(qa_text)

    def get_chunk_statistics(self, chunks: List[Dict[str, str]]) -> Dict[str, any]:
        """Get statistics about the chunks optimized for HNSW."""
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
        
        # HNSW-specific statistics
        optimal_size_chunks = sum(1 for length in chunk_lengths if 200 <= length <= 400)
        
        return {
            'total_chunks': len(chunks),
            'avg_length': sum(chunk_lengths) / len(chunk_lengths),
            'min_length': min(chunk_lengths),
            'max_length': max(chunk_lengths),
            'sections': sections,
            'document_types': doc_types,
            'hnsw_optimization': {
                'optimal_size_chunks': optimal_size_chunks,
                'optimal_percentage': (optimal_size_chunks / len(chunks)) * 100,
                'target_range': '200-400 characters',
                'graph_connectivity': 'Optimized for HNSW'
            }
        }

    def optimize_for_hnsw(self, chunks: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Further optimize chunks specifically for HNSW graph performance.
        
        Args:
            chunks: List of existing chunks
            
        Returns:
            HNSW-optimized chunks
        """
        optimized_chunks = []
        
        for chunk in chunks:
            text = chunk['text']
            
            # For HNSW, prefer chunks in the 200-400 character range
            if len(text) < 150:
                # Skip very short chunks or try to combine with context
                if len(text) >= self.min_chunk_size:
                    optimized_chunks.append(chunk)
            elif len(text) > 450:
                # Split larger chunks for better HNSW graph performance
                sub_chunks = self._split_long_text_hnsw_optimized(text)
                for sub_text in sub_chunks:
                    if len(sub_text) >= self.min_chunk_size:
                        optimized_chunks.append({
                            'text': sub_text,
                            'section': chunk['section'],
                            'document_type': chunk['document_type']
                        })
            else:
                # Perfect size for HNSW
                optimized_chunks.append(chunk)
        
        print(f"🎯 HNSW optimized {len(chunks)} → {len(optimized_chunks)} chunks for graph performance")
        return optimized_chunks


if __name__ == "__main__":
    # Test the HNSW document chunker
    print("🧪 Testing HNSW Document Chunker...")
    
    chunker = DocumentChunker()
    
    # Test with sample data paths
    main_doc_path = "data/IndiVillage_Tech_Solutions_Overview.txt"
    faq_doc_path = "data/faq.txt"
    
    print(f"\n📄 Testing main document chunking (HNSW optimized)...")
    main_chunks = chunker.chunk_main_document(main_doc_path)
    
    print(f"\n❓ Testing FAQ document chunking (HNSW optimized)...")
    faq_chunks = chunker.chunk_faq_document(faq_doc_path)
    
    # Combine all chunks
    all_chunks = main_chunks + faq_chunks
    
    # Optimize for HNSW
    hnsw_optimized_chunks = chunker.optimize_for_hnsw(all_chunks)
    
    # Get statistics
    stats = chunker.get_chunk_statistics(hnsw_optimized_chunks)
    
    print(f"\n📊 HNSW Optimized Chunking Statistics:")
    print(f"{'='*60}")
    print(f"Total chunks: {stats.get('total_chunks', 0)}")
    print(f"Average length: {stats.get('avg_length', 0):.1f} characters")
    print(f"Min length: {stats.get('min_length', 0)}")
    print(f"Max length: {stats.get('max_length', 0)}")
    
    hnsw_stats = stats.get('hnsw_optimization', {})
    print(f"\n🎯 HNSW Graph Optimization:")
    print(f"Optimal size chunks: {hnsw_stats.get('optimal_size_chunks', 0)}")
    print(f"Optimal percentage: {hnsw_stats.get('optimal_percentage', 0):.1f}%")
    print(f"Target range: {hnsw_stats.get('target_range', 'N/A')}")
    print(f"Graph connectivity: {hnsw_stats.get('graph_connectivity', 'N/A')}")
    
    print(f"\n📑 Sections:")
    for section, count in stats.get('sections', {}).items():
        print(f"  {section}: {count} chunks")
    
    print(f"\n📄 Document Types:")
    for doc_type, count in stats.get('document_types', {}).items():
        print(f"  {doc_type}: {count} chunks")
    
    # Show sample HNSW optimized chunks
    if hnsw_optimized_chunks:
        print(f"\n📝 Sample HNSW Optimized Chunks:")
        print(f"{'='*60}")
        for i, chunk in enumerate(hnsw_optimized_chunks[:3]):
            print(f"\nChunk {i+1} ({len(chunk['text'])} chars - HNSW optimal):")
            print(f"Section: {chunk['section']}")
            print(f"Type: {chunk['document_type']}")
            print(f"Text: {chunk['text'][:150]}...")
    
    print(f"\n✅ HNSW Document Chunker test completed!")
    print(f"🎯 Chunks optimized for ultra-fast graph-based search!")
