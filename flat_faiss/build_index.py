"""
Build Index Script
Separate script to build and save the FAISS index.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import normalize_embeddings
import re
from typing import List, Dict
import pickle
import os


class IndexBuilder:
    """Builds and saves the FAISS index."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def chunk_main_document(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
        """Chunk the main company document by sections with larger chunks."""
        # Split by sections (headers ending with colon)
        sections = []
        current_section = ""
        
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            # Check if this is a header (ends with colon AND is short, or is all caps)
            is_header = False
            if line.endswith(':'):
                # Only treat as header if it's short (likely a section title)
                if len(line) < 50:
                    is_header = True
            elif line.isupper() and len(line) < 50:
                is_header = True
            
            if is_header:
                if current_section.strip():
                    sections.append(current_section.strip())
                current_section = line + " "
            else:
                current_section += line + " "
        
        # Add the last section
        if current_section.strip():
            sections.append(current_section.strip())
        
        chunks = []
        
        for i, section in enumerate(sections):
            section = section.strip()
            if not section:
                continue
                
            # If section is too long, split it into larger chunks
            if len(section) > chunk_size:
                # Split by sentences but keep more content together
                sentences = re.split(r'[.!?]+', section)
                current_chunk = ""
                
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    
                    # Add sentence to current chunk
                    if current_chunk:
                        current_chunk += ". " + sentence
                    else:
                        current_chunk = sentence
                    
                    # Only create new chunk when we have substantial content
                    if len(current_chunk) > chunk_size:
                        chunks.append({
                            'text': current_chunk.strip(),
                            'chunk_id': len(chunks),
                            'section': f'Section_{i+1}',
                            'document_type': 'main'
                        })
                        current_chunk = ""
                
                # Add the last chunk if it has content
                if current_chunk.strip():
                    chunks.append({
                        'text': current_chunk.strip(),
                        'chunk_id': len(chunks),
                        'section': f'Section_{i+1}',
                        'document_type': 'main'
                    })
            else:
                # Section is small enough, use as is
                chunks.append({
                    'text': section,
                    'chunk_id': len(chunks),
                    'section': f'Section_{i+1}',
                    'document_type': 'main'
                })
        
        return chunks

    def chunk_faq_document(self, text: str) -> List[Dict]:
        """Chunk FAQ document by Q&A pairs - each Q&A becomes one chunk."""
        chunks = []
        current_qa = ""
        current_question = ""
        current_answer = ""
        
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
            
            # Check if this is a question
            if line.startswith('Q:'):
                # Save previous Q&A if exists
                if current_question and current_answer:
                    qa_text = f"Q: {current_question}\nA: {current_answer}"
                    chunks.append({
                        'text': qa_text.strip(),
                        'chunk_id': len(chunks),
                        'section': 'FAQ',
                        'document_type': 'faq',
                        'question': current_question,
                        'answer': current_answer
                    })
                
                # Start new Q&A
                current_question = line[2:].strip()  # Remove 'Q:' prefix
                current_answer = ""
                
            elif line.startswith('A:'):
                # This is an answer
                current_answer = line[2:].strip()  # Remove 'A:' prefix
                
            elif current_answer:
                # Continuation of answer
                current_answer += " " + line
        
        # Add the last Q&A pair
        if current_question and current_answer:
            qa_text = f"Q: {current_question}\nA: {current_answer}"
            chunks.append({
                'text': qa_text.strip(),
                'chunk_id': len(chunks),
                'section': 'FAQ',
                'document_type': 'faq',
                'question': current_question,
                'answer': current_answer
            })
        
        return chunks
    
    def build_and_save_index(self, main_doc_path: str, faq_doc_path: str):
        """Build and save the complete index from both documents."""
        all_chunks = []
        
        # Process main document
        print("Loading main document...")
        with open(main_doc_path, 'r', encoding='utf-8') as f:
            main_text = f.read()
        
        print("Chunking main document...")
        main_chunks = self.chunk_main_document(main_text)
        all_chunks.extend(main_chunks)
        print(f"Created {len(main_chunks)} chunks from main document")
        
        # Process FAQ document
        print("Loading FAQ document...")
        with open(faq_doc_path, 'r', encoding='utf-8') as f:
            faq_text = f.read()
        
        print("Chunking FAQ document...")
        faq_chunks = self.chunk_faq_document(faq_text)
        all_chunks.extend(faq_chunks)
        print(f"Created {len(faq_chunks)} chunks from FAQ document")
        
        print(f"Total chunks created: {len(all_chunks)}")
        
        # Extract text for embedding
        texts = [chunk['text'] for chunk in all_chunks]
        
        print("Generating embeddings...")
        embeddings = self.model.encode(texts, convert_to_tensor=True, show_progress_bar=True)
        
        print("Normalizing embeddings...")
        embeddings = normalize_embeddings(embeddings)
        embeddings_np = embeddings.cpu().numpy()
        
        print("Creating FAISS index...")
        dimension = embeddings_np.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings_np)
        
        print(f"Index created with {index.ntotal} vectors")
        
        # Save everything
        self.save_index(index, texts, all_chunks)
        
        print("✅ Index building completed!")
        return index, texts, all_chunks
    
    def save_index(self, index, documents, metadata):
        """Save the index and metadata."""
        if not os.path.exists('models'):
            os.makedirs('models')
        
        # Save FAISS index
        faiss.write_index(index, 'models/index.faiss')
        
        # Save metadata
        with open('models/metadata.pkl', 'wb') as f:
            pickle.dump({
                'documents': documents,
                'metadata': metadata
            }, f)
        
        print("Index and metadata saved to models/")


def main():
    """Build the index from both documents."""
    builder = IndexBuilder()
    builder.build_and_save_index(
        'data/IndiVillage_Tech_Solutions_Overview.txt',
        'data/faq.txt'
    )


if __name__ == "__main__":
    main()
