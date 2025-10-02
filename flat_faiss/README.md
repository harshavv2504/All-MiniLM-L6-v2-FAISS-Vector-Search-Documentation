# Document Search System with FAISS + Sentence Transformers

A clean, working document search system that uses Facebook's FAISS for fast similarity search and Sentence Transformers for generating high-quality text embeddings.

## Features

- **Simple Document Chunking**: Paragraph-based chunking that actually works
- **Proper Embedding Generation**: Uses Sentence Transformers with normalization
- **Fast Search**: FAISS IndexFlatIP for efficient similarity search
- **Clean Implementation**: Based on established best practices

## Project Structure

```
sentence_transformers_faiss_project/
├── data/                   # Input documents
├── models/                 # Saved models and indexes (auto-created)
├── requirements.txt        # Python dependencies
├── proper_solution.py     # Working document search system
└── README.md              # This file
```

## Installation

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### 1. Run the Working Solution

```bash
python proper_solution.py
```

### 2. Basic Usage

```python
from proper_solution import ProperDocumentSearch

# Initialize the system
search_system = ProperDocumentSearch()

# Build index from your document
search_system.build_index("data/your_document.txt")

# Search for content
results = search_system.search("What services do you offer?", k=5)

# Display results
for result in results:
    print(f"Section: {result['section']}")
    print(f"Text: {result['text']}")
    print(f"Score: {result['score']}")
    print()
```

## Configuration Options

### Sentence Transformer Models

- `all-MiniLM-L6-v2` (default) - Fast, good quality
- `all-mpnet-base-v2` - Higher quality, slower
- `paraphrase-multilingual-MiniLM-L12-v2` - Multilingual support

### FAISS Index Types

- **Flat** - Exact search, best accuracy, slower for large datasets
- **IVF** - Approximate search, good speed/accuracy balance
- **HNSW** - Graph-based, very fast, good for high-dimensional data

## API Reference

### DocumentSearchSystem

#### `__init__(model_name, index_type)`
Initialize the search system.

#### `build_index(document_path, output_dir, force_rebuild)`
Build search index from a document file.

#### `load_index(model_dir)`
Load a previously built index.

#### `search(query, k, return_metadata)`
Search for similar content in the document.

#### `search_by_section(query, section, k)`
Search within a specific document section.

#### `get_document_sections()`
Get list of all sections in the document.

#### `get_document_stats()`
Get document statistics.

#### `interactive_search()`
Start an interactive search session.

## Example Queries

For the IndiVillage document, try these example queries:

- "What services does IndiVillage offer?"
- "Who is the leadership team?"
- "What awards has the company won?"
- "How do I contact IndiVillage?"
- "What is the company's social impact?"
- "Where are the delivery centers located?"

## Performance Tips

1. **Index Type Selection**:
   - Use `flat` for small documents (< 10K chunks)
   - Use `ivf` for medium documents (10K-100K chunks)
   - Use `hnsw` for large documents (> 100K chunks)

2. **Chunk Size**:
   - Smaller chunks (200-300 chars) for precise results
   - Larger chunks (500-1000 chars) for broader context

3. **Model Selection**:
   - `all-MiniLM-L6-v2` for speed
   - `all-mpnet-base-v2` for quality

## Troubleshooting

### Common Issues

1. **"Model not found"**: The Sentence Transformer model will be downloaded automatically on first use.

2. **"Index not created"**: Make sure to call `build_index()` or `load_index()` before searching.

3. **"Document not found"**: Ensure your document file exists in the specified path.

4. **Memory issues**: For large documents, consider using IVF or HNSW index types.

### Performance Issues

- If search is slow, try using IVF or HNSW index types
- If memory usage is high, reduce chunk size or use smaller embedding models
- For very large documents, consider splitting into multiple files

## Dependencies

- `sentence-transformers>=2.2.2` - Text embeddings
- `faiss-cpu>=1.7.4` - Vector similarity search
- `numpy>=1.21.0` - Numerical operations
- `pandas>=1.3.0` - Data manipulation
- `tqdm>=4.64.0` - Progress bars

## License

This project is open source and available under the MIT License.

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this system.
