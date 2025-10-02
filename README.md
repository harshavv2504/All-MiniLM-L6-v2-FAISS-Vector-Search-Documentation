# 🚀 All-MiniLM-L6-v2 FAISS Bundle

A comprehensive FAISS comparison framework featuring **three different index types** using the same embedding model (`all-MiniLM-L6-v2`) for performance benchmarking and learning.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![FAISS](https://img.shields.io/badge/FAISS-Index%20Types-green.svg)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📊 **Projects Overview**

| Project | Index Type | Speed | Accuracy | Memory | Use Case |
|---------|------------|-------|----------|--------|----------|
| **`flat_faiss/`** | IndexFlatIP | Medium | 100% | Moderate | Small datasets, exact search |
| **`hnsw_faiss/`** | IndexHNSWFlat | **Ultra Fast** | ~95% | High | Large datasets, speed priority |
| **`ivf_faiss/`** | IndexIVFFlat | Fast | ~90% | Low | Balanced speed/memory |

## 🎯 **Embedding Model: all-MiniLM-L6-v2**
- **Dimensions**: 384
- **Model Size**: ~23MB
- **Speed**: Very fast inference
- **Quality**: Good for general-purpose semantic search
- **Provider**: Sentence Transformers (Hugging Face)

## 📁 **Project Structure**

```
all_minilm_l6_v2_faiss_bundle/
├── flat_faiss/                    # Exact search (100% accuracy)
├── hnsw_faiss/                    # Graph-based approximate search
├── ivf_faiss/                     # Cluster-based approximate search
├── documentation/                 # Model documentation
│   ├── all-MiniLM-L6-v2.md       # Main model documentation
│   └── all-MiniLM-L6-v2-preview.md # Preview documentation
├── requirements.txt               # Minimal dependencies for this bundle
├── .gitignore                    # Git ignore rules for generated files
└── README.md                     # This file
```

## 🚀 **Quick Start**

### 1. **Build Indexes** (Run once for each project)
```bash
# Flat Index
cd flat_faiss && python build_index.py

# HNSW Index  
cd hnsw_faiss && python build_index.py

# IVF Index
cd ivf_faiss && python build_index.py
```

### 2. **Run Chatbots**
```bash
# Flat Chatbot
cd flat_faiss && python chatbot.py

# HNSW Chatbot
cd hnsw_faiss && python chatbot.py

# IVF Chatbot  
cd ivf_faiss && python chatbot.py
```

## ⚡ **Performance Comparison**

| Metric | Flat | HNSW | IVF |
|--------|------|------|-----|
| **Build Time** | Fast | Medium | Medium |
| **Search Speed** | Medium | **Fastest** | Fast |
| **Memory Usage** | Medium | High | **Lowest** |
| **Accuracy** | **100%** | ~95% | ~90% |
| **Training Required** | No | No | **Yes** |

## 🎯 **When to Use Each**

### **Flat Index** 🎯
- **Perfect for**: Small datasets (<10K documents)
- **Accuracy**: 100% exact results
- **Speed**: Linear scan, predictable performance

### **HNSW Index** ⚡
- **Perfect for**: Large datasets, speed-critical applications
- **Accuracy**: ~95% (excellent approximation)
- **Speed**: Logarithmic search complexity

### **IVF Index** ⚖️
- **Perfect for**: Memory-constrained environments
- **Accuracy**: ~90% (good approximation)
- **Speed**: Balanced performance

## 🔧 **Technical Details**

### **Shared Components**
- **Embedding Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **Similarity Metric**: Inner Product (normalized embeddings)
- **Text Processing**: Paragraph-based chunking
- **Data**: Same corpus across all projects

### **Index-Specific Features**

#### **Flat (IndexFlatIP)**
```python
index = faiss.IndexFlatIP(dimensions)  # Exact search
```

#### **HNSW (IndexHNSWFlat)**
```python
index = faiss.IndexHNSWFlat(dimensions, 32)  # Graph-based
index.hnsw.efConstruction = 200
index.hnsw.efSearch = 100
```

#### **IVF (IndexIVFFlat)**
```python
quantizer = faiss.IndexFlatIP(dimensions)
index = faiss.IndexIVFFlat(quantizer, dimensions, n_clusters)
index.train(embeddings)  # Requires training
index.nprobe = 10  # Search clusters
```

## 📈 **Benchmarking**

Run all three chatbots with the same queries to compare:
- **Latency**: Time per search
- **Accuracy**: Result relevance
- **Memory**: RAM usage

## 🛠️ **Installation**

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Install Dependencies
```bash
# Clone the repository
git clone <your-repo-url>
cd all_minilm_l6_v2_faiss_bundle

# Install requirements
pip install -r requirements.txt
```

**Bundle-specific requirements:**
- `sentence-transformers` - For all-MiniLM-L6-v2 embeddings
- `faiss-cpu` - For similarity search indexes
- `numpy` - For numerical operations
- `torch` - PyTorch backend (auto-installed)

## 📚 **Documentation**

The `documentation/` folder contains detailed information about the all-MiniLM-L6-v2 embedding model:
- **`all-MiniLM-L6-v2.md`** - Complete model documentation
- **`all-MiniLM-L6-v2-preview.md`** - Quick preview and overview

## 🎉 **Perfect for Learning**

This bundle is ideal for:
- **Understanding FAISS index types**
- **Performance benchmarking**
- **Choosing the right index for your use case**
- **Comparing speed vs accuracy trade-offs**
- **Learning semantic search fundamentals**

## 🤝 **Contributing**

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 **License**

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 **Acknowledgments**

- [Facebook Research](https://github.com/facebookresearch/faiss) for FAISS
- [Hugging Face](https://huggingface.co/sentence-transformers) for sentence-transformers
- [Sentence Transformers](https://www.sbert.net/) for the all-MiniLM-L6-v2 model

---

**🚀 Happy Searching!** Choose the index that best fits your performance requirements!
