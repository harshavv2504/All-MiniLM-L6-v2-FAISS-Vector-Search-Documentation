"""
IVF FAISS Chatbot
Interactive chatbot using IVF index for balanced speed and memory efficiency.
"""

import time
import sys
import os
from typing import Dict, Any

# Add current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from document_search import IVFDocumentSearch


class IVFChatbot:
    def __init__(self):
        """Initialize the IVF chatbot."""
        self.search_system = None
        self.session_stats = {
            'queries_count': 0,
            'total_search_time': 0.0,
            'session_start': time.time()
        }
        
        print("🤖 IVF FAISS Chatbot Initialized!")
        print("📊 Index Type: IndexIVFFlat (Cluster-based Approximate Search)")
        print("⚖️ Optimized for: Balanced speed and memory efficiency")
        print("🎯 Expected Accuracy: ~90%")
        print("💾 Memory Usage: Low (cluster-based)")
    
    def initialize_search(self):
        """Initialize the search system (load models once)."""
        if self.search_system is None:
            print("\n🔄 Loading IVF search system...")
            start_time = time.time()
            self.search_system = IVFDocumentSearch()
            self.search_system.load_models()
            load_time = time.time() - start_time
            print(f"✅ Search system loaded in {load_time:.2f} seconds")
            
            # Display index information
            info = self.search_system.get_index_info()
            print(f"\n📊 IVF Index Information:")
            print(f"   🔢 Total vectors: {info['total_vectors']:,}")
            print(f"   📏 Dimensions: {info['dimensions']}")
            print(f"   🏷️ Clusters: {info['clusters']}")
            print(f"   🔍 Search clusters: {info['search_clusters']}")
            print(f"   🎯 Accuracy: {info['expected_accuracy']}")
            print(f"   💾 Memory efficient: {info['memory_efficient']}")
    
    def process_query(self, query: str, top_k: int = 3) -> None:
        """Process a user query and display results."""
        if self.search_system is None:
            self.initialize_search()
        
        print(f"\n🔍 Searching: '{query}'")
        print("⚡ Using IVF index for balanced performance...")
        
        # Measure total response time
        start_time = time.time()
        
        # Perform search
        results, search_time = self.search_system.search_with_timing(query, top_k)
        
        total_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Update session stats
        self.session_stats['queries_count'] += 1
        self.session_stats['total_search_time'] += search_time
        
        # Display results
        print(f"\n📊 Results (Found {len(results)} matches in {search_time:.2f}ms):")
        print(f"⚡ Total response time: {total_time:.2f}ms")
        print("=" * 80)
        
        if not results:
            print("❌ No relevant results found. Try rephrasing your query.")
            return
        
        for i, result in enumerate(results, 1):
            print(f"\n📄 Result {i} (Similarity: {result['similarity_score']:.4f})")
            print(f"🔍 Index: {result['index_type']}")
            print("-" * 40)
            print(result['content'])
            
            if i < len(results):
                print("\n" + "─" * 80)
        
        print("=" * 80)
    
    def display_session_stats(self):
        """Display session statistics."""
        if self.session_stats['queries_count'] == 0:
            print("\n📊 No queries processed yet.")
            return
        
        session_duration = time.time() - self.session_stats['session_start']
        avg_search_time = self.session_stats['total_search_time'] / self.session_stats['queries_count']
        
        print(f"\n📊 Session Statistics:")
        print(f"   🔍 Queries processed: {self.session_stats['queries_count']}")
        print(f"   ⚡ Average search time: {avg_search_time:.2f}ms")
        print(f"   🕒 Session duration: {session_duration:.1f}s")
        print(f"   📊 Index type: IVF (Cluster-based)")
        print(f"   🎯 Accuracy level: ~90% (approximate)")
        print(f"   💾 Memory efficiency: High")
    
    def display_help(self):
        """Display help information."""
        print("""
🤖 IVF FAISS Chatbot Help:

📝 Commands:
   • Type any question to search the knowledge base
   • 'stats' - Show session statistics  
   • 'help' - Show this help message
   • 'quit' or 'exit' - Exit the chatbot

🔍 Search Features:
   • Cluster-based approximate search (IVF)
   • ~90% accuracy with excellent speed
   • Memory-efficient design
   • Returns top 3 most relevant results

⚡ Performance:
   • Fast search through document clusters
   • Balanced speed and memory usage
   • Ideal for medium to large datasets

💡 Tips:
   • Ask specific questions for better results
   • Try different phrasings if needed
   • Use natural language queries
        """)
    
    def run(self):
        """Run the interactive chatbot."""
        print("\n" + "=" * 80)
        print("🚀 IVF FAISS Chatbot Ready!")
        print("💡 Type 'help' for commands, 'quit' to exit")
        print("🔍 Ask me anything about the knowledge base...")
        print("=" * 80)
        
        while True:
            try:
                # Get user input
                user_input = input("\n🤖 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    self.display_session_stats()
                    print("\n👋 Thank you for using IVF FAISS Chatbot!")
                    print("🎯 IVF Index: Perfect balance of speed and memory!")
                    break
                
                elif user_input.lower() == 'help':
                    self.display_help()
                    continue
                
                elif user_input.lower() == 'stats':
                    self.display_session_stats()
                    continue
                
                # Process search query
                self.process_query(user_input)
                
            except KeyboardInterrupt:
                print("\n\n⚠️ Interrupted by user")
                self.display_session_stats()
                print("👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("💡 Please try again or type 'help' for assistance.")


def main():
    """Main function to run the IVF chatbot."""
    chatbot = IVFChatbot()
    chatbot.run()


if __name__ == "__main__":
    main()
