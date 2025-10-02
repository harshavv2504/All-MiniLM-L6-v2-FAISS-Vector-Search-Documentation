"""
Ultra-Fast HNSW FAISS Chatbot
Interactive chatbot using HNSW (Hierarchical Navigable Small World) graph-based search.
"""

import os
import sys
from typing import List, Dict

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from document_search import HNSWDocumentSearch


class HNSWChatbot:
    def __init__(self):
        """Initialize the ultra-fast HNSW chatbot."""
        self.search_system = HNSWDocumentSearch()
        self.is_ready = False
        self.session_stats = {
            'total_queries': 0,
            'total_time_ms': 0,
            'total_embedding_time_ms': 0,
            'total_search_time_ms': 0
        }

    def initialize(self) -> bool:
        """Initialize the chatbot by loading the ultra-fast HNSW search system."""
        try:
            print("🔄 Loading HNSW index and pre-loading Sentence Transformer model...")
            self.search_system.load_index()
            self.is_ready = True
            print("🚀 Ultra-Fast HNSW Chatbot ready!")
            print("⚡ Graph-based search | <5ms HNSW queries | Local processing")
            print("🎯 384 dimensions | O(log N) complexity | 95-99% accuracy")
            print("💰 Free local processing | No API costs!")
            return True
        except Exception as e:
            print(f"❌ Failed to initialize HNSW chatbot: {e}")
            return False

    def search_and_respond(self, query: str, k: int = 3) -> Dict:
        """Search for relevant documents using ultra-fast HNSW and format response."""
        if not self.is_ready:
            return {"error": "Chatbot not initialized"}
        
        try:
            # Perform ultra-fast HNSW search with timing
            search_result = self.search_system.search_with_timing(query, k=k)
            
            # Update session statistics
            self.session_stats['total_queries'] += 1
            self.session_stats['total_time_ms'] += search_result['search_time_ms']
            self.session_stats['total_embedding_time_ms'] += search_result['embedding_time_ms']
            self.session_stats['total_search_time_ms'] += search_result['hnsw_search_time_ms']
            
            # Format response
            response = self.format_response(search_result)
            
            return {
                "query": query,
                "response": response,
                "search_time_ms": search_result['search_time_ms'],
                "embedding_time_ms": search_result['embedding_time_ms'],
                "hnsw_search_time_ms": search_result['hnsw_search_time_ms'],
                "total_results": search_result['total_results'],
                "model_info": search_result['model_info'],
                "hnsw_info": search_result['hnsw_info'],
                "session_stats": self.session_stats.copy()
            }
            
        except Exception as e:
            return {"error": f"HNSW search failed: {e}"}

    def format_response(self, search_result: Dict) -> str:
        """Format search results into a readable response."""
        if not search_result['results']:
            return "I couldn't find any relevant information for your query."
        
        response_parts = []
        response_parts.append(f"🔍 Found {len(search_result['results'])} relevant results:\n")
        
        for i, result in enumerate(search_result['results'], 1):
            doc_type = result.get('document_type', 'unknown').upper()
            section = result.get('section', 'Unknown')
            text = result['text']
            score = result['score']
            
            response_parts.append(f"{i}. 📄 {doc_type} - {section} (Score: {score:.3f})")
            response_parts.append(f"   {text}\n")
        
        return "\n".join(response_parts)

    def run_interactive(self):
        """Run the ultra-fast interactive HNSW chatbot loop."""
        if not self.initialize():
            return
        
        print(f"\n{'='*70}")
        print(f"💬 ULTRA-FAST HNSW CHATBOT")
        print(f"{'='*70}")
        print("Ask questions about IndiVillage Tech Solutions!")
        print("Type 'quit', 'exit', or 'bye' to end the conversation.")
        print("Type 'help' for available commands.")
        print("Type 'info' to see system information.")
        print("Type 'stats' to see session statistics.")
        print("Type 'optimize' to optimize HNSW parameters.")
        print(f"{'='*70}\n")
        
        while True:
            try:
                # Get user input
                user_input = input("🤔 You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle special commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    self.show_session_summary()
                    print("👋 Goodbye! Thanks for using Ultra-Fast HNSW Chatbot!")
                    break
                
                elif user_input.lower() == 'help':
                    self.show_help()
                    continue
                
                elif user_input.lower() == 'info':
                    self.show_system_info()
                    continue
                
                elif user_input.lower() == 'stats':
                    self.show_session_stats()
                    continue
                
                elif user_input.lower() == 'examples':
                    self.show_example_queries()
                    continue
                
                elif user_input.lower() == 'benchmark':
                    self.run_quick_benchmark()
                    continue
                
                elif user_input.lower() == 'optimize':
                    self.optimize_hnsw_params()
                    continue
                
                # Process the query with ultra-fast HNSW search
                print("⚡ Searching with HNSW graph...")
                result = self.search_and_respond(user_input, k=3)
                
                if "error" in result:
                    print(f"❌ {result['error']}")
                    continue
                
                # Display results with detailed performance metrics
                print(f"\n🤖 Bot: {result['response']}")
                print(f"⚡ Total: {result['search_time_ms']:.2f}ms | "
                      f"Embedding: {result['embedding_time_ms']:.2f}ms | "
                      f"HNSW: {result['hnsw_search_time_ms']:.2f}ms")
                print(f"🚀 Speed: {1000/result['search_time_ms']:.1f} q/s | "
                      f"Model: {result['model_info']['model']} ({result['model_info']['dimensions']}D)")
                print(f"🎯 HNSW: M={result['hnsw_info']['M']}, efSearch={result['hnsw_info']['efSearch']}")
                print("-" * 70)
                
            except KeyboardInterrupt:
                self.show_session_summary()
                print(f"\n👋 Goodbye! Thanks for using Ultra-Fast HNSW Chatbot!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")

    def show_help(self):
        """Show help information."""
        print(f"\n{'='*60}")
        print(f"📚 ULTRA-FAST HNSW CHATBOT HELP")
        print(f"{'='*60}")
        print("Available commands:")
        print("  help      - Show this help message")
        print("  info      - Show system information")
        print("  stats     - Show session statistics")
        print("  examples  - Show example queries")
        print("  benchmark - Run quick performance test")
        print("  optimize  - Optimize HNSW parameters")
        print("  quit/exit/bye - End the conversation")
        print("\nJust type your question to search!")
        print("The bot will find the most relevant information from:")
        print("  📄 IndiVillage company documents")
        print("  ❓ Frequently Asked Questions")
        print("\n⚡ Ultra-fast HNSW features:")
        print("  🎯 Graph-based approximate search")
        print("  ⚡ <5ms search latency")
        print("  🚀 O(log N) search complexity")
        print("  💰 Free local processing")
        print(f"{'='*60}\n")

    def show_system_info(self):
        """Show ultra-fast HNSW system information."""
        try:
            info = self.search_system.get_system_info()
            
            print(f"\n{'='*60}")
            print(f"🔧 ULTRA-FAST HNSW SYSTEM INFORMATION")
            print(f"{'='*60}")
            print(f"Model: {info['model']}")
            print(f"Dimensions: {info['dimensions']}")
            print(f"Index type: {info['index_type']}")
            print(f"Local processing: {info['local_processing']}")
            print(f"API cost: {info['api_cost']}")
            print(f"Total documents: {info['total_documents']}")
            print(f"Memory usage: {info['index_info']['memory_usage_mb']:.2f} MB")
            print(f"Expected speed: {info['index_info']['performance_characteristics']['expected_search_time']}")
            print(f"Search complexity: {info['index_info']['performance_characteristics']['search_complexity']}")
            print(f"Accuracy: {info['index_info']['performance_characteristics']['accuracy']}")
            print(f"Scalability: {info['index_info']['performance_characteristics']['scalability']}")
            print(f"Optimization: {info['optimization']}")
            print(f"Status: {info['status']}")
            
            # HNSW parameters
            hnsw_params = info['index_info']['hnsw_parameters']
            print(f"\n🎯 HNSW Parameters:")
            print(f"M: {hnsw_params['M']} (connections per node)")
            print(f"efConstruction: {hnsw_params['efConstruction']} (build quality)")
            print(f"efSearch: {hnsw_params['efSearch']} (search quality)")
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"❌ Could not retrieve system info: {e}\n")

    def show_session_stats(self):
        """Show current session statistics."""
        stats = self.session_stats
        
        print(f"\n{'='*60}")
        print(f"📊 HNSW SESSION STATISTICS")
        print(f"{'='*60}")
        
        if stats['total_queries'] > 0:
            avg_time = stats['total_time_ms'] / stats['total_queries']
            avg_embedding_time = stats['total_embedding_time_ms'] / stats['total_queries']
            avg_search_time = stats['total_search_time_ms'] / stats['total_queries']
            
            print(f"Total queries: {stats['total_queries']}")
            print(f"Total time: {stats['total_time_ms']:.2f} ms")
            print(f"Average total time: {avg_time:.2f} ms per query")
            print(f"Average embedding time: {avg_embedding_time:.2f} ms per query")
            print(f"Average HNSW search time: {avg_search_time:.2f} ms per query")
            print(f"Average speed: {1000/avg_time:.1f} queries/second")
            print(f"Performance class: Ultra-fast graph-based search")
            print(f"Cost: Free (local processing)")
        else:
            print("No queries processed yet.")
        
        print(f"{'='*60}\n")

    def show_example_queries(self):
        """Show example queries optimized for HNSW search."""
        examples = [
            "What services does IndiVillage offer?",
            "Who is the CEO of the company?",
            "What awards has IndiVillage won?",
            "How can I contact IndiVillage?",
            "What makes IndiVillage different?",
            "What industries does the company serve?",
            "What is the company's experience?",
            "What are IndiVillage's core values?",
            "What technology solutions are available?",
            "How long has the company been in business?",
            "What is the company's mission?",
            "Where is IndiVillage located?"
        ]
        
        print(f"\n{'='*60}")
        print(f"💡 EXAMPLE QUERIES (HNSW Ultra-Fast)")
        print(f"{'='*60}")
        print("Try asking questions like:")
        for i, example in enumerate(examples, 1):
            print(f"  {i:2d}. {example}")
        print(f"\n⚡ All queries processed with HNSW graph search!")
        print(f"🎯 Expected response time: <10ms per query")
        print(f"💰 Cost: Free (local processing)")
        print(f"{'='*60}\n")

    def run_quick_benchmark(self):
        """Run a quick HNSW performance benchmark."""
        print(f"\n🚀 Running ultra-fast HNSW benchmark...")
        
        benchmark_queries = [
            "What services does IndiVillage offer?",
            "Who is the CEO?",
            "How to contact the company?",
            "What makes IndiVillage unique?",
            "What industries are served?"
        ]
        
        try:
            benchmark_results = self.search_system.benchmark_hnsw_search(benchmark_queries)
            
            print(f"\n📊 HNSW BENCHMARK RESULTS:")
            print(f"   Queries: {benchmark_results['total_queries']}")
            print(f"   Average total time: {benchmark_results['average_time_ms']:.2f} ms")
            print(f"   Average embedding time: {benchmark_results['average_embedding_time_ms']:.2f} ms")
            print(f"   Average HNSW search time: {benchmark_results['average_hnsw_search_time_ms']:.2f} ms")
            print(f"   Speed: {benchmark_results['queries_per_second']:.1f} queries/sec")
            print(f"   Performance class: {benchmark_results['performance_class']}")
            print(f"   Model: {benchmark_results['model']}")
            
        except Exception as e:
            print(f"❌ Benchmark failed: {e}")

    def optimize_hnsw_params(self):
        """Optimize HNSW parameters interactively."""
        print(f"\n🎯 Optimizing HNSW parameters...")
        
        try:
            optimization = self.search_system.optimize_hnsw_parameters()
            
            print(f"Test query: {optimization['test_query']}")
            print(f"Recommendation: {optimization['recommendation']}")
            
            params = optimization['current_params']
            print(f"\nCurrent HNSW parameters:")
            print(f"  M: {params['M']} (connections per node)")
            print(f"  efConstruction: {params['efConstruction']} (build quality)")
            print(f"  efSearch: {params['efSearch']} (search quality)")
            
        except Exception as e:
            print(f"❌ Optimization failed: {e}")

    def show_session_summary(self):
        """Show session summary when exiting."""
        stats = self.session_stats
        
        if stats['total_queries'] > 0:
            print(f"\n{'='*60}")
            print(f"📊 HNSW SESSION SUMMARY")
            print(f"{'='*60}")
            
            avg_time = stats['total_time_ms'] / stats['total_queries']
            avg_embedding_time = stats['total_embedding_time_ms'] / stats['total_queries']
            avg_search_time = stats['total_search_time_ms'] / stats['total_queries']
            
            print(f"Total queries processed: {stats['total_queries']}")
            print(f"Average total time: {avg_time:.2f} ms")
            print(f"Average embedding time: {avg_embedding_time:.2f} ms")
            print(f"Average HNSW search time: {avg_search_time:.2f} ms")
            print(f"Average speed: {1000/avg_time:.1f} queries/second")
            print(f"Performance: Ultra-fast graph-based search")
            print(f"Efficiency rating: ⚡⚡⚡ Maximum (local)")

    def batch_test(self, queries: List[str]) -> Dict:
        """Test the HNSW chatbot with a batch of queries."""
        if not self.is_ready:
            if not self.initialize():
                return {"error": "Failed to initialize"}
        
        print(f"🧪 Testing ultra-fast HNSW chatbot with {len(queries)} queries...")
        
        results = []
        total_time = 0
        total_embedding_time = 0
        total_search_time = 0
        
        for i, query in enumerate(queries, 1):
            print(f"Testing query {i}/{len(queries)}: {query[:50]}...")
            
            result = self.search_and_respond(query, k=3)
            if "error" not in result:
                results.append(result)
                total_time += result['search_time_ms']
                total_embedding_time += result['embedding_time_ms']
                total_search_time += result['hnsw_search_time_ms']
        
        avg_time = total_time / len(results) if results else 0
        
        return {
            "total_queries": len(queries),
            "successful_queries": len(results),
            "failed_queries": len(queries) - len(results),
            "total_time_ms": total_time,
            "average_time_ms": avg_time,
            "average_embedding_time_ms": total_embedding_time / len(results) if results else 0,
            "average_hnsw_search_time_ms": total_search_time / len(results) if results else 0,
            "performance_class": "Ultra-fast HNSW",
            "results": results
        }


def main():
    """Main function to run the ultra-fast HNSW chatbot."""
    chatbot = HNSWChatbot()
    
    # Check if we're running in test mode
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        # Run batch test
        test_queries = [
            "What services does IndiVillage offer?",
            "Who is the CEO?",
            "What awards has the company won?",
            "How to contact IndiVillage?",
            "What makes the company unique?",
            "What industries are served?",
            "What is the company experience?",
            "What are the core values?"
        ]
        
        test_results = chatbot.batch_test(test_queries)
        
        print(f"\n{'='*60}")
        print(f"🧪 ULTRA-FAST HNSW BATCH TEST RESULTS")
        print(f"{'='*60}")
        print(f"Total queries: {test_results['total_queries']}")
        print(f"Successful: {test_results['successful_queries']}")
        print(f"Failed: {test_results['failed_queries']}")
        print(f"Average total time: {test_results['average_time_ms']:.2f} ms")
        print(f"Average embedding time: {test_results['average_embedding_time_ms']:.2f} ms")
        print(f"Average HNSW search time: {test_results['average_hnsw_search_time_ms']:.2f} ms")
        print(f"Performance: {test_results['performance_class']}")
        print(f"Speed rating: ⚡⚡⚡ Ultra-fast graph-based")
        print(f"{'='*60}")
        
    else:
        # Run interactive chatbot
        chatbot.run_interactive()


if __name__ == "__main__":
    main()
