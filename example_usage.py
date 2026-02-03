"""
Example usage script demonstrating how to use the components
"""

from document_processor import DocumentProcessor
from graph_extractor import GraphExtractor
from milvus_graph_store import MilvusGraphStore
from gradio_app import GraphRAGApp

def example_document_processing():
    """Example: Process documents"""
    print("=== Document Processing Example ===")
    
    processor = DocumentProcessor()
    
    # Process a single PDF
    # result = processor.process_pdf("example.pdf")
    # print(f"Processed PDF: {result['type']}")
    
    # Process a directory
    # results = processor.process_directory("./documents", recursive=True)
    # print(f"Processed {len(results)} documents")
    
    print("Document processor ready!")


def example_graph_extraction():
    """Example: Extract graph from documents"""
    print("\n=== Graph Extraction Example ===")
    
    extractor = GraphExtractor()
    
    # Example document
    example_doc = {
        'type': 'text',
        'path': 'example.txt',
        'text': 'John Smith works at Microsoft. Microsoft is located in Seattle. '
                'John created the Windows operating system. Apple is a competitor of Microsoft.',
        'metadata': {
            'file_name': 'example.txt'
        }
    }
    
    result = extractor.process_document(example_doc)
    print(f"Extracted {result['entity_count']} entities and {result['relationship_count']} relationships")
    
    print("\nEntities:")
    for entity in result['entities']:
        print(f"  - {entity['name']} ({entity['type']})")
    
    print("\nRelationships:")
    for rel in result['relationships']:
        print(f"  - {rel['source_entity']} --[{rel['type']}]--> {rel['target_entity']}")


def example_milvus_storage():
    """Example: Store and query graph in Milvus"""
    print("\n=== Milvus Storage Example ===")
    
    # Initialize store
    store = MilvusGraphStore(
        host="localhost",
        port=19530,
        collection_name="example_graph"
    )
    
    # Example graph data
    example_graph = {
        'entities': [
            {'id': 'entity_0', 'name': 'John Smith', 'type': 'PERSON', 'source_doc': 'doc1.txt'},
            {'id': 'entity_1', 'name': 'Microsoft', 'type': 'ORG', 'source_doc': 'doc1.txt'},
            {'id': 'entity_2', 'name': 'Seattle', 'type': 'GPE', 'source_doc': 'doc1.txt'}
        ],
        'relationships': [
            {
                'source': 'entity_0',
                'target': 'entity_1',
                'type': 'WORKS_AT',
                'source_entity': 'John Smith',
                'target_entity': 'Microsoft',
                'context': 'John Smith works at Microsoft',
                'source_doc': 'doc1.txt'
            },
            {
                'source': 'entity_1',
                'target': 'entity_2',
                'type': 'LOCATED_IN',
                'source_entity': 'Microsoft',
                'target_entity': 'Seattle',
                'context': 'Microsoft is located in Seattle',
                'source_doc': 'doc1.txt'
            }
        ]
    }
    
    # Store graph
    print("Storing graph in Milvus...")
    # store.store_graph(example_graph)
    print("Graph stored!")
    
    # Query graph
    print("\nQuerying graph...")
    # results = store.graph_rag_query("Who works at Microsoft?", top_k=3)
    # print(f"Found {len(results['relevant_entities'])} relevant entities")
    
    print("Milvus store ready!")


def example_gradio_app():
    """Example: Launch Gradio app"""
    print("\n=== Gradio App Example ===")
    print("To launch the Gradio app, run:")
    print("  python gradio_app.py")
    print("\nOr use the GraphRAGApp class:")
    print("  from gradio_app import GraphRAGApp")
    print("  app = GraphRAGApp()")
    print("  app.launch(server_port=7860)")


def example_complete_pipeline():
    """Example: Complete pipeline"""
    print("\n=== Complete Pipeline Example ===")
    print("To run the complete pipeline, use main.py:")
    print("  python main.py /path/to/documents --clear-existing")
    print("\nThis will:")
    print("  1. Process all documents in the directory")
    print("  2. Extract entities and relationships")
    print("  3. Store the graph in Milvus")
    print("  4. Ready for querying via Gradio app")


if __name__ == "__main__":
    print("Docling-Milvus Graph RAG - Example Usage\n")
    
    example_document_processing()
    example_graph_extraction()
    example_milvus_storage()
    example_gradio_app()
    example_complete_pipeline()
    
    print("\n=== Setup Instructions ===")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Install spaCy model: python -m spacy download en_core_web_sm")
    print("3. Start Milvus server (Docker or local)")
    print("4. Process documents: python main.py /path/to/documents")
    print("5. Launch Gradio app: python gradio_app.py")
