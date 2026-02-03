"""
Main orchestration script for document processing and graph creation
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Optional
from document_processor import DocumentProcessor
from graph_extractor import GraphExtractor
from milvus_graph_store import MilvusGraphStore

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def process_documents_to_graph(
    input_path: str,
    milvus_host: str = "localhost",
    milvus_port: int = 19530,
    collection_name: str = "knowledge_graph",
    granite_model: Optional[str] = None,
    clear_existing: bool = False,
    output_json: Optional[str] = None
):
    """
    Complete pipeline: Process documents -> Extract graph -> Store in Milvus
    
    Args:
        input_path: Path to document or directory
        milvus_host: Milvus server host
        milvus_port: Milvus server port
        collection_name: Name of the Milvus collection
        granite_model: Optional Docling Granite model name
        clear_existing: Whether to clear existing collections
        output_json: Optional path to save processed data as JSON
    """
    logger.info("Starting document processing pipeline")
    
    # Step 1: Process documents
    logger.info("Step 1: Processing documents...")
    processor = DocumentProcessor(granite_model=granite_model)
    
    input_path_obj = Path(input_path)
    if input_path_obj.is_file():
        # Process single file
        suffix = input_path_obj.suffix.lower()
        if suffix == '.pdf':
            documents = [processor.process_pdf(input_path)]
        elif suffix in ['.docx', '.doc']:
            documents = [processor.process_word_document(input_path)]
        elif suffix in ['.txt', '.md', '.text']:
            documents = [processor.process_text_file(input_path)]
        else:
            logger.error(f"Unsupported file type: {suffix}")
            return
    elif input_path_obj.is_dir():
        # Process directory
        documents = processor.process_directory(input_path, recursive=True)
    else:
        logger.error(f"Path does not exist: {input_path}")
        return
    
    if not documents:
        logger.warning("No documents processed")
        return
    
    logger.info(f"Processed {len(documents)} documents")
    
    # Save intermediate results if requested
    if output_json:
        processor.export_results(documents, output_json)
        logger.info(f"Saved processed documents to {output_json}")
    
    # Step 2: Extract graph
    logger.info("Step 2: Extracting graph from documents...")
    extractor = GraphExtractor()
    graph_data = extractor.process_documents(documents)
    
    logger.info(f"Extracted {graph_data['stats']['total_entities']} entities and "
                f"{graph_data['stats']['total_relationships']} relationships")
    
    # Step 3: Store in Milvus
    logger.info("Step 3: Storing graph in Milvus...")
    store = MilvusGraphStore(
        host=milvus_host,
        port=milvus_port,
        collection_name=collection_name
    )
    
    if clear_existing:
        logger.info("Clearing existing collections...")
        store.clear_collections()
    
    store.store_graph(graph_data)
    
    logger.info("Pipeline completed successfully!")
    logger.info(f"Graph stored in Milvus collection: {collection_name}")
    logger.info(f"  - Entities: {graph_data['stats']['total_entities']}")
    logger.info(f"  - Relationships: {graph_data['stats']['total_relationships']}")
    logger.info(f"  - Documents: {graph_data['stats']['total_documents']}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Process documents and create a knowledge graph in Milvus"
    )
    
    parser.add_argument(
        "input_path",
        type=str,
        help="Path to document file or directory containing documents"
    )
    
    parser.add_argument(
        "--milvus-host",
        type=str,
        default="localhost",
        help="Milvus server host (default: localhost)"
    )
    
    parser.add_argument(
        "--milvus-port",
        type=int,
        default=19530,
        help="Milvus server port (default: 19530)"
    )
    
    parser.add_argument(
        "--collection-name",
        type=str,
        default="knowledge_graph",
        help="Name of the Milvus collection (default: knowledge_graph)"
    )
    
    parser.add_argument(
        "--granite-model",
        type=str,
        default=None,
        help="Optional Docling Granite model name"
    )
    
    parser.add_argument(
        "--clear-existing",
        action="store_true",
        help="Clear existing collections before storing new data"
    )
    
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save processed documents as JSON"
    )
    
    args = parser.parse_args()
    
    try:
        process_documents_to_graph(
            input_path=args.input_path,
            milvus_host=args.milvus_host,
            milvus_port=args.milvus_port,
            collection_name=args.collection_name,
            granite_model=args.granite_model,
            clear_existing=args.clear_existing,
            output_json=args.output_json
        )
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
