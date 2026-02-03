# Docling-Milvus Graph RAG Application

A complete pipeline for processing documents (PDFs, images, Word documents, and text files) using Docling and Docling Granite, extracting knowledge graphs, storing them in Milvus, and querying via a Gradio interface.

## Features

- **Document Processing**: Supports PDFs, PDF images, Word documents (.docx, .doc), and text files (.txt, .md)
- **Advanced Extraction**: Uses Docling for PDF processing and Docling Granite for advanced image/document analysis
- **Knowledge Graph Extraction**: Automatically extracts entities and relationships using NLP (spaCy)
- **Vector Database Storage**: Stores graph data in Milvus with vector embeddings for semantic search
- **Graph RAG**: Query the knowledge graph using natural language
- **Interactive UI**: Gradio-based web interface for querying and exploring the graph

## Architecture

```
Documents → Document Processor → Graph Extractor → Milvus Graph Store → Gradio App
```

1. **Document Processor** (`document_processor.py`): Processes various document types using Docling
2. **Graph Extractor** (`graph_extractor.py`): Extracts entities and relationships using NLP
3. **Milvus Graph Store** (`milvus_graph_store.py`): Stores graph data in Milvus with vector embeddings
4. **Gradio App** (`gradio_app.py`): Provides web interface for querying the graph
5. **Main Script** (`main.py`): Orchestrates the complete pipeline

## Installation

### Prerequisites

1. **Python 3.8+**
2. **Milvus Server**: Install and run Milvus (see [Milvus documentation](https://milvus.io/docs/install_standalone-docker.md))

### Setup

1. Clone or download this repository

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Install spaCy language model:
```bash
python -m spacy download en_core_web_sm
```

4. Start Milvus server (using Docker):
```bash
docker run -d --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:latest
```

Or use Milvus Lite (embedded):
```bash
pip install milvus
```

## Usage

### 1. Process Documents and Create Graph

Process documents and create a knowledge graph in Milvus:

```bash
python main.py /path/to/documents \
  --milvus-host localhost \
  --milvus-port 19530 \
  --collection-name knowledge_graph \
  --clear-existing \
  --output-json processed_docs.json
```

**Options:**
- `input_path`: Path to a document file or directory containing documents
- `--milvus-host`: Milvus server host (default: localhost)
- `--milvus-port`: Milvus server port (default: 19530)
- `--collection-name`: Name of the Milvus collection (default: knowledge_graph)
- `--granite-model`: Optional Docling Granite model name
- `--clear-existing`: Clear existing collections before storing new data
- `--output-json`: Save processed documents as JSON file

**Example:**
```bash
# Process a single PDF
python main.py document.pdf --clear-existing

# Process a directory of documents
python main.py ./documents --clear-existing --output-json results.json
```

### 2. Launch Gradio Application

Start the web interface for querying the graph:

```bash
python gradio_app.py
```

Or use the GraphRAGApp class programmatically:

```python
from gradio_app import GraphRAGApp

app = GraphRAGApp(
    milvus_host="localhost",
    milvus_port=19530,
    collection_name="knowledge_graph"
)
app.launch(server_port=7860)
```

The application will be available at `http://localhost:7860`

### 3. Using Individual Components

#### Document Processor

```python
from document_processor import DocumentProcessor

processor = DocumentProcessor()

# Process a PDF
result = processor.process_pdf("document.pdf")

# Process a directory
results = processor.process_directory("./documents", recursive=True)
```

#### Graph Extractor

```python
from graph_extractor import GraphExtractor

extractor = GraphExtractor()

# Process a document
graph_data = extractor.process_document(document_data)

# Process multiple documents
graph_data = extractor.process_documents(documents)
```

#### Milvus Graph Store

```python
from milvus_graph_store import MilvusGraphStore

store = MilvusGraphStore(
    host="localhost",
    port=19530,
    collection_name="knowledge_graph"
)

# Store graph data
store.store_graph(graph_data)

# Query the graph
results = store.graph_rag_query("Who works at Microsoft?", top_k=5)

# Search entities
entities = store.search_entities("Microsoft", entity_type="ORG")
```

## Supported Document Types

- **PDFs**: `.pdf` - Full text extraction, OCR, tables, and images
- **Word Documents**: `.docx`, `.doc` - Text, paragraphs, tables
- **Text Files**: `.txt`, `.md`, `.text` - Plain text content
- **Images**: `.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.tiff` - Image processing with Docling Granite

## Graph Structure

The knowledge graph consists of:

- **Entities**: Named entities extracted from documents (PERSON, ORG, LOC, etc.)
- **Relationships**: Connections between entities (WORKS_AT, LOCATED_IN, CREATED, etc.)
- **Metadata**: Source documents, context, and additional information

## Query Examples

### Graph RAG Queries
- "Who works at Microsoft?"
- "What companies are located in Seattle?"
- "Find all relationships involving John Smith"

### Entity Search
- Search by name: "Microsoft"
- Filter by type: "ORG"
- Semantic search: "technology companies"

## Configuration

### Environment Variables

Create a `.env` file for configuration:

```env
MILVUS_HOST=localhost
MILVUS_PORT=19530
COLLECTION_NAME=knowledge_graph
GRANITE_MODEL=your-model-name
```

### Milvus Configuration

For production, configure Milvus with appropriate resources:
- Vector dimension: 384 (default for all-MiniLM-L6-v2)
- Index type: IVF_FLAT (default)
- Metric: L2 distance

## Troubleshooting

### Milvus Connection Issues

If you can't connect to Milvus:
1. Ensure Milvus server is running
2. Check host and port settings
3. For Milvus Lite, ensure it's properly installed

### spaCy Model Not Found

Install the required model:
```bash
python -m spacy download en_core_web_sm
```

### Docling Granite Issues

Docling Granite requires specific setup. If you encounter issues:
- Check model availability
- Ensure proper authentication if required
- The system will work without Granite, but with reduced image processing capabilities

### Memory Issues

For large document collections:
- Process documents in batches
- Use `--output-json` to save intermediate results
- Consider using a more powerful Milvus instance

## Project Structure

```
docling-milvus-graph/
├── document_processor.py    # Document processing with Docling
├── graph_extractor.py       # Entity and relationship extraction
├── milvus_graph_store.py    # Milvus integration
├── gradio_app.py           # Gradio web interface
├── main.py                 # Main orchestration script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Dependencies

- **docling**: PDF and document processing
- **docling-granite**: Advanced document analysis
- **pymilvus**: Milvus vector database client
- **gradio**: Web interface framework
- **spacy**: NLP for entity extraction
- **sentence-transformers**: Text embeddings
- **python-docx**: Word document processing
- **Pillow**: Image processing

## License

This project is provided as-is for educational and research purposes.

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## Acknowledgments

- Docling and Docling Granite for document processing
- Milvus for vector database capabilities
- Gradio for the web interface framework
- spaCy for NLP capabilities
