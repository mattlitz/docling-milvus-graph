#!/bin/bash

# Setup script for Docling-Milvus Graph RAG

echo "Setting up Docling-Milvus Graph RAG Application..."
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Install dependencies
echo ""
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Install spaCy model
echo ""
echo "Installing spaCy language model..."
python -m spacy download en_core_web_sm

# Check if Milvus is running (optional)
echo ""
echo "Checking Milvus connection..."
echo "Note: Make sure Milvus is running on localhost:19530"
echo "To start Milvus with Docker:"
echo "  docker run -d --name milvus-standalone -p 19530:19530 -p 9091:9091 milvusdb/milvus:latest"

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Start Milvus server (if not already running)"
echo "2. Process documents: python main.py /path/to/documents --clear-existing"
echo "3. Launch Gradio app: python gradio_app.py"
