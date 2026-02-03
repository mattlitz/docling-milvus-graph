"""
Document Processor using Docling and Docling Granite
Processes PDFs, PDF images, Word documents, and text files
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import PdfFormatOption
from docling_granite import DoclingGranite
import docx
from PIL import Image
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Processes various document types using Docling and Docling Granite"""
    
    def __init__(self, granite_model: Optional[str] = None):
        """
        Initialize the document processor
        
        Args:
            granite_model: Optional model name for Docling Granite
        """
        # Initialize Docling converter with pipeline options
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True  # Enable OCR for scanned PDFs
        pipeline_options.do_table_structure = True  # Extract table structures
        
        pdf_format = PdfFormatOption(
            pipeline_options=pipeline_options
        )
        
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: pdf_format
            }
        )
        
        # Initialize Docling Granite if model is provided
        self.granite = None
        if granite_model:
            try:
                self.granite = DoclingGranite(model=granite_model)
            except Exception as e:
                logger.warning(f"Could not initialize Docling Granite: {e}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """
        Process a PDF file using Docling
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary containing extracted content and metadata
        """
        logger.info(f"Processing PDF: {pdf_path}")
        
        try:
            result = self.converter.convert(pdf_path)
            doc_json = result.document.export_to_dict()
            
            # Extract text content
            text_content = result.document.export_to_text()
            
            # Extract images if any
            images = []
            if hasattr(result.document, 'images'):
                for img in result.document.images:
                    images.append({
                        'data': img.data if hasattr(img, 'data') else None,
                        'metadata': img.metadata if hasattr(img, 'metadata') else {}
                    })
            
            # Extract tables
            tables = []
            if hasattr(result.document, 'tables'):
                for table in result.document.tables:
                    tables.append({
                        'data': table.export_to_dict() if hasattr(table, 'export_to_dict') else str(table),
                        'metadata': table.metadata if hasattr(table, 'metadata') else {}
                    })
            
            return {
                'type': 'pdf',
                'path': pdf_path,
                'text': text_content,
                'structured_data': doc_json,
                'images': images,
                'tables': tables,
                'metadata': {
                    'file_name': os.path.basename(pdf_path),
                    'file_size': os.path.getsize(pdf_path)
                }
            }
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            return {
                'type': 'pdf',
                'path': pdf_path,
                'text': '',
                'structured_data': {},
                'images': [],
                'tables': [],
                'error': str(e)
            }
    
    def process_pdf_images(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract and process images from a PDF
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of extracted images with metadata
        """
        logger.info(f"Extracting images from PDF: {pdf_path}")
        
        pdf_result = self.process_pdf(pdf_path)
        images = []
        
        for idx, img_data in enumerate(pdf_result.get('images', [])):
            image_info = {
                'source_pdf': pdf_path,
                'image_index': idx,
                'metadata': img_data.get('metadata', {}),
                'data': img_data.get('data')
            }
            
            # If Docling Granite is available, process the image
            if self.granite and img_data.get('data'):
                try:
                    # Use Granite for advanced image processing
                    granite_result = self.granite.process_image(img_data['data'])
                    image_info['granite_analysis'] = granite_result
                except Exception as e:
                    logger.warning(f"Could not process image with Granite: {e}")
            
            images.append(image_info)
        
        return images
    
    def process_word_document(self, docx_path: str) -> Dict[str, Any]:
        """
        Process a Word document (.docx)
        
        Args:
            docx_path: Path to the Word document
            
        Returns:
            Dictionary containing extracted content
        """
        logger.info(f"Processing Word document: {docx_path}")
        
        try:
            doc = docx.Document(docx_path)
            
            # Extract text from paragraphs
            paragraphs = [para.text for para in doc.paragraphs]
            text_content = '\n'.join(paragraphs)
            
            # Extract tables
            tables = []
            for table in doc.tables:
                table_data = []
                for row in table.rows:
                    row_data = [cell.text for cell in row.cells]
                    table_data.append(row_data)
                tables.append(table_data)
            
            # Extract images (if any embedded)
            images = []
            # Note: python-docx doesn't directly extract images, but we can note their presence
            for rel in doc.part.rels.values():
                if "image" in rel.target_ref:
                    images.append({
                        'reference': rel.target_ref,
                        'type': 'embedded'
                    })
            
            return {
                'type': 'word',
                'path': docx_path,
                'text': text_content,
                'paragraphs': paragraphs,
                'tables': tables,
                'images': images,
                'metadata': {
                    'file_name': os.path.basename(docx_path),
                    'file_size': os.path.getsize(docx_path)
                }
            }
        except Exception as e:
            logger.error(f"Error processing Word document {docx_path}: {e}")
            return {
                'type': 'word',
                'path': docx_path,
                'text': '',
                'paragraphs': [],
                'tables': [],
                'images': [],
                'error': str(e)
            }
    
    def process_text_file(self, txt_path: str) -> Dict[str, Any]:
        """
        Process a plain text file
        
        Args:
            txt_path: Path to the text file
            
        Returns:
            Dictionary containing extracted content
        """
        logger.info(f"Processing text file: {txt_path}")
        
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                text_content = f.read()
            
            return {
                'type': 'text',
                'path': txt_path,
                'text': text_content,
                'metadata': {
                    'file_name': os.path.basename(txt_path),
                    'file_size': os.path.getsize(txt_path)
                }
            }
        except Exception as e:
            logger.error(f"Error processing text file {txt_path}: {e}")
            return {
                'type': 'text',
                'path': txt_path,
                'text': '',
                'error': str(e)
            }
    
    def process_image_file(self, image_path: str) -> Dict[str, Any]:
        """
        Process an image file using Docling Granite if available
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing extracted content
        """
        logger.info(f"Processing image file: {image_path}")
        
        try:
            # Load image
            img = Image.open(image_path)
            
            result = {
                'type': 'image',
                'path': image_path,
                'metadata': {
                    'file_name': os.path.basename(image_path),
                    'file_size': os.path.getsize(image_path),
                    'format': img.format,
                    'size': img.size
                }
            }
            
            # Process with Docling Granite if available
            if self.granite:
                try:
                    with open(image_path, 'rb') as f:
                        image_data = f.read()
                    granite_result = self.granite.process_image(image_data)
                    result['granite_analysis'] = granite_result
                    result['text'] = granite_result.get('text', '') if isinstance(granite_result, dict) else str(granite_result)
                except Exception as e:
                    logger.warning(f"Could not process image with Granite: {e}")
                    result['text'] = ''
            else:
                result['text'] = ''
            
            return result
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return {
                'type': 'image',
                'path': image_path,
                'text': '',
                'error': str(e)
            }
    
    def process_directory(self, directory_path: str, recursive: bool = True) -> List[Dict[str, Any]]:
        """
        Process all supported documents in a directory
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to process subdirectories recursively
            
        Returns:
            List of processed documents
        """
        directory = Path(directory_path)
        if not directory.exists():
            logger.error(f"Directory does not exist: {directory_path}")
            return []
        
        results = []
        
        # Supported file extensions
        pdf_extensions = {'.pdf'}
        word_extensions = {'.docx', '.doc'}
        text_extensions = {'.txt', '.md', '.text'}
        image_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff'}
        
        pattern = '**/*' if recursive else '*'
        
        for file_path in directory.glob(pattern):
            if not file_path.is_file():
                continue
            
            suffix = file_path.suffix.lower()
            
            if suffix in pdf_extensions:
                result = self.process_pdf(str(file_path))
                results.append(result)
            elif suffix in word_extensions:
                result = self.process_word_document(str(file_path))
                results.append(result)
            elif suffix in text_extensions:
                result = self.process_text_file(str(file_path))
                results.append(result)
            elif suffix in image_extensions:
                result = self.process_image_file(str(file_path))
                results.append(result)
        
        logger.info(f"Processed {len(results)} documents from {directory_path}")
        return results
    
    def export_results(self, results: List[Dict[str, Any]], output_path: str):
        """
        Export processed results to JSON file
        
        Args:
            results: List of processed documents
            output_path: Path to save the JSON file
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Exported results to {output_path}")


if __name__ == "__main__":
    # Example usage
    processor = DocumentProcessor()
    
    # Process a single file
    # result = processor.process_pdf("example.pdf")
    
    # Process a directory
    # results = processor.process_directory("./documents", recursive=True)
    # processor.export_results(results, "processed_documents.json")
    
    print("Document processor initialized. Use the methods to process your documents.")
