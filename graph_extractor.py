"""
Graph Extractor - Extracts entities and relationships from processed documents
"""

import re
import logging
from typing import List, Dict, Any, Set, Tuple
from collections import defaultdict
import spacy
from spacy import displacy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GraphExtractor:
    """Extracts entities and relationships to build a knowledge graph"""
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize the graph extractor
        
        Args:
            model_name: spaCy model name to use for NLP
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            logger.warning(f"Model {model_name} not found. Loading small English model...")
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.error("spaCy model not found. Please install: python -m spacy download en_core_web_sm")
                raise
        
        # Entity types to extract
        self.entity_types = {
            'PERSON', 'ORG', 'GPE', 'LOC', 'PRODUCT', 'EVENT',
            'DATE', 'MONEY', 'PERCENT', 'QUANTITY', 'CARDINAL'
        }
        
        # Relationship patterns
        self.relationship_patterns = [
            (r'(\w+)\s+(?:is|are|was|were)\s+(?:a|an|the)?\s+(\w+)', 'IS_A'),
            (r'(\w+)\s+(?:works?|worked)\s+(?:for|at|in)\s+(\w+)', 'WORKS_AT'),
            (r'(\w+)\s+(?:located|situated)\s+(?:in|at)\s+(\w+)', 'LOCATED_IN'),
            (r'(\w+)\s+(?:owns?|owned)\s+(\w+)', 'OWNS'),
            (r'(\w+)\s+(?:created?|developed?)\s+(\w+)', 'CREATED'),
            (r'(\w+)\s+(?:manages?|managed)\s+(\w+)', 'MANAGES'),
            (r'(\w+)\s+(?:part of|belongs to)\s+(\w+)', 'PART_OF'),
        ]
    
    def extract_entities(self, text: str, doc_metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Extract named entities from text
        
        Args:
            text: Text to extract entities from
            doc_metadata: Metadata about the source document
            
        Returns:
            List of entity dictionaries
        """
        if not text or len(text.strip()) == 0:
            return []
        
        doc = self.nlp(text)
        entities = []
        seen_entities = set()
        
        for ent in doc.ents:
            if ent.label_ in self.entity_types:
                # Normalize entity text
                entity_text = ent.text.strip()
                entity_key = (entity_text.lower(), ent.label_)
                
                if entity_key not in seen_entities:
                    seen_entities.add(entity_key)
                    entities.append({
                        'id': f"{ent.label_}_{len(entities)}",
                        'name': entity_text,
                        'type': ent.label_,
                        'start': ent.start_char,
                        'end': ent.end_char,
                        'source_doc': doc_metadata.get('file_name', 'unknown') if doc_metadata else 'unknown',
                        'source_path': doc_metadata.get('path', '') if doc_metadata else ''
                    })
        
        return entities
    
    def extract_relationships(self, text: str, entities: List[Dict[str, Any]], 
                            doc_metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Extract relationships between entities
        
        Args:
            text: Text to extract relationships from
            entities: List of extracted entities
            doc_metadata: Metadata about the source document
            
        Returns:
            List of relationship dictionaries
        """
        relationships = []
        
        # Create entity lookup by name
        entity_map = {ent['name'].lower(): ent for ent in entities}
        
        # Extract relationships using patterns
        for pattern, rel_type in self.relationship_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entity1_name = match.group(1)
                entity2_name = match.group(2)
                
                entity1 = entity_map.get(entity1_name.lower())
                entity2 = entity_map.get(entity2_name.lower())
                
                if entity1 and entity2 and entity1['id'] != entity2['id']:
                    relationships.append({
                        'source': entity1['id'],
                        'target': entity2['id'],
                        'type': rel_type,
                        'source_entity': entity1['name'],
                        'target_entity': entity2['name'],
                        'source_doc': doc_metadata.get('file_name', 'unknown') if doc_metadata else 'unknown',
                        'context': match.group(0)
                    })
        
        # Extract co-occurrence relationships (entities mentioned in same sentence)
        doc = self.nlp(text)
        for sent in doc.sents:
            sent_entities = [
                ent for ent in entities 
                if sent.start_char <= ent['start'] < sent.end_char
            ]
            
            # Create relationships between entities in the same sentence
            for i, ent1 in enumerate(sent_entities):
                for ent2 in sent_entities[i+1:]:
                    if ent1['id'] != ent2['id']:
                        relationships.append({
                            'source': ent1['id'],
                            'target': ent2['id'],
                            'type': 'CO_OCCURS_WITH',
                            'source_entity': ent1['name'],
                            'target_entity': ent2['name'],
                            'source_doc': doc_metadata.get('file_name', 'unknown') if doc_metadata else 'unknown',
                            'context': sent.text[:200]  # First 200 chars of sentence
                        })
        
        return relationships
    
    def extract_key_phrases(self, text: str, top_n: int = 10) -> List[str]:
        """
        Extract key phrases from text
        
        Args:
            text: Text to extract phrases from
            top_n: Number of top phrases to return
            
        Returns:
            List of key phrases
        """
        doc = self.nlp(text)
        
        # Extract noun phrases
        phrases = []
        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) >= 2:  # At least 2 words
                phrases.append(chunk.text.lower())
        
        # Count frequency
        phrase_counts = defaultdict(int)
        for phrase in phrases:
            phrase_counts[phrase] += 1
        
        # Return top N
        sorted_phrases = sorted(phrase_counts.items(), key=lambda x: x[1], reverse=True)
        return [phrase for phrase, count in sorted_phrases[:top_n]]
    
    def process_document(self, doc_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single document and extract graph elements
        
        Args:
            doc_data: Dictionary containing processed document data
            
        Returns:
            Dictionary with extracted entities and relationships
        """
        text = doc_data.get('text', '')
        if not text:
            logger.warning(f"No text found in document: {doc_data.get('path', 'unknown')}")
            return {
                'entities': [],
                'relationships': [],
                'key_phrases': []
            }
        
        metadata = doc_data.get('metadata', {})
        metadata['path'] = doc_data.get('path', '')
        
        # Extract entities
        entities = self.extract_entities(text, metadata)
        
        # Extract relationships
        relationships = self.extract_relationships(text, entities, metadata)
        
        # Extract key phrases
        key_phrases = self.extract_key_phrases(text)
        
        return {
            'document_id': doc_data.get('path', 'unknown'),
            'document_type': doc_data.get('type', 'unknown'),
            'entities': entities,
            'relationships': relationships,
            'key_phrases': key_phrases,
            'entity_count': len(entities),
            'relationship_count': len(relationships)
        }
    
    def process_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process multiple documents and aggregate graph elements
        
        Args:
            documents: List of processed document dictionaries
            
        Returns:
            Dictionary with aggregated graph data
        """
        all_entities = {}
        all_relationships = []
        all_key_phrases = []
        
        for doc in documents:
            graph_data = self.process_document(doc)
            
            # Merge entities (deduplicate by name and type)
            for entity in graph_data['entities']:
                entity_key = (entity['name'].lower(), entity['type'])
                if entity_key not in all_entities:
                    all_entities[entity_key] = entity
                else:
                    # Update source documents list
                    existing = all_entities[entity_key]
                    if 'source_docs' not in existing:
                        existing['source_docs'] = [existing.get('source_doc', '')]
                    if entity.get('source_doc') not in existing['source_docs']:
                        existing['source_docs'].append(entity.get('source_doc', ''))
            
            # Add relationships
            all_relationships.extend(graph_data['relationships'])
            
            # Add key phrases
            all_key_phrases.extend(graph_data['key_phrases'])
        
        # Assign unique IDs to entities
        entity_list = list(all_entities.values())
        entity_id_map = {}
        for idx, entity in enumerate(entity_list):
            new_id = f"entity_{idx}"
            entity_id_map[entity['id']] = new_id
            entity['id'] = new_id
        
        # Update relationship IDs
        for rel in all_relationships:
            rel['source'] = entity_id_map.get(rel['source'], rel['source'])
            rel['target'] = entity_id_map.get(rel['target'], rel['target'])
        
        return {
            'entities': entity_list,
            'relationships': all_relationships,
            'key_phrases': list(set(all_key_phrases)),  # Deduplicate
            'stats': {
                'total_entities': len(entity_list),
                'total_relationships': len(all_relationships),
                'total_documents': len(documents)
            }
        }
    
    def export_graph_data(self, graph_data: Dict[str, Any], output_path: str):
        """
        Export graph data to JSON file
        
        Args:
            graph_data: Graph data dictionary
            output_path: Path to save the JSON file
        """
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Exported graph data to {output_path}")


if __name__ == "__main__":
    # Example usage
    extractor = GraphExtractor()
    
    # Example document
    example_doc = {
        'type': 'text',
        'path': 'example.txt',
        'text': 'John Smith works at Microsoft. Microsoft is located in Seattle. John created the Windows operating system.',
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
