"""
Milvus Graph Store - Stores graph data in Milvus vector database
"""

import logging
from typing import List, Dict, Any, Optional
from pymilvus import (
    connections,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    utility,
    MilvusException
)
import numpy as np
from sentence_transformers import SentenceTransformer
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MilvusGraphStore:
    """Stores and queries graph data in Milvus"""
    
    def __init__(self, 
                 host: str = "localhost",
                 port: int = 19530,
                 collection_name: str = "knowledge_graph",
                 embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize Milvus graph store
        
        Args:
            host: Milvus server host
            port: Milvus server port
            collection_name: Name of the collection to use
            embedding_model: Sentence transformer model for embeddings
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        
        # Connect to Milvus
        try:
            connections.connect(
                alias="default",
                host=host,
                port=port
            )
            logger.info(f"Connected to Milvus at {host}:{port}")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise
        
        # Initialize embedding model
        try:
            self.embedding_model = SentenceTransformer(embedding_model)
            logger.info(f"Loaded embedding model: {embedding_model}")
        except Exception as e:
            logger.warning(f"Could not load embedding model: {e}")
            self.embedding_model = None
        
        # Initialize collections
        self._setup_collections()
    
    def _setup_collections(self):
        """Set up Milvus collections for entities and relationships"""
        # Entity collection schema
        entity_fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=255),
            FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384),  # Default for all-MiniLM-L6-v2
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=5000),
            FieldSchema(name="source_docs", dtype=DataType.VARCHAR, max_length=2000),
        ]
        
        entity_schema = CollectionSchema(
            fields=entity_fields,
            description="Knowledge graph entities"
        )
        
        # Relationship collection schema
        relationship_fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=255),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="target", dtype=DataType.VARCHAR, max_length=255),
            FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="source_entity", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="target_entity", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="context", dtype=DataType.VARCHAR, max_length=2000),
            FieldSchema(name="source_doc", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384),
        ]
        
        relationship_schema = CollectionSchema(
            fields=relationship_fields,
            description="Knowledge graph relationships"
        )
        
        # Create or get collections
        self.entity_collection_name = f"{self.collection_name}_entities"
        self.relationship_collection_name = f"{self.collection_name}_relationships"
        
        try:
            if utility.has_collection(self.entity_collection_name):
                self.entity_collection = Collection(self.entity_collection_name)
                logger.info(f"Using existing entity collection: {self.entity_collection_name}")
            else:
                self.entity_collection = Collection(
                    name=self.entity_collection_name,
                    schema=entity_schema
                )
                logger.info(f"Created entity collection: {self.entity_collection_name}")
            
            if utility.has_collection(self.relationship_collection_name):
                self.relationship_collection = Collection(self.relationship_collection_name)
                logger.info(f"Using existing relationship collection: {self.relationship_collection_name}")
            else:
                self.relationship_collection = Collection(
                    name=self.relationship_collection_name,
                    schema=relationship_schema
                )
                logger.info(f"Created relationship collection: {self.relationship_collection_name}")
        except Exception as e:
            logger.error(f"Error setting up collections: {e}")
            raise
        
        # Create indexes
        self._create_indexes()
    
    def _create_indexes(self):
        """Create indexes for vector search"""
        try:
            # Index for entity embeddings
            if not self.entity_collection.has_index():
                index_params = {
                    "metric_type": "L2",
                    "index_type": "IVF_FLAT",
                    "params": {"nlist": 128}
                }
                self.entity_collection.create_index(
                    field_name="embedding",
                    index_params=index_params
                )
                logger.info("Created index for entity embeddings")
            
            # Index for relationship embeddings
            if not self.relationship_collection.has_index():
                index_params = {
                    "metric_type": "L2",
                    "index_type": "IVF_FLAT",
                    "params": {"nlist": 128}
                }
                self.relationship_collection.create_index(
                    field_name="embedding",
                    index_params=index_params
                )
                logger.info("Created index for relationship embeddings")
            
            # Load collections
            self.entity_collection.load()
            self.relationship_collection.load()
            
        except Exception as e:
            logger.warning(f"Error creating indexes: {e}")
    
    def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text"""
        if self.embedding_model:
            embedding = self.embedding_model.encode(text)
            return embedding.tolist()
        else:
            # Return zero vector if no model
            return [0.0] * 384
    
    def store_entities(self, entities: List[Dict[str, Any]]):
        """
        Store entities in Milvus
        
        Args:
            entities: List of entity dictionaries
        """
        if not entities:
            logger.warning("No entities to store")
            return
        
        logger.info(f"Storing {len(entities)} entities")
        
        data = {
            "id": [],
            "name": [],
            "type": [],
            "embedding": [],
            "metadata": [],
            "source_docs": []
        }
        
        for entity in entities:
            data["id"].append(entity['id'])
            data["name"].append(entity['name'])
            data["type"].append(entity['type'])
            
            # Generate embedding from entity name and type
            embedding_text = f"{entity['name']} {entity['type']}"
            data["embedding"].append(self._generate_embedding(embedding_text))
            
            # Store metadata as JSON string
            metadata = {
                'start': entity.get('start', 0),
                'end': entity.get('end', 0)
            }
            data["metadata"].append(json.dumps(metadata))
            
            # Store source documents
            source_docs = entity.get('source_docs', [entity.get('source_doc', '')])
            if isinstance(source_docs, list):
                data["source_docs"].append(json.dumps(source_docs))
            else:
                data["source_docs"].append(json.dumps([source_docs]))
        
        try:
            self.entity_collection.insert(data)
            self.entity_collection.flush()
            logger.info(f"Successfully stored {len(entities)} entities")
        except Exception as e:
            logger.error(f"Error storing entities: {e}")
            raise
    
    def store_relationships(self, relationships: List[Dict[str, Any]]):
        """
        Store relationships in Milvus
        
        Args:
            relationships: List of relationship dictionaries
        """
        if not relationships:
            logger.warning("No relationships to store")
            return
        
        logger.info(f"Storing {len(relationships)} relationships")
        
        data = {
            "id": [],
            "source": [],
            "target": [],
            "type": [],
            "source_entity": [],
            "target_entity": [],
            "context": [],
            "source_doc": [],
            "embedding": []
        }
        
        for idx, rel in enumerate(relationships):
            rel_id = f"rel_{idx}_{rel['source']}_{rel['target']}"
            data["id"].append(rel_id)
            data["source"].append(rel['source'])
            data["target"].append(rel['target'])
            data["type"].append(rel['type'])
            data["source_entity"].append(rel['source_entity'])
            data["target_entity"].append(rel['target_entity'])
            data["context"].append(rel.get('context', ''))
            data["source_doc"].append(rel.get('source_doc', ''))
            
            # Generate embedding from relationship context
            embedding_text = f"{rel['source_entity']} {rel['type']} {rel['target_entity']} {rel.get('context', '')}"
            data["embedding"].append(self._generate_embedding(embedding_text))
        
        try:
            self.relationship_collection.insert(data)
            self.relationship_collection.flush()
            logger.info(f"Successfully stored {len(relationships)} relationships")
        except Exception as e:
            logger.error(f"Error storing relationships: {e}")
            raise
    
    def store_graph(self, graph_data: Dict[str, Any]):
        """
        Store complete graph data
        
        Args:
            graph_data: Dictionary containing entities and relationships
        """
        entities = graph_data.get('entities', [])
        relationships = graph_data.get('relationships', [])
        
        if entities:
            self.store_entities(entities)
        
        if relationships:
            self.store_relationships(relationships)
        
        logger.info("Graph data stored successfully")
    
    def search_entities(self, query: str, top_k: int = 10, entity_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Search for entities by semantic similarity
        
        Args:
            query: Search query text
            top_k: Number of results to return
            entity_type: Optional filter by entity type
            
        Returns:
            List of matching entities
        """
        self.entity_collection.load()
        
        # Generate query embedding
        query_embedding = [self._generate_embedding(query)]
        
        # Build search parameters
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10}
        }
        
        # Build filter expression if entity type is specified
        expr = None
        if entity_type:
            expr = f'type == "{entity_type}"'
        
        try:
            results = self.entity_collection.search(
                data=query_embedding,
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=expr,
                output_fields=["name", "type", "metadata", "source_docs"]
            )
            
            entities = []
            for hits in results:
                for hit in hits:
                    entity = {
                        'id': hit.id,
                        'name': hit.entity.get('name'),
                        'type': hit.entity.get('type'),
                        'distance': hit.distance,
                        'metadata': json.loads(hit.entity.get('metadata', '{}')),
                        'source_docs': json.loads(hit.entity.get('source_docs', '[]'))
                    }
                    entities.append(entity)
            
            return entities
        except Exception as e:
            logger.error(f"Error searching entities: {e}")
            return []
    
    def get_entity_relationships(self, entity_id: str) -> Dict[str, Any]:
        """
        Get all relationships for an entity
        
        Args:
            entity_id: ID of the entity
            
        Returns:
            Dictionary with outgoing and incoming relationships
        """
        self.relationship_collection.load()
        
        # Search for relationships where entity is source or target
        expr = f'source == "{entity_id}" || target == "{entity_id}"'
        
        try:
            results = self.relationship_collection.query(
                expr=expr,
                output_fields=["id", "source", "target", "type", "source_entity", 
                              "target_entity", "context", "source_doc"]
            )
            
            outgoing = []
            incoming = []
            
            for rel in results:
                rel_dict = {
                    'id': rel.get('id'),
                    'source': rel.get('source'),
                    'target': rel.get('target'),
                    'type': rel.get('type'),
                    'source_entity': rel.get('source_entity'),
                    'target_entity': rel.get('target_entity'),
                    'context': rel.get('context'),
                    'source_doc': rel.get('source_doc')
                }
                
                if rel.get('source') == entity_id:
                    outgoing.append(rel_dict)
                else:
                    incoming.append(rel_dict)
            
            return {
                'outgoing': outgoing,
                'incoming': incoming
            }
        except Exception as e:
            logger.error(f"Error getting entity relationships: {e}")
            return {'outgoing': [], 'incoming': []}
    
    def graph_rag_query(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Perform graph RAG query - find relevant entities and their relationships
        
        Args:
            query: User query
            top_k: Number of top entities to retrieve
            
        Returns:
            Dictionary with relevant entities, relationships, and context
        """
        # Search for relevant entities
        entities = self.search_entities(query, top_k=top_k)
        
        # Get relationships for each entity
        all_relationships = []
        entity_ids = set()
        
        for entity in entities:
            entity_id = entity['id']
            entity_ids.add(entity_id)
            rels = self.get_entity_relationships(entity_id)
            all_relationships.extend(rels['outgoing'])
            all_relationships.extend(rels['incoming'])
        
        # Get connected entities
        connected_entity_ids = set()
        for rel in all_relationships:
            if rel['source'] not in entity_ids:
                connected_entity_ids.add(rel['source'])
            if rel['target'] not in entity_ids:
                connected_entity_ids.add(rel['target'])
        
        # Retrieve connected entities
        connected_entities = []
        if connected_entity_ids:
            try:
                expr = f'id in {list(connected_entity_ids)}'
                results = self.entity_collection.query(
                    expr=expr,
                    output_fields=["id", "name", "type", "metadata", "source_docs"]
                )
                for entity in results:
                    connected_entities.append({
                        'id': entity.get('id'),
                        'name': entity.get('name'),
                        'type': entity.get('type'),
                        'metadata': json.loads(entity.get('metadata', '{}')),
                        'source_docs': json.loads(entity.get('source_docs', '[]'))
                    })
            except Exception as e:
                logger.warning(f"Error retrieving connected entities: {e}")
        
        # Build context from relationships
        context = []
        for rel in all_relationships:
            context.append(rel.get('context', ''))
        
        return {
            'query': query,
            'relevant_entities': entities,
            'connected_entities': connected_entities,
            'relationships': all_relationships,
            'context': context
        }
    
    def clear_collections(self):
        """Clear all data from collections"""
        try:
            utility.drop_collection(self.entity_collection_name)
            utility.drop_collection(self.relationship_collection_name)
            logger.info("Collections cleared")
            self._setup_collections()
        except Exception as e:
            logger.error(f"Error clearing collections: {e}")


if __name__ == "__main__":
    # Example usage
    store = MilvusGraphStore()
    
    # Example graph data
    example_graph = {
        'entities': [
            {'id': 'entity_0', 'name': 'John Smith', 'type': 'PERSON', 'source_doc': 'doc1.txt'},
            {'id': 'entity_1', 'name': 'Microsoft', 'type': 'ORG', 'source_doc': 'doc1.txt'}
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
            }
        ]
    }
    
    # Store graph
    # store.store_graph(example_graph)
    
    # Query
    # results = store.graph_rag_query("Who works at Microsoft?")
    # print(results)
    
    print("Milvus graph store initialized")
