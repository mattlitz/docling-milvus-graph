"""
Gradio Application for Graph RAG
Provides a user interface for querying the knowledge graph
"""

import gradio as gr
import logging
from typing import Dict, Any, List
from milvus_graph_store import MilvusGraphStore
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GraphRAGApp:
    """Gradio application for graph RAG"""
    
    def __init__(self, 
                 milvus_host: str = "localhost",
                 milvus_port: int = 19530,
                 collection_name: str = "knowledge_graph"):
        """
        Initialize the Gradio app
        
        Args:
            milvus_host: Milvus server host
            milvus_port: Milvus server port
            collection_name: Name of the Milvus collection
        """
        self.store = MilvusGraphStore(
            host=milvus_host,
            port=milvus_port,
            collection_name=collection_name
        )
        self.app = None
    
    def format_entity(self, entity: Dict[str, Any]) -> str:
        """Format entity for display"""
        return f"**{entity['name']}** ({entity['type']})\n- Distance: {entity.get('distance', 'N/A'):.4f}\n- Source docs: {', '.join(entity.get('source_docs', []))}"
    
    def format_relationship(self, rel: Dict[str, Any]) -> str:
        """Format relationship for display"""
        return f"**{rel['source_entity']}** --[{rel['type']}]--> **{rel['target_entity']}**\nContext: {rel.get('context', 'N/A')[:200]}"
    
    def query_graph(self, query: str, top_k: int = 5) -> tuple:
        """
        Query the graph and return formatted results
        
        Args:
            query: User query
            top_k: Number of results to return
            
        Returns:
            Tuple of (entities_text, relationships_text, context_text, graph_json)
        """
        if not query or not query.strip():
            return "Please enter a query.", "", "", ""
        
        try:
            results = self.store.graph_rag_query(query, top_k=top_k)
            
            # Format entities
            entities_text = "## Relevant Entities\n\n"
            if results['relevant_entities']:
                for entity in results['relevant_entities']:
                    entities_text += f"- {self.format_entity(entity)}\n\n"
            else:
                entities_text += "No relevant entities found.\n"
            
            # Format connected entities
            if results['connected_entities']:
                entities_text += "\n## Connected Entities\n\n"
                for entity in results['connected_entities']:
                    entities_text += f"- {self.format_entity(entity)}\n\n"
            
            # Format relationships
            relationships_text = "## Relationships\n\n"
            if results['relationships']:
                for rel in results['relationships']:
                    relationships_text += f"- {self.format_relationship(rel)}\n\n"
            else:
                relationships_text += "No relationships found.\n"
            
            # Format context
            context_text = "## Context\n\n"
            if results['context']:
                unique_contexts = list(set(results['context']))
                for ctx in unique_contexts[:10]:  # Limit to 10 contexts
                    if ctx:
                        context_text += f"- {ctx[:300]}...\n\n"
            else:
                context_text += "No context found.\n"
            
            # JSON output
            graph_json = json.dumps(results, indent=2, default=str)
            
            return entities_text, relationships_text, context_text, graph_json
            
        except Exception as e:
            logger.error(f"Error querying graph: {e}")
            return f"Error: {str(e)}", "", "", ""
    
    def search_entities(self, query: str, entity_type: str = "", top_k: int = 10) -> str:
        """
        Search for entities
        
        Args:
            query: Search query
            entity_type: Optional entity type filter
            top_k: Number of results
            
        Returns:
            Formatted entity results
        """
        if not query or not query.strip():
            return "Please enter a search query."
        
        try:
            entity_type_filter = entity_type if entity_type else None
            entities = self.store.search_entities(query, top_k=top_k, entity_type=entity_type_filter)
            
            if not entities:
                return "No entities found."
            
            result_text = f"## Found {len(entities)} entities\n\n"
            for entity in entities:
                result_text += f"- {self.format_entity(entity)}\n\n"
            
            return result_text
            
        except Exception as e:
            logger.error(f"Error searching entities: {e}")
            return f"Error: {str(e)}"
    
    def get_entity_details(self, entity_id: str) -> str:
        """
        Get detailed information about an entity
        
        Args:
            entity_id: ID of the entity
            
        Returns:
            Formatted entity details
        """
        try:
            rels = self.store.get_entity_relationships(entity_id)
            
            result_text = f"## Entity: {entity_id}\n\n"
            
            result_text += "### Outgoing Relationships\n\n"
            if rels['outgoing']:
                for rel in rels['outgoing']:
                    result_text += f"- {self.format_relationship(rel)}\n\n"
            else:
                result_text += "None\n\n"
            
            result_text += "### Incoming Relationships\n\n"
            if rels['incoming']:
                for rel in rels['incoming']:
                    result_text += f"- {self.format_relationship(rel)}\n\n"
            else:
                result_text += "None\n\n"
            
            return result_text
            
        except Exception as e:
            logger.error(f"Error getting entity details: {e}")
            return f"Error: {str(e)}"
    
    def create_interface(self):
        """Create and return the Gradio interface"""
        with gr.Blocks(title="Graph RAG Application", theme=gr.themes.Soft()) as app:
            gr.Markdown("# 🕸️ Graph RAG Application")
            gr.Markdown("Query your knowledge graph using natural language")
            
            with gr.Tabs():
                # Graph RAG Query Tab
                with gr.Tab("Graph RAG Query"):
                    with gr.Row():
                        with gr.Column(scale=2):
                            query_input = gr.Textbox(
                                label="Enter your query",
                                placeholder="e.g., Who works at Microsoft?",
                                lines=3
                            )
                            with gr.Row():
                                top_k_slider = gr.Slider(
                                    minimum=1,
                                    maximum=20,
                                    value=5,
                                    step=1,
                                    label="Top K results"
                                )
                                query_btn = gr.Button("Query", variant="primary")
                        
                    with gr.Row():
                        with gr.Column():
                            entities_output = gr.Markdown(label="Entities")
                        with gr.Column():
                            relationships_output = gr.Markdown(label="Relationships")
                    
                    with gr.Row():
                        context_output = gr.Markdown(label="Context")
                    
                    with gr.Accordion("Raw JSON Output", open=False):
                        json_output = gr.JSON(label="Query Results")
                    
                    query_btn.click(
                        fn=self.query_graph,
                        inputs=[query_input, top_k_slider],
                        outputs=[entities_output, relationships_output, context_output, json_output]
                    )
                
                # Entity Search Tab
                with gr.Tab("Entity Search"):
                    with gr.Row():
                        with gr.Column():
                            search_query = gr.Textbox(
                                label="Search for entities",
                                placeholder="e.g., Microsoft, John Smith",
                                lines=2
                            )
                            entity_type_filter = gr.Dropdown(
                                choices=["", "PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "DATE"],
                                label="Filter by entity type (optional)",
                                value=""
                            )
                            search_top_k = gr.Slider(
                                minimum=1,
                                maximum=50,
                                value=10,
                                step=1,
                                label="Number of results"
                            )
                            search_btn = gr.Button("Search", variant="primary")
                    
                    search_results = gr.Markdown(label="Search Results")
                    
                    search_btn.click(
                        fn=self.search_entities,
                        inputs=[search_query, entity_type_filter, search_top_k],
                        outputs=[search_results]
                    )
                
                # Entity Details Tab
                with gr.Tab("Entity Details"):
                    with gr.Row():
                        with gr.Column():
                            entity_id_input = gr.Textbox(
                                label="Entity ID",
                                placeholder="e.g., entity_0",
                                lines=1
                            )
                            entity_details_btn = gr.Button("Get Details", variant="primary")
                    
                    entity_details_output = gr.Markdown(label="Entity Details")
                    
                    entity_details_btn.click(
                        fn=self.get_entity_details,
                        inputs=[entity_id_input],
                        outputs=[entity_details_output]
                    )
            
            gr.Markdown("---")
            gr.Markdown("### About")
            gr.Markdown("""
            This application allows you to query a knowledge graph built from your documents.
            
            **Features:**
            - Natural language queries using Graph RAG
            - Entity search and filtering
            - Relationship exploration
            - Context-aware responses
            
            **Usage:**
            1. Use the Graph RAG Query tab to ask natural language questions
            2. Use Entity Search to find specific entities
            3. Use Entity Details to explore relationships for a specific entity
            """)
        
        self.app = app
        return app
    
    def launch(self, share: bool = False, server_name: str = "0.0.0.0", server_port: int = 7860):
        """Launch the Gradio app"""
        if not self.app:
            self.create_interface()
        
        self.app.launch(
            share=share,
            server_name=server_name,
            server_port=server_port
        )


if __name__ == "__main__":
    # Initialize and launch the app
    app = GraphRAGApp()
    app.launch(share=False, server_port=7860)
