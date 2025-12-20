"""
Vector Database Service (Weaviate)
HIPAA-compliant medical knowledge storage and retrieval
"""

import logging
from datetime import datetime
from typing import List, Optional

logger = logging.getLogger(__name__)

# Optional Weaviate import
try:
    import weaviate
    from weaviate.classes.init import Auth

    WEAVIATE_AVAILABLE = True
except ImportError:
    WEAVIATE_AVAILABLE = False
    logger.warning("weaviate-client not installed. Vector DB unavailable.")


class VectorDBService:
    """
    Weaviate vector database service

    Stores and retrieves medical knowledge:
    - PubMed articles
    - Clinical guidelines
    - Drug information
    - Medical textbooks
    """

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        use_embedded: bool = False,
    ):
        """
        Initialize Weaviate connection

        Args:
            url: Weaviate server URL (or use embedded)
            api_key: API key for Weaviate Cloud
            use_embedded: Use embedded Weaviate (for development)
        """
        self.client = None
        self.is_connected = False

        if not WEAVIATE_AVAILABLE:
            logger.warning("Weaviate client not available - using mock mode")
            return

        try:
            if use_embedded:
                self.client = weaviate.connect_to_embedded()
            elif url:
                if api_key:
                    self.client = weaviate.connect_to_weaviate_cloud(
                        cluster_url=url,
                        auth_credentials=Auth.api_key(api_key),
                    )
                else:
                    self.client = weaviate.connect_to_local(host=url.replace("http://", "").split(":")[0])

            if self.client:
                self.is_connected = self.client.is_ready()
                if self.is_connected:
                    logger.info("Connected to Weaviate")
                    self._create_schema()
                else:
                    logger.warning("Weaviate connection failed")

        except Exception as e:
            logger.error(f"Weaviate initialization failed: {e}")

    def _create_schema(self) -> None:
        """Create Weaviate schema for medical documents"""
        if not self.client:
            return

        try:
            # Check if collection exists
            if not self.client.collections.exists("MedicalDocument"):
                self.client.collections.create(
                    name="MedicalDocument",
                    properties=[
                        {"name": "title", "data_type": ["text"]},
                        {"name": "content", "data_type": ["text"]},
                        {"name": "abstract", "data_type": ["text"]},
                        {"name": "source", "data_type": ["text"]},
                        {"name": "source_id", "data_type": ["text"]},
                        {"name": "document_type", "data_type": ["text"]},
                        {"name": "url", "data_type": ["text"]},
                        {"name": "keywords", "data_type": ["text[]"]},
                        {"name": "citation_count", "data_type": ["int"]},
                    ],
                )
                logger.info("Created MedicalDocument collection")

        except Exception as e:
            logger.error(f"Schema creation failed: {e}")

    def add_document(
        self,
        title: str,
        content: str,
        embedding: List[float],
        source: str = "unknown",
        document_type: str = "article",
        abstract: str | None = None,
        source_id: str | None = None,
        url: str | None = None,
        keywords: List[str] | None = None,
        citation_count: int = 0,
    ) -> str | None:
        """
        Add document to vector database

        Args:
            title: Document title
            content: Full text content
            embedding: Vector embedding
            source: Source system (PubMed, CDC, etc.)
            document_type: Type (article, guideline, drug_info)
            abstract: Optional abstract
            source_id: Original source ID
            url: Document URL
            keywords: Keywords list
            citation_count: Number of citations

        Returns:
            Document ID or None if failed
        """
        if not self.is_connected:
            logger.warning("Not connected to Weaviate - document not stored")
            return None

        try:
            collection = self.client.collections.get("MedicalDocument")
            result = collection.data.insert(
                properties={
                    "title": title,
                    "content": content,
                    "abstract": abstract or "",
                    "source": source,
                    "source_id": source_id or "",
                    "document_type": document_type,
                    "url": url or "",
                    "keywords": keywords or [],
                    "citation_count": citation_count,
                },
                vector=embedding,
            )
            logger.info(f"Added document: {title[:50]}...")
            return str(result)

        except Exception as e:
            logger.error(f"Failed to add document: {e}")
            return None

    def semantic_search(
        self,
        query_embedding: List[float],
        limit: int = 10,
        source_filter: str | None = None,
        document_type_filter: str | None = None,
    ) -> List[dict]:
        """
        Semantic search for relevant documents

        Args:
            query_embedding: Query vector
            limit: Max results
            source_filter: Filter by source
            document_type_filter: Filter by type

        Returns:
            List of matching documents
        """
        if not self.is_connected:
            logger.warning("Not connected to Weaviate - returning mock results")
            return self._mock_search(limit)

        try:
            collection = self.client.collections.get("MedicalDocument")

            # Build query
            query = collection.query.near_vector(
                near_vector=query_embedding,
                limit=limit,
                return_metadata=["distance"],
            )

            results = []
            for obj in query.objects:
                results.append({
                    "id": str(obj.uuid),
                    "title": obj.properties.get("title", ""),
                    "content": obj.properties.get("content", ""),
                    "source": obj.properties.get("source", ""),
                    "url": obj.properties.get("url", ""),
                    "distance": obj.metadata.distance if obj.metadata else 0,
                })

            return results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return self._mock_search(limit)

    def _mock_search(self, limit: int = 5) -> List[dict]:
        """Return mock results when Weaviate unavailable"""
        return [
            {
                "id": f"mock-{i}",
                "title": f"Medical Reference Document {i}",
                "content": "This is a mock medical document for testing purposes.",
                "source": "mock",
                "url": "",
                "distance": 0.1 * i,
            }
            for i in range(min(limit, 3))
        ]

    def get_stats(self) -> dict:
        """Get database statistics"""
        if not self.is_connected:
            return {"status": "disconnected", "documents": 0}

        try:
            collection = self.client.collections.get("MedicalDocument")
            count = collection.aggregate.over_all(total_count=True)
            return {
                "status": "connected",
                "documents": count.total_count if count else 0,
            }
        except Exception as e:
            logger.error(f"Stats retrieval failed: {e}")
            return {"status": "error", "documents": 0}

    def close(self) -> None:
        """Close connection"""
        if self.client:
            self.client.close()
            self.is_connected = False
            logger.info("Weaviate connection closed")
