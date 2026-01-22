from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
import uuid


class QdrantStore:
    def __init__(self, collection_name: str, vector_size: int):
        self.client = QdrantClient(host="localhost", port=6333)
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._ensure_collection()

    def _ensure_collection(self):
        collections = self.client.get_collections().collections
        names = [c.name for c in collections]

        if self.collection_name not in names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            )
            print(f"[QDRANT] Created collection: {self.collection_name}")
        else:
            print(f"[QDRANT] Using existing collection: {self.collection_name}")

    def add(self, vector, payload: dict):
        point_id = str(uuid.uuid4())
        self.client.upsert(
            collection_name=self.collection_name,
            points=[{
                "id": point_id,
                "vector": vector,
                "payload": payload
            }]
        )
        return point_id

    # Modern Qdrant API (correct for your version)
    def search(self, vector, limit=5):
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=limit
        ).points
        return results
