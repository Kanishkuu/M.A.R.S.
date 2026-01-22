from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

COLLECTION = "arc_world"

def get_client():
    return QdrantClient(host="localhost", port=6333)

def init_collection(client, dim=512):
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION not in collections:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
        )
