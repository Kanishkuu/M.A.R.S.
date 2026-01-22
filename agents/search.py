from ingest.embedding_utils import embed_text
from qdrant_vdb.client import get_client, COLLECTION

def search_memory(query, top_k=5):
    client = get_client()
    vector = embed_text(query)

    hits = client.search(
        collection_name=COLLECTION,
        query_vector=vector.tolist(),
        limit=top_k
    )

    return hits
