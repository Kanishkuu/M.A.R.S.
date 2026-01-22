import time
from vector_store.qdrant_store import QdrantStore
from embeddings.embedder import Embedder


class AssociativeMemory:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.embedder = Embedder()
        self.store = QdrantStore(
            collection_name=f"agent_{agent_id}_memory",
            vector_size=self.embedder.vector_size
        )

    def add(self, text: str, importance: float = 1.0, memory_type="observation"):
        embedding = self.embedder.embed(text)
        payload = {
            "text": text,
            "timestamp": time.time(),
            "importance": importance,
            "type": memory_type
        }
        self.store.add(embedding, payload)
        print(f"[MEMORY] Stored: {text}")

    def retrieve(self, query: str, limit=5):
        query_vector = self.embedder.embed(query)
        results = self.store.search(query_vector, limit=limit)

        memories = []
        now = time.time()

        for r in results:
            payload = r.payload
            recency = 1 / (now - payload["timestamp"] + 1)
            importance = payload["importance"]/10
            similarity = r.score

            final_score = (
                0.5 * similarity +
                0.3 * recency +
                0.2 * importance
            )

            memories.append({
                "text": payload["text"],
                "score": final_score,
                "type": payload["type"]
            })

        memories.sort(key=lambda x: x["score"], reverse=True)
        return memories
