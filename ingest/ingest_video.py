import os
import uuid
from tqdm import tqdm
from ingest.video_utils import extract_frames
from ingest.embedding_utils import embed_image
from qdrant_vdb.client import get_client, init_collection, COLLECTION
import numpy as np
import cv2
VIDEO = "data/vidhome.mp4"
FRAMES = "data/frames"

def brightness_score(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) / 255.0


def frame_to_xy(frame_name, step=0.5):
    idx = int(frame_name.split("_")[1].split(".")[0])
    return idx * step, 0.0

def clutter_score(frame):
    edges = cv2.Canny(frame, 100, 200)
    return float(edges.mean()) / 255.0

def ingest():
    extract_frames(VIDEO, FRAMES)

    client = get_client()   
    init_collection(client)

    for frame in tqdm(os.listdir(FRAMES)):
        path = os.path.join(FRAMES, frame)

        # Load image ONCE
        img = cv2.imread(path)
        if img is None:
            continue  # safety

        vector = embed_image(path)
        x, y = frame_to_xy(frame)
        point_id = str(uuid.uuid4())

        brightness = brightness_score(img)
        clutter = clutter_score(img)
        
        client.upsert(
            collection_name=COLLECTION,
            points=[{
                "id": point_id,
                "vector": vector.tolist(),
                "payload": {
                    "id": point_id,
                    "frame": frame,
                    "source": "drone",
                    "x": x,
                    "y": y,
                    "visited_by": [],
                    "confidence": 0.5,
                    "brightness": brightness,
                    "clutter": clutter
                    
                }
            }]
        )
        

from qdrant_client import models
from ingest.embedding_utils import embed_text
from qdrant_vdb.client import get_client, COLLECTION   # or qdrant.client if you kept the name

def test_query():
    client = get_client()
    query_vec = embed_text("bed").tolist()

    results = client.search(
        collection_name=COLLECTION,
        query_vector=query_vec,
        limit=15,
        with_payload=True
    )

    print("\n🔍 QUERY RESULTS:")
    for r in results:
        print(r.payload, "score:", round(r.score, 3))

if __name__ == "__main__":
    ingest()
    test_query()
