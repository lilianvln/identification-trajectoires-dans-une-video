import json
import torch
import numpy as np
from scipy.spatial.distance import cosine


# ----------------------------------------------------------------------------------------------------------------------
# Identity Memory Management
# ----------------------------------------------------------------------------------------------------------------------
def load_identity_memory(path="identity_memory.json"):
    try:
        with open(path, "r") as f:
            raw_data = json.load(f)
        identity_memory = {}
        for k, v in raw_data.items():
            identity_memory[int(k)] = {
                "embedding_avg": np.array(v["embedding_avg"]),
                "count": v["count"]
            }
        return identity_memory
    except FileNotFoundError:
        print("No identity_memory.json file")
        return {}

# ----------------------------------------------------------------------------------------------------------------------
# Save identity memory to a JSON file
# ----------------------------------------------------------------------------------------------------------------------
def save_identity_memory(identity_memory, path="identity_memory.json"):
    serializable_data = {}
    for id_, v in identity_memory.items():
        serializable_data[str(id_)] = {
            "embedding_avg": v["embedding_avg"].tolist(),
            "count": v["count"]
        }
    with open(path, "w") as f:
        json.dump(serializable_data, f, indent=4)


# ----------------------------------------------------------------------------------------------------------------------
# Function to update the identity memory with a new embedding
# ----------------------------------------------------------------------------------------------------------------------
def update_identity_memory(identity_memory, person_id, new_embedding, alpha=0.2):
    if isinstance(new_embedding, list):
        new_embedding = torch.tensor(new_embedding, dtype=torch.float32)
    elif isinstance(new_embedding, np.ndarray):
        new_embedding = torch.from_numpy(new_embedding).float()
    elif isinstance(new_embedding, torch.Tensor):
        new_embedding = new_embedding.detach().float()
    else:
        raise ValueError("Unsupported embedding type")

    new_embedding = new_embedding.cpu()

    if person_id in identity_memory:
        old_entry = identity_memory[person_id]
        old_embedding = torch.tensor(old_entry["embedding_avg"], dtype=torch.float32)
        count = old_entry["count"] + 1

        fused_embedding = (1 - alpha) * old_embedding + alpha * new_embedding
        identity_memory[person_id] = {
            "embedding_avg": fused_embedding.detach().cpu().numpy(),
            "count": count
        }
    else:
        identity_memory[person_id] = {
            "embedding_avg": new_embedding.detach().cpu().numpy(),
            "count": 1
        }

# ----------------------------------------------------------------------------------------------------------------------
# Function to find the closest identity in memory based on cosine similarity
# ----------------------------------------------------------------------------------------------------------------------
def find_closest_identity(new_embedding, identity_memory, similarity_threshold):
    best_match = None
    best_score = float('inf')

    for id_, record in identity_memory.items():
        memory_embedding = record["embedding_avg"]
        score = cosine(new_embedding, memory_embedding)
        if score < best_score:
            best_score = score
            best_match = id_

    if best_score < (1 - similarity_threshold):  # ex: score < 0.3 ⇔ sim > 0.7
        return best_match
    else:
        return None