from functions import *
from identity_memory import load_identity_memory, save_identity_memory, update_identity_memory, find_closest_identity
import numpy as np
import json
from torch import Tensor
from scipy.spatial.distance import cosine
import torch.nn.functional as F
from torchvision.ops import nms
import torch

def re_identification_auto(start_frame_id, model_yolo, model_torch, datamanager, device, max_frames=None):
    identity_memory = load_identity_memory()
    position_memory = {}  # {id: last_box}
    frame_id = start_frame_id
    frame_count = 0

    prev_frame_persons = []  # liste de dicts : [{'id':..., 'embedding':..., 'image':...}, ...]

    while True:
        print(f"Processing image: {frame_id}")
        image_path = f"/Volumes/BOUNDED_BOX/Project/frame_UP_LEFT/{frame_id}.jpg"

        results = extract_person_embeddings(
            image_path=image_path,
            model_yolo=model_yolo,
            model_reid=model_torch,
            transform=datamanager.transform_tr,
            device=device,
            show=False
        )

        if not results:
            print(f"No person detected in {frame_id}. Skipping.")
            frame_id = increment_frame_id(frame_id)
            frame_count += 1
            if max_frames and frame_count >= max_frames:
                break
            prev_frame_persons = []
            continue

        # Appliquer NMS
        results = non_max_suppression(results, iou_threshold=0.4)

        boxes_xyxy = [r["boxes_xyxy"] for r in results]
        confidences = [r["confidence"] for r in results]
        embeddings = [r["embedding"] for r in results]

        # Supprimer les embeddings similaires dans une même image
        embeddings, boxes_xyxy, confidences = remove_similar_embeddings(embeddings, boxes_xyxy, confidences, threshold=0.1)

        # Attribution d'IDs avec mémoire
        assigned_ids = []
        next_id = max(identity_memory.keys(), default=-1) + 1
        print("Embeddings found:", len(embeddings))
        for idx, emb in enumerate(embeddings):
            matched_id = find_closest_identity(emb, identity_memory, similarity_threshold=0.5)

            if matched_id is not None and matched_id in assigned_ids:
                # Chercher l'ID le plus proche non encore assigné
                similarities = [
                    (id_, 1 - safe_cosine(emb, memory_emb))
                    for id_, memory_emb in identity_memory.items()
                    if id_ not in assigned_ids
                ]
                similarities = sorted(similarities, key=lambda x: -x[1])  # ordre décroissant de similarité
                matched_id = similarities[0][0] if similarities and similarities[0][1] > 0.8 else None

            # Optional: add spatial check if we have previous positions
            if matched_id is not None and matched_id in position_memory:
                prev_box = position_memory[matched_id]
                curr_box = results[idx]["boxes_xyxy"]
                spatial_dist = np.linalg.norm(np.array(curr_box)[:2] - np.array(prev_box)[:2])
                if spatial_dist > 150:  # threshold to adjust
                    matched_id = None  # reject if too far

            if matched_id is not None:
                person_id = matched_id
                print(f"Found existing ID {person_id} for embedding.")
            else:
                person_id = next_id
                next_id += 1
                print(f"Assigning new ID {person_id} to embedding.")

            assigned_ids.append(person_id)
            update_identity_memory(identity_memory, person_id, emb, alpha=0.2)

        # Préparer liste personnes courante pour matching
        current_frame_persons = []
        for pid, emb in zip(assigned_ids, embeddings):
            current_frame_persons.append({
                "id": pid,
                "embedding": emb,
                "image": frame_id
            })

        if not prev_frame_persons:
            # Pas de frame précédente, pas de matching possible
            updated_assigned_ids = assigned_ids
        else:
            # Faire matching entre prev_frame_persons et current_frame_persons
            # compute_similarities attend deux listes d’objets complets
            df_res = compute_similarities(prev_frame_persons, current_frame_persons)
            matched_result = match_ids_between_images(df_res)

            # Créer mapping id ancien -> id nouveau pour la frame courante uniquement
            id_map = {}
            for _, row in matched_result.iterrows():
                if row["target_image"] == frame_id:
                    id_map[row["target_id"]] = row["src_id"]

            # Appliquer mapping aux IDs détectés dans la frame courante
            updated_assigned_ids = []
            for old_id in assigned_ids:
                new_id = id_map.get(old_id, old_id)
                updated_assigned_ids.append(new_id)

        # Mettre à jour la mémoire d'identité avec les IDs harmonisés
        for emb, pid in zip(embeddings, updated_assigned_ids):
            update_identity_memory(identity_memory, pid, emb, alpha=0.2)

        # Update position_memory for each person
        for pid, box in zip(updated_assigned_ids, boxes_xyxy):
            position_memory[pid] = box

        # Sauvegarder les résultats de la frame courante avec IDs mis à jour
        persons = []
        for box, emb, conf, pid in zip(boxes_xyxy, embeddings, confidences, updated_assigned_ids):
            persons.append({
                "id": pid,
                "boxes_xyxy": box,
                "embedding": (
                    emb.cpu().numpy().tolist() if isinstance(emb, Tensor)
                    else emb.tolist() if isinstance(emb, np.ndarray)
                    else emb
                ),
                "confidence": conf
            })

        data = {
            "image": frame_id,
            "persons": persons
        }

        output_file = f"./results/{frame_id}.json"
        with open(output_file, "w") as f:
            json.dump(data, f, indent=4)
        print(f"Saved {output_file} with updated IDs.")

        # Sauvegarder la mémoire globale à chaque frame
        save_identity_memory(identity_memory)

        # Préparer la frame précédente pour la prochaine boucle
        prev_frame_persons = current_frame_persons

        # Passer à la frame suivante
        frame_id = increment_frame_id(frame_id)
        frame_count += 1
        if max_frames and frame_count >= max_frames:
            break


def non_max_suppression(results, iou_threshold=0.5):
    if len(results) == 0:
        return []

    boxes = torch.tensor([r["boxes_xyxy"] for r in results], dtype=torch.float32)
    scores = torch.tensor([r["confidence"] for r in results], dtype=torch.float32)

    keep_indices = nms(boxes, scores, iou_threshold)
    return [results[i] for i in keep_indices]


def remove_similar_embeddings(embeddings, boxes, confidences, threshold):
    keep = []
    for i, emb1 in enumerate(embeddings):
        is_duplicate = False
        for j in keep:
            emb2 = embeddings[j]
            if cosine(emb1, emb2) < threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            keep.append(i)
    return [embeddings[i] for i in keep], [boxes[i] for i in keep], [confidences[i] for i in keep]


def increment_frame_id(frame_id):
    prefix = ''.join(filter(str.isalpha, frame_id))
    number = ''.join(filter(str.isdigit, frame_id))
    next_number = str(int(number) + 1).zfill(len(number))
    return prefix + next_number


def safe_cosine(u, v):
    def to_1d_array(x):
        if isinstance(x, dict) and "embedding_avg" in x:
            x = x["embedding_avg"]
        if isinstance(x, Tensor):
            x = x.detach().cpu().numpy()
        elif isinstance(x, list):
            x = np.array(x)
        return np.asarray(x).squeeze().reshape(-1)

    u = to_1d_array(u)
    v = to_1d_array(v)

    if u.ndim != 1 or v.ndim != 1 or u.shape != v.shape:
        print(f"[warning] safe_cosine: skipping pair with shapes {u.shape}, {v.shape}")
        return 2.0  # distance maximale

    return cosine(u, v)