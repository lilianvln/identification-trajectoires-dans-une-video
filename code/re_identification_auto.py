from functions import *
from identity_memory import load_identity_memory, save_identity_memory, update_identity_memory, find_closest_identity
import numpy as np
import json
from torch import Tensor

def re_identification_auto(start_frame_id, model_yolo, model_torch, datamanager, device, max_frames=None):
    identity_memory = load_identity_memory()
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

        # Attribution d'IDs avec mémoire
        assigned_ids = []
        next_id = max(identity_memory.keys(), default=-1) + 1
        print("Embeddings found:", len(embeddings))
        for emb in embeddings:
            matched_id = find_closest_identity(emb, identity_memory, similarity_threshold=0.8)
            print("Matched ID:", matched_id)
            if matched_id is not None:
                person_id = matched_id
                print(f"Found existing ID {person_id} for embedding.")
            else:
                person_id = next_id
                next_id += 1
                print(f"Assigning new ID {person_id} to embedding.")
            assigned_ids.append(person_id)
            update_identity_memory(identity_memory, person_id, emb)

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
            update_identity_memory(identity_memory, pid, emb)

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

    boxes = np.array([r["boxes_xyxy"] for r in results])
    confidences = np.array([r["confidence"] for r in results])

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = confidences.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return [results[i] for i in keep]


def increment_frame_id(frame_id):
    prefix = ''.join(filter(str.isalpha, frame_id))
    number = ''.join(filter(str.isdigit, frame_id))
    next_number = str(int(number) + 1).zfill(len(number))
    return prefix + next_number