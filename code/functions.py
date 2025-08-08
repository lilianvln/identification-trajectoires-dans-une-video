import json
import os
import cv2
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ----------------------------------------------------------------------------------------------------------------------
# Extract person embeddings from an image using YOLO for detection and TorchReID for embeddings
# ----------------------------------------------------------------------------------------------------------------------
def extract_person_embeddings(image_path, model_yolo, model_reid, transform, device, show=False, conf_threshold=0.3):
    # Step 1: Run YOLO detection
    results = model_yolo(image_path)
    boxes_all = results[0].boxes
    person_boxes = boxes_all[(boxes_all.cls == 0) & (boxes_all.conf > conf_threshold)]

    if len(person_boxes) == 0:
        return []

    # Step 2: Load image
    image_pil = Image.open(image_path).convert("RGB")
    image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

    # Step 3: Process bounding boxes
    boxes_xyxy = [list(map(int, box.tolist())) for box in person_boxes.xyxy]
    confidences = person_boxes.conf.cpu().numpy().tolist()

    # Step 4: Optional visualization
    if show:
        for i, (box, confidence) in enumerate(zip(boxes_xyxy, confidences)):
            x1, y1, x2, y2 = box
            cv2.rectangle(image_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"person_{i} ({confidence:.2f})"
            cv2.putText(image_cv, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        plt.figure(figsize=(10, 6))
        plt.imshow(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.title(f"Person detections in {os.path.basename(image_path)}")
        plt.show()

    # Step 5: Crop and transform each detected person
    crops = []
    for (x1, y1, x2, y2) in boxes_xyxy:
        h_pad, w_pad = int(0.1 * (y2 - y1)), int(0.1 * (x2 - x1))
        x1_p, y1_p = max(x1 - w_pad, 0), max(y1 - h_pad, 0)
        x2_p, y2_p = min(x2 + w_pad, image_pil.width), min(y2 + h_pad, image_pil.height)
        crop = image_pil.crop((x1_p, y1_p, x2_p, y2_p))
        crops.append(transform(crop))

    batch = torch.stack(crops).to(device)

    # Step 6: Extract embeddings
    model_reid.eval()
    with torch.no_grad():
        embeddings = model_reid(batch)
        embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)

    # Step 7: Assemble results
    return [
        {
            "boxes_xyxy": boxes_xyxy[i],
            "confidence": confidences[i],
            "embedding": embeddings[i].cpu()
        }
        for i in range(len(embeddings))
    ]

# ----------------------------------------------------------------------------------------------------------------------
# Save embeddings and associated data to JSON
# ----------------------------------------------------------------------------------------------------------------------
def save_embeddings_to_json(frame_id, updated_results, output_path):
    persons = []
    for person in updated_results:
        box = person.get("boxes_xyxy")
        emb = person.get("embedding")
        conf = person.get("confidence")
        pid = person.get("person_id", person.get("id", None))  # accepte "person_id" ou "id"

        # Conversion embedding en liste si c'est un tensor ou np.ndarray
        if hasattr(emb, "tolist"):
            emb_list = emb.tolist()
        else:
            emb_list = emb

        person_dict = {
            "id": pid,
            "boxes_xyxy": box,
            "embedding": emb_list,
            "confidence": conf
        }
        persons.append(person_dict)

    data = {
        "image": frame_id,
        "persons": persons
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=4)

# ----------------------------------------------------------------------------------------------------------------------
# Load embeddings from a JSON file
# ----------------------------------------------------------------------------------------------------------------------
def load_embeddings_from_json(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    if isinstance(data, dict) and "persons" in data:
        persons = data["persons"]
        image = data.get("image", os.path.basename(file_path))
    elif isinstance(data, list):
        persons = data
        image = os.path.basename(file_path)
    else:
        raise ValueError("Invalid JSON format: expected a dict with 'persons' or a list")

    return [
        {
            "image": image,
            "id": person["id"],
            "embedding": np.array(person["embedding"])
        }
        for person in persons
    ]

# ----------------------------------------------------------------------------------------------------------------------
# Compute cosine similarity between persons in two images
# ----------------------------------------------------------------------------------------------------------------------
def compute_similarities(embeddings_src, embeddings_target):
    similarities = [
        {
            "src_image": src["image"],
            "target_image": tgt["image"],
            "src_id": src["id"],
            "target_id": tgt["id"],
            "similarity": 1 - cosine(src["embedding"], tgt["embedding"])
        }
        for src in embeddings_src
        for tgt in embeddings_target
    ]
    return pd.DataFrame(similarities)

# ----------------------------------------------------------------------------------------------------------------------
# Match person IDs between two images using the Hungarian algorithm
# ----------------------------------------------------------------------------------------------------------------------
def match_ids_between_images(df):
    src_ids = sorted(df["src_id"].unique())
    target_ids = sorted(df["target_id"].unique())
    sim_matrix = np.zeros((len(src_ids), len(target_ids)))

    for _, row in df.iterrows():
        i, j = src_ids.index(row["src_id"]), target_ids.index(row["target_id"])
        sim_matrix[i, j] = row["similarity"]

    cost_matrix = 1.0 - sim_matrix
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    return pd.DataFrame([
        {
            "src_image": df["src_image"].iloc[0],
            "target_image": df["target_image"].iloc[0],
            "src_id": src_ids[i],
            "target_id": target_ids[j],
            "similarity": sim_matrix[i, j]
        }
        for i, j in zip(row_ind, col_ind)
    ])

# ----------------------------------------------------------------------------------------------------------------------
# Display detections from a JSON file
# ----------------------------------------------------------------------------------------------------------------------
def display_detections(frame_id: str):
    # === Chemins ===
    images_folder = "/Volumes/BOUNDED_BOX/Project/frame_UP_LEFT/"
    json_path = f"/Users/lilianvalin/Documents/Projet/TZ/identification-trajectoires-dans-une-video/results/{frame_id}.json"

    # === Lecture du JSON ===
    with open(json_path, "r") as f:
        data = json.load(f)

    image_name = data["image"] + ".jpg"
    image_path = os.path.join(images_folder, image_name)

    # === Chargement de l'image ===
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    for person in data["persons"]:
        obj_id = person["id"]
        confidence = person["confidence"]
        label = f"person_{obj_id} ({confidence:.2f})"

        x1, y1, x2, y2 = map(int, person["boxes_xyxy"])  # Convertir en int

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(f"Person detections in {os.path.basename(image_path)}")
    plt.show()