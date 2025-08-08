import json
import os
import cv2
import torch

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from torchvision.ops import nms
from PIL import Image

from sklearn.metrics.pairwise import cosine_distances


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
            "id": i,  # Assign a unique ID for each person
            "boxes_xyxy": boxes_xyxy[i],
            "confidence": confidences[i],
            "embedding": embeddings[i].cpu(),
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
            "id": person["id"],  # Assign a unique ID for each person
            "boxes_xyxy": np.array(person["boxes_xyxy"]),
            "confidence": np.array(person["confidence"]),
            "embedding": np.array(person["embedding"])
        }
        for person in persons
    ]

# ----------------------------------------------------------------------------------------------------------------------
# Display detections from a JSON file
# ----------------------------------------------------------------------------------------------------------------------
def display_detections(image_path, results, results_before_nms=None, title="Detections"):
    # === Chargement de l'image ===
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # === Affichage des détections avant NMS en bleu ===
    if results_before_nms:
        for person in results_before_nms:
            if "confidence" not in person or "boxes_xyxy" not in person:
                continue
            confidence = person["confidence"]
            id = person.get("id", "")
            label = f"person_{id} ({confidence:.2f})"
            x1, y1, x2, y2 = map(int, person["boxes_xyxy"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.rectangle(image, (x1, y1 - 15), (x1 + 100, y1), (0, 0, 0), -1)
            cv2.putText(image, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # === Affichage des détections après NMS en vert ===
    for person in results:
        if "confidence" not in person or "boxes_xyxy" not in person:
            continue
        confidence = person["confidence"]
        id = person.get("id", "")
        label = f"person_{id} ({confidence:.2f})"
        x1, y1, x2, y2 = map(int, person["boxes_xyxy"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(image, (x1, y1 - 15), (x1 + 100, y1), (0, 0, 0), -1)
        cv2.putText(image, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    # === Affichage final ===
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(title)
    plt.show()

# ----------------------------------------------------------------------------------------------------------------------
# Display multiple detections in a grid format
# ----------------------------------------------------------------------------------------------------------------------
def display_detections_grid(image_data_list, title="All Detections", n_rows=3, n_cols=3):
    """
    Affiche les images et leurs détections dans une grille.

    Args:
        image_data_list (list of tuples): [(image_path, results, results_before_nms), ...]
        title (str): Titre principal de la figure.
        n_rows (int): Nombre de lignes de la grille.
        n_cols (int): Nombre de colonnes de la grille.
    """
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten()

    for idx, (image_path, results, results_before_nms) in enumerate(image_data_list):
        if idx >= len(axes):
            break

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Avant NMS (bleu)
        if results_before_nms:
            for person in results_before_nms:
                if "confidence" not in person or "boxes_xyxy" not in person:
                    continue
                confidence = person["confidence"]
                pid = person.get("id", "")
                label = f"person_{pid} ({confidence:.2f})"
                x1, y1, x2, y2 = map(int, person["boxes_xyxy"])
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.rectangle(image, (x1, y1 - 15), (x1 + 100, y1), (0, 0, 0), -1)
                cv2.putText(image, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Après NMS (vert)
        for person in results:
            if "confidence" not in person or "boxes_xyxy" not in person:
                continue
            confidence = person["confidence"]
            pid = person.get("id", "")
            label = f"person_{pid} ({confidence:.2f})"
            x1, y1, x2, y2 = map(int, person["boxes_xyxy"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(image, (x1, y1 - 15), (x1 + 100, y1), (0, 0, 0), -1)
            cv2.putText(image, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        axes[idx].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[idx].axis("off")
        axes[idx].set_title(os.path.basename(image_path))

    # Supprime les cases en trop si pas assez d’images
    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------------------------------
# Plot similarity heatmaps between embeddings of persons from different frames
# ----------------------------------------------------------------------------------------------------------------------
def plot_similarity_heatmaps(df, figsize=(16, 8), annotate=False, cmap_main="viridis_r", cmap_overlay="Greys"):
    """
    Affiche des heatmaps de similarité cosinus entre les embeddings de personnes de différentes frames,
    sous forme de sous-graphes dans une même figure.

    Args:
        df (pd.DataFrame): DataFrame contenant les colonnes 'frame_id', 'person_id' et 'embedding'.
        figsize (tuple): Taille totale de la figure matplotlib (largeur, hauteur).
        annotate (bool): Affiche ou non les valeurs dans chaque cellule de la heatmap.
        cmap_main (str): Colormap principale pour la heatmap.
        cmap_overlay (str): Colormap en overlay pour donner du contexte.
    """
    unique_frames = sorted(df["frame_id"].unique())
    frame_pairs = [(unique_frames[i], unique_frames[i + 1]) for i in range(len(unique_frames) - 1)]

    n_rows, n_cols = 3, 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for idx, (frame1, frame2) in enumerate(frame_pairs):
        if idx >= len(axes):
            break  # ne pas dépasser 9 sous-graphiques

        group1 = df[df["frame_id"] == frame1].sort_values(by="person_id")
        group2 = df[df["frame_id"] == frame2].sort_values(by="person_id")

        embeddings1 = np.stack(group1["embedding"].values)
        embeddings2 = np.stack(group2["embedding"].values)

        ids1 = group1["person_id"].values
        ids2 = group2["person_id"].values

        similarity_matrix = 1 - cosine_distances(embeddings1, embeddings2)

        ax = axes[idx]
        sns.heatmap(similarity_matrix,
                    annot=annotate, fmt=".2f",
                    xticklabels=ids2,
                    yticklabels=ids1,
                    cmap=cmap_main,
                    linewidths=0.5, linecolor="gray",
                    ax=ax)

        sns.heatmap(similarity_matrix,
                    annot=annotate, fmt=".2f",
                    xticklabels=ids2,
                    yticklabels=ids1,
                    cmap=cmap_overlay, cbar=False, alpha=0.3,
                    ax=ax)

        ax.set_title(f"{frame1} vs {frame2}")
        ax.set_xlabel(f"ID in {frame2}")
        ax.set_ylabel(f"ID in {frame1}")

    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Heatmap of cosine similarity between Embeddings")
    plt.tight_layout()
    plt.show()

# ----------------------------------------------------------------------------------------------------------------------
# Plot similarity scatter plot for embeddings with outliers
# ----------------------------------------------------------------------------------------------------------------------
def plot_similarity_scatter(df_comparison, threshold=0.8):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_comparison, x="frame_id", y="similarity_to_mean", hue="person_id", s=100)

    # Annoter les points en-dessous d'un seuil
    for i, row in df_comparison.iterrows():
        if row["similarity_to_mean"] < threshold:
            plt.text(row["frame_id"], row["similarity_to_mean"] - 0.02,
                     f"{row['person_id']}", ha='center', fontsize=8, color='red')

    plt.axhline(threshold, ls='--', color='red', label="Confidence threshold")
    plt.title("Similarity of embeddings with their average - Visible outliers")
    plt.ylim(0, 1)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------------------------------
# Compare embeddings from two frames and return a DataFrame with similarity scores
# ----------------------------------------------------------------------------------------------------------------------
def compare_embeddings_to_means(frame_ids, embedding_memory_path=None):
    from collections import defaultdict

    all_embeddings = []

    if embedding_memory_path:
        # Charger les moyennes pré-enregistrées depuis un fichier
        with open(embedding_memory_path, "r") as f:
            identity_memory = json.load(f)
        mean_embeddings = {
            int(person_id): np.array(data["embedding_avg"])
            for person_id, data in identity_memory.items()
        }
    else:
        # Calculer les moyennes à partir des embeddings des frames
        person_embeddings = defaultdict(list)
        for frame_id in frame_ids:
            json_path = f"benchmark/{frame_id}.json"
            embeddings = load_embeddings_from_json(json_path)
            for person in embeddings:
                person_id = person["id"]
                emb = np.array(person["embedding"])
                person_embeddings[person_id].append(emb)
                all_embeddings.append({
                    "frame_id": frame_id,
                    "person_id": person_id,
                    "embedding": emb
                })
        mean_embeddings = {
            person_id: np.mean(emb_list, axis=0)
            for person_id, emb_list in person_embeddings.items()
        }

    if not all_embeddings:
        # Si all_embeddings est encore vide (cas où on charge depuis memory)
        for frame_id in frame_ids:
            json_path = f"benchmark/{frame_id}.json"
            embeddings = load_embeddings_from_json(json_path)
            for person in embeddings:
                person_id = int(person["id"])
                emb = np.array(person["embedding"])
                all_embeddings.append({
                    "frame_id": frame_id,
                    "person_id": person_id,
                    "embedding": emb
                })

    # Comparaison à l'embedding moyen
    comparison_data = []
    for entry in all_embeddings:
        person_id = entry["person_id"]
        embedding = entry["embedding"]
        if person_id in mean_embeddings:
            mean_emb = mean_embeddings[person_id]
            similarity = np.dot(embedding, mean_emb) / (
                np.linalg.norm(embedding) * np.linalg.norm(mean_emb)
            )
        else:
            similarity = None
        comparison_data.append({
            "frame_id": entry["frame_id"],
            "person_id": person_id,
            "similarity_to_mean": similarity
        })

    df = pd.DataFrame(comparison_data).dropna()
    plot_similarity_scatter(df)
    return df


# ----------------------------------------------------------------------------------------------------------------------
# Apply Non-Maximum Suppression (NMS) to filter overlapping detections in a frame
# ----------------------------------------------------------------------------------------------------------------------
def apply_nms_to_results(results, iou_threshold=0.5):
    """
    Applique la Non-Maximum Suppression (NMS) sur une liste de détections.

    Paramètres :
        results (list of dict) : chaque élément doit contenir une clé 'bbox' et 'confidence'.
            bbox : [x1, y1, x2, y2]
            confidence : float
        iou_threshold (float) : seuil IoU pour la suppression

    Retour :
        filtered_results (list of dict) : résultats après suppression des doublons
    """
    if not results:
        return []

    boxes = torch.tensor([det["boxes_xyxy"] for det in results], dtype=torch.float32)
    scores = torch.tensor([float(det["confidence"]) for det in results], dtype=torch.float32)

    keep_indices = nms(boxes, scores, iou_threshold=iou_threshold)
    filtered_results = [results[i] for i in keep_indices]

    return filtered_results