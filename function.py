#!/usr/bin/env python3
"""
Person Re-identification System using YOLO v11 and ReID embeddings

This module provides a complete system for person detection, tracking, and re-identification
in video sequences. It combines YOLO v11 for person detection with deep learning embeddings
for person re-identification.

Author: Lilian VALIN
Project: TZ - Person tracking in meeting videos via embeddings and YOLO-based bounding box detection
Institution: Université de Technologie de Compiègne
Date: Spring 2025
"""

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
from filterpy.kalman import KalmanFilter
from sklearn.metrics.pairwise import cosine_distances
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Any


# Global variables for tracking state
detection_history: List[Dict] = []
kalman_filters: Dict[str, KalmanFilter] = {}


class PersonDetectionSystem:
    """
    Main class for person detection and re-identification system.
    
    This class encapsulates all functionality for detecting persons in images,
    extracting embeddings for re-identification, and tracking across frames.
    """
    
    def __init__(self, yolo_model, reid_model, transform, device):
        """
        Initialize the person detection system.
        
        Args:
            yolo_model: YOLO model for person detection
            reid_model: ReID model for embedding extraction
            transform: Image transformation pipeline
            device: PyTorch device (CPU/GPU)
        """
        self.yolo_model = yolo_model
        self.reid_model = reid_model
        self.transform = transform
        self.device = device
        
    def extract_person_embeddings(self, image_path: str, show: bool = False, 
                                conf_threshold: float = 0.3) -> List[Dict]:
        """
        Extract person embeddings from an image using YOLO for detection and ReID model for embeddings.
        
        Args:
            image_path: Path to the input image
            show: Whether to display detection results
            conf_threshold: Minimum confidence score for detections
            
        Returns:
            List of dictionaries containing person detections with embeddings
        """
        # Step 1: Run YOLO detection
        results = self.yolo_model(image_path)
        boxes_all = results[0].boxes
        person_boxes = boxes_all[(boxes_all.cls == 0) & (boxes_all.conf > conf_threshold)]

        if len(person_boxes) == 0:
            return []

        # Step 2: Load and prepare image
        image_pil = Image.open(image_path).convert("RGB")
        image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

        # Step 3: Extract bounding boxes and confidences
        boxes_xyxy = [list(map(int, box.tolist())) for box in person_boxes.xyxy]
        confidences = person_boxes.conf.cpu().numpy().tolist()

        # Step 4: Optional visualization
        if show:
            self._visualize_detections(image_cv, boxes_xyxy, confidences, image_path)

        # Step 5: Crop and transform detected persons with padding
        crops = self._crop_persons(image_pil, boxes_xyxy)

        # Step 6: Extract embeddings in batch
        embeddings = self._extract_embeddings_batch(crops)

        # Step 7: Prepare results
        return [
            {
                "id": i,
                "boxes_xyxy": boxes_xyxy[i],
                "confidence": confidences[i],
                "embedding": embeddings[i].cpu(),
            }
            for i in range(len(embeddings))
        ]
    
    def _visualize_detections(self, image_cv: np.ndarray, boxes_xyxy: List[List[int]], 
                            confidences: List[float], image_path: str) -> None:
        """Visualize detection results on the image."""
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
    
    def _crop_persons(self, image_pil: Image.Image, boxes_xyxy: List[List[int]]) -> List[torch.Tensor]:
        """Crop person regions from image with padding."""
        crops = []
        for (x1, y1, x2, y2) in boxes_xyxy:
            # Add 10% padding around the bounding box
            h_pad = int(0.1 * (y2 - y1))
            w_pad = int(0.1 * (x2 - x1))
            x1_p = max(x1 - w_pad, 0)
            y1_p = max(y1 - h_pad, 0)
            x2_p = min(x2 + w_pad, image_pil.width)
            y2_p = min(y2 + h_pad, image_pil.height)
            
            crop = image_pil.crop((x1_p, y1_p, x2_p, y2_p))
            crops.append(self.transform(crop))
        return crops
    
    def _extract_embeddings_batch(self, crops: List[torch.Tensor]) -> torch.Tensor:
        """Extract embeddings for a batch of person crops."""
        batch = torch.stack(crops).to(self.device)
        self.reid_model.eval()
        with torch.no_grad():
            embeddings = self.reid_model(batch)
            # L2 normalize embeddings for cosine similarity
            embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
        return embeddings


class DataManager:
    """Handles saving and loading of detection and embedding data."""
    
    @staticmethod
    def convert_to_json_serializable(obj: Any) -> Any:
        """
        Convert numpy objects and handle NaN/inf values for JSON serialization.
        
        Args:
            obj: Object to convert
            
        Returns:
            JSON-serializable object
        """
        if obj is None:
            return None
        elif hasattr(obj, "tolist"):
            converted = obj.tolist()
            if isinstance(converted, list):
                return [float(x) if not (np.isnan(x) or np.isinf(x)) else 0.0 for x in converted]
            return converted
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return 0.0 if (np.isnan(obj) or np.isinf(obj)) else float(obj)
        elif isinstance(obj, list):
            return [DataManager.convert_to_json_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: DataManager.convert_to_json_serializable(v) for k, v in obj.items()}
        return obj

    @staticmethod
    def save_embeddings_to_json(frame_id: str, updated_results: List[Dict], output_path: str) -> None:
        """
        Save person embeddings and detection data to JSON file.
        
        Args:
            frame_id: Frame identifier
            updated_results: List of person detection results
            output_path: Output file path
        """
        persons = []
        for i, person in enumerate(updated_results):
            try:
                # Extract and convert data
                box = DataManager.convert_to_json_serializable(person.get("boxes_xyxy"))
                emb = DataManager.convert_to_json_serializable(person.get("embedding"))
                conf = DataManager.convert_to_json_serializable(person.get("confidence"))
                pid = person.get("person_id", person.get("id", None))

                person_dict = {
                    "id": str(pid) if pid is not None else None,
                    "boxes_xyxy": box,
                    "embedding": emb,
                    "confidence": conf
                }
                persons.append(person_dict)
            except Exception as e:
                print(f"Error processing person {i}: {e}")
                continue

        data = {
            "image": frame_id,
            "persons": persons
        }

        try:
            with open(output_path, "w") as f:
                json.dump(data, f, indent=4)
            print(f"JSON file saved with {len(persons)} persons")
        except Exception as e:
            print(f"Error saving JSON: {e}")
            # Save debug version
            with open(output_path + ".debug", "w") as f:
                f.write(str(data))

    @staticmethod
    def load_embeddings_from_json(file_path: str) -> List[Dict]:
        """
        Load embeddings and detection data from JSON file.
        
        Args:
            file_path: Path to JSON file
            
        Returns:
            List of person detection results
        """
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, dict) and "persons" in data:
            persons = data["persons"]
        elif isinstance(data, list):
            persons = data
        else:
            raise ValueError("Invalid JSON format: expected dict with 'persons' or list")

        return [
            {
                "id": person["id"],
                "boxes_xyxy": np.array(person["boxes_xyxy"]),
                "confidence": np.array(person["confidence"]),
                "embedding": np.array(person["embedding"])
            }
            for person in persons
        ]


class Visualizer:
    """Handles all visualization functions for the person detection system."""
    
    @staticmethod
    def display_detections(image_path: str, results: List[Dict], 
                         results_before_nms: Optional[List[Dict]] = None, 
                         title: str = "Detections") -> None:
        """
        Display detection results on an image.
        
        Args:
            image_path: Path to the image
            results: Detection results after NMS
            results_before_nms: Detection results before NMS (optional)
            title: Title for the plot
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Display detections before NMS in blue
        if results_before_nms:
            for person in results_before_nms:
                if "confidence" not in person or "boxes_xyxy" not in person:
                    continue
                confidence = person["confidence"]
                person_id = person.get("id", "")
                label = f"person_{person_id} ({confidence:.2f})"
                x1, y1, x2, y2 = map(int, person["boxes_xyxy"])
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.rectangle(image, (x1, y1 - 15), (x1 + 100, y1), (0, 0, 0), -1)
                cv2.putText(image, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Display detections after NMS in green
        for person in results:
            if "confidence" not in person or "boxes_xyxy" not in person:
                continue
            confidence = person["confidence"]
            person_id = person.get("id", "")
            label = f"person_{person_id} ({confidence:.2f})"
            x1, y1, x2, y2 = map(int, person["boxes_xyxy"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(image, (x1, y1 - 15), (x1 + 100, y1), (0, 0, 0), -1)
            cv2.putText(image, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        plt.figure(figsize=(10, 6))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.title(title)
        plt.show()

    @staticmethod
    def display_detections_grid(image_data_list: List[Tuple], title: str = "All Detections", 
                              n_rows: int = 3, n_cols: int = 3) -> None:
        """
        Display multiple detection results in a grid format.
        
        Args:
            image_data_list: List of tuples (image_path, results, results_before_nms)
            title: Main title for the figure
            n_rows: Number of rows in the grid
            n_cols: Number of columns in the grid
        """
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = axes.flatten()

        for idx, (image_path, results, results_before_nms) in enumerate(image_data_list):
            if idx >= len(axes):
                break

            image = cv2.imread(image_path)
            if image is None:
                raise FileNotFoundError(f"Image not found: {image_path}")

            # Draw before NMS (blue)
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

            # Draw after NMS (green)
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

        # Remove unused subplots
        for j in range(idx + 1, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_similarity_heatmaps(df: pd.DataFrame, figsize: Tuple[int, int] = (16, 8), 
                               annotate: bool = False, cmap_main: str = "viridis_r", 
                               cmap_overlay: str = "Greys") -> None:
        """
        Plot cosine similarity heatmaps between embeddings from different frames.
        
        Args:
            df: DataFrame with 'frame_id', 'person_id', and 'embedding' columns
            figsize: Figure size
            annotate: Whether to annotate heatmap cells
            cmap_main: Main colormap
            cmap_overlay: Overlay colormap
        """
        unique_frames = sorted(df["frame_id"].unique())
        frame_pairs = [(unique_frames[i], unique_frames[i + 1]) for i in range(len(unique_frames) - 1)]

        n_rows, n_cols = 3, 3
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
        axes = axes.flatten()

        for idx, (frame1, frame2) in enumerate(frame_pairs):
            if idx >= len(axes):
                break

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

        # Remove unused subplots
        for j in range(idx + 1, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle("Heatmap of cosine similarity between Embeddings")
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_similarity_scatter(df_comparison: pd.DataFrame, threshold: float = 0.8) -> None:
        """
        Plot similarity scatter plot for embeddings with outlier detection.
        
        Args:
            df_comparison: DataFrame with similarity data
            threshold: Confidence threshold for outlier detection
        """
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df_comparison, x="frame_id", y="similarity_to_mean", hue="person_id", s=100)

        # Annotate points below threshold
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


class EmbeddingAnalyzer:
    """Handles analysis of embedding similarities and comparisons."""
    
    @staticmethod
    def compare_embeddings_to_means(frame_ids: List[str], 
                                  embedding_memory_path: Optional[str] = None) -> pd.DataFrame:
        """
        Compare embeddings from frames to their mean embeddings.
        
        Args:
            frame_ids: List of frame identifiers
            embedding_memory_path: Path to pre-computed mean embeddings
            
        Returns:
            Comparison results DataFrame
        """
        all_embeddings = []

        if embedding_memory_path:
            # Load pre-saved mean embeddings
            with open(embedding_memory_path, "r") as f:
                identity_memory = json.load(f)
            mean_embeddings = {
                int(person_id): np.array(data["embedding_avg"])
                for person_id, data in identity_memory.items()
            }
        else:
            # Calculate means from frame embeddings
            person_embeddings = defaultdict(list)
            for frame_id in frame_ids:
                json_path = f"benchmark/{frame_id}.json"
                embeddings = DataManager.load_embeddings_from_json(json_path)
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
            # Populate all_embeddings if loading from memory
            for frame_id in frame_ids:
                json_path = f"benchmark/{frame_id}.json"
                embeddings = DataManager.load_embeddings_from_json(json_path)
                for person in embeddings:
                    person_id = int(person["id"])
                    emb = np.array(person["embedding"])
                    all_embeddings.append({
                        "frame_id": frame_id,
                        "person_id": person_id,
                        "embedding": emb
                    })

        # Compare to mean embeddings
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
        Visualizer.plot_similarity_scatter(df)
        return df


class NMSProcessor:
    """Handles Non-Maximum Suppression for detection filtering."""
    
    @staticmethod
    def apply_nms_to_results(results: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """
        Apply Non-Maximum Suppression to filter overlapping detections.
        
        Args:
            results: List of detection results with 'boxes_xyxy' and 'confidence'
            iou_threshold: IoU threshold for suppression
            
        Returns:
            Filtered detection results
        """
        if not results:
            return []

        boxes = torch.tensor([det["boxes_xyxy"] for det in results], dtype=torch.float32)
        scores = torch.tensor([float(det["confidence"]) for det in results], dtype=torch.float32)

        keep_indices = nms(boxes, scores, iou_threshold=iou_threshold)
        return [results[i] for i in keep_indices]


class KalmanTracker:
    """Handles Kalman filter-based tracking and compensation."""
    
    @staticmethod
    def setup_kalman_filter() -> KalmanFilter:
        """
        Setup a Kalman filter for object tracking.
        
        Returns:
            Configured Kalman filter
        """
        kf = KalmanFilter(dim_x=4, dim_z=2)
        dt = 1.0
        
        # State transition matrix: [x, y, vx, vy]
        kf.F = np.array([[1, 0, dt, 0], 
                         [0, 1, 0, dt], 
                         [0, 0, 1, 0], 
                         [0, 0, 0, 1]])
        
        # Measurement matrix: only observe position
        kf.H = np.array([[1, 0, 0, 0], 
                         [0, 1, 0, 0]])
        
        # Measurement noise
        kf.R *= 10
        # Process noise
        kf.Q *= 1
        # Initial covariance
        kf.P *= 1000
        
        return kf

    @staticmethod
    def interpolate_detection(det1: Dict, det2: Dict, alpha: float) -> Dict:
        """
        Interpolate between two detections.
        
        Args:
            det1: First detection
            det2: Second detection
            alpha: Interpolation factor [0, 1]
            
        Returns:
            Interpolated detection
        """
        interpolated = {}
        for key in det1:
            if key in ['boxes_xyxy', 'center']:
                if isinstance(det1[key], list):
                    interpolated[key] = [det1[key][i] + alpha * (det2[key][i] - det1[key][i])
                                       for i in range(len(det1[key]))]
                else:
                    interpolated[key] = det1[key] + alpha * (det2[key] - det1[key])
            elif key == 'confidence':
                interpolated[key] = 0.6  # Artificial confidence
            elif key == 'person_id':
                interpolated[key] = det1[key]
            else:
                interpolated[key] = det1[key]

        interpolated['method'] = 'interpolation'
        return interpolated

    @staticmethod
    def apply_kalman_compensation(results: List[Dict], frame_idx: int, max_gap: int = 3) -> List[Dict]:
        """
        Apply Kalman filter compensation to tracking results.
        
        Args:
            results: Current frame detection results
            frame_idx: Current frame index
            max_gap: Maximum gap for compensation
            
        Returns:
            Compensated detection results
        """
        global detection_history, kalman_filters

        # Add current frame to history
        detection_history.append({
            'frame_idx': frame_idx,
            'detections': results.copy()
        })

        # Keep only recent frames
        if len(detection_history) > 10:
            detection_history = detection_history[-10:]

        if len(detection_history) < 2:
            return results

        compensated_results = results.copy()

        # Analyze changes in detection count
        if len(detection_history) >= 2:
            current_count = len(results)
            prev_frame = detection_history[-2]
            prev_count = len(prev_frame['detections'])

            # If we have fewer detections than before
            if current_count < prev_count:
                prev_detections = [det for det in prev_frame['detections'] if isinstance(det, dict)]
                current_centers = []

                # Get current detection centers
                for det in results:
                    if isinstance(det, dict) and 'boxes_xyxy' in det:
                        boxes_xyxy = det['boxes_xyxy']
                        center = [(boxes_xyxy[0] + boxes_xyxy[2])/2, (boxes_xyxy[1] + boxes_xyxy[3])/2]
                        current_centers.append(center)

                # Find unmatched previous detections
                for prev_det in prev_detections:
                    if 'boxes_xyxy' not in prev_det:
                        continue

                    prev_boxes_xyxy = prev_det['boxes_xyxy']
                    prev_center = [(prev_boxes_xyxy[0] + prev_boxes_xyxy[2])/2, 
                                  (prev_boxes_xyxy[1] + prev_boxes_xyxy[3])/2]

                    # Check if this detection has a close match in current frame
                    min_distance = float('inf')
                    for curr_center in current_centers:
                        distance = np.sqrt((prev_center[0] - curr_center[0])**2 +
                                         (prev_center[1] - curr_center[1])**2)
                        min_distance = min(min_distance, distance)

                    # If no close match found (distance > threshold), it's probably missing
                    if len(current_centers) == 0 or min_distance > 100:  # Pixel threshold
                        print(f"Adding compensation for {prev_det.get('person_id', 'unknown')}")
                        
                        person_id = prev_det.get('person_id', 'unknown')

                        # Use Kalman filter if available, otherwise use previous position
                        if person_id in kalman_filters:
                            kf = kalman_filters[person_id]
                            kf.predict()
                            predicted_center = kf.x[:2]
                        else:
                            predicted_center = prev_center

                        # Create compensated bounding box
                        width = prev_boxes_xyxy[2] - prev_boxes_xyxy[0]
                        height = prev_boxes_xyxy[3] - prev_boxes_xyxy[1]

                        compensated_boxes_xyxy = [
                            predicted_center[0] - width/2,
                            predicted_center[1] - height/2,
                            predicted_center[0] + width/2,
                            predicted_center[1] + height/2
                        ]

                        compensated_detection = {
                            'person_id': person_id,
                            'boxes_xyxy': compensated_boxes_xyxy,
                            'center': [float(predicted_center[0]), float(predicted_center[1])],
                            'confidence': 0.6,
                            'method': 'kalman_compensation',
                            'embedding': prev_det.get('embedding', None)
                        }

                        compensated_results.append(compensated_detection)
                        print(f"Compensation added at position {predicted_center}")

        # Update Kalman filters with current detections
        for det in results:
            if isinstance(det, dict) and 'person_id' in det and 'boxes_xyxy' in det:
                person_id = det['person_id']
                boxes_xyxy = det['boxes_xyxy']
                center = [(boxes_xyxy[0] + boxes_xyxy[2])/2, (boxes_xyxy[1] + boxes_xyxy[3])/2]

                if person_id not in kalman_filters:
                    kalman_filters[person_id] = KalmanTracker.setup_kalman_filter()
                    kalman_filters[person_id].x = np.array([center[0], center[1], 0, 0])
                else:
                    kalman_filters[person_id].predict()
                    kalman_filters[person_id].update(np.array(center))

        return compensated_results


# Legacy function wrappers for backward compatibility
def extract_person_embeddings(image_path, model_yolo, model_reid, transform, device, 
                            show=False, conf_threshold=0.3):
    """
    Legacy wrapper function for extracting person embeddings.
    
    Args:
        image_path (str): Path to the input image
        model_yolo: YOLO model for person detection
        model_reid: ReID model for embedding extraction
        transform: Image transformation pipeline
        device: PyTorch device (CPU/GPU)
        show (bool): Whether to display detection results
        conf_threshold (float): Minimum confidence score for detections
        
    Returns:
        list: List of dictionaries containing person detections with embeddings
    """
    system = PersonDetectionSystem(model_yolo, model_reid, transform, device)
    return system.extract_person_embeddings(image_path, show, conf_threshold)


def save_embeddings_to_json(frame_id, updated_results, output_path):
    """Legacy wrapper for saving embeddings to JSON."""
    DataManager.save_embeddings_to_json(frame_id, updated_results, output_path)


def load_embeddings_from_json(file_path):
    """Legacy wrapper for loading embeddings from JSON."""
    return DataManager.load_embeddings_from_json(file_path)


def display_detections(image_path, results, results_before_nms=None, title="Detections"):
    """Legacy wrapper for displaying detections."""
    Visualizer.display_detections(image_path, results, results_before_nms, title)


def display_detections_grid(image_data_list, title="All Detections", n_rows=3, n_cols=3):
    """Legacy wrapper for displaying detection grid."""
    Visualizer.display_detections_grid(image_data_list, title, n_rows, n_cols)


def plot_similarity_heatmaps(df, figsize=(16, 8), annotate=False, 
                           cmap_main="viridis_r", cmap_overlay="Greys"):
    """Legacy wrapper for plotting similarity heatmaps."""
    Visualizer.plot_similarity_heatmaps(df, figsize, annotate, cmap_main, cmap_overlay)


def plot_similarity_scatter(df_comparison, threshold=0.8):
    """Legacy wrapper for plotting similarity scatter."""
    Visualizer.plot_similarity_scatter(df_comparison, threshold)


def compare_embeddings_to_means(frame_ids, embedding_memory_path=None):
    """Legacy wrapper for comparing embeddings to means."""
    return EmbeddingAnalyzer.compare_embeddings_to_means(frame_ids, embedding_memory_path)


def apply_nms_to_results(results, iou_threshold=0.5):
    """Legacy wrapper for applying NMS."""
    return NMSProcessor.apply_nms_to_results(results, iou_threshold)


def setup_kalman_filter():
    """Legacy wrapper for setting up Kalman filter."""
    return KalmanTracker.setup_kalman_filter()


def interpolate_detection(det1, det2, alpha):
    """Legacy wrapper for interpolating detections."""
    return KalmanTracker.interpolate_detection(det1, det2, alpha)


def apply_kalman_compensation(results, frame_idx, max_gap=3):
    """Legacy wrapper for applying Kalman compensation."""
    return KalmanTracker.apply_kalman_compensation(results, frame_idx, max_gap)


# Module information
__version__ = "1.0.0"
__author__ = "Lilian VALIN"
__email__ = "lilian.valin@example.com"
__license__ = "MIT"
__status__ = "Development"