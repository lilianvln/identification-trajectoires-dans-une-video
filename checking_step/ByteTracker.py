import cv2
import numpy as np
from pathlib import Path
import json
from ultralytics import YOLO
import supervision as sv
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import pandas as pd


class TrajectoryAnalyzer:
    def __init__(self, model_path: str = "yolov11n.pt"):
        """
        Initialise l'analyseur de trajectoires avec YOLOv11 et ByteTracker

        Args:
            model_path: Chemin vers le modèle YOLOv11
        """
        # Initialisation du modèle YOLO
        self.model = YOLO(model_path)

        # Initialisation du ByteTracker via supervision
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=50,
            minimum_matching_threshold=0.8,
            frame_rate=30,
            minimum_consecutive_frames=3
        )

        # Stockage des trajectoires
        self.trajectories = {}
        self.frame_data = []

    def process_video_frames(self, frames_folder: str, output_folder: str = "results"):
        """
        Traite toutes les frames du dossier pour extraire les trajectoires

        Args:
            frames_folder: Dossier contenant les frames
            output_folder: Dossier de sortie pour les résultats
        """
        frames_path = Path(frames_folder)
        output_path = Path(output_folder)
        output_path.mkdir(exist_ok=True)

        # Récupération et tri des frames
        frame_files = sorted(frames_path.glob("*.jpg")) + sorted(frames_path.glob("*.png"))

        print(f"Traitement de {len(frame_files)} frames...")

        for frame_idx, frame_file in enumerate(frame_files):
            print(f"Traitement de {frame_idx} frames...")

            print(f"Frame {frame_idx}/{len(frame_files)}", end="\r")

            # Lecture de l'image
            frame = cv2.imread(str(frame_file))
            if frame is None:
                continue

            # Détection avec YOLOv11 (classe 0 = personne)
            results = self.model(frame, classes=[0], verbose=False)[0]

            # Conversion vers format supervision
            detections = sv.Detections.from_ultralytics(results)

            # Filtrage par confiance
            detections = detections[detections.confidence > 0.3]

            # Mise à jour du tracker
            detections = self.tracker.update_with_detections(detections)

            # Stockage des données
            self._store_frame_data(frame_idx, detections, frame.shape)

            # Sauvegarde de l'image annotée (optionnel) - Désactivé pour éviter les erreurs
            # if frame_idx % 10 == 0:  # Sauver 1 frame sur 10
            #     annotated_frame = self._annotate_frame(frame, detections)
            #     cv2.imwrite(str(output_path / f"annotated_frame_{frame_idx:04d}.jpg"), annotated_frame)

        print(f"\nTraitement terminé. {len(self.trajectories)} trajectoires détectées.")

        # Sauvegarde des trajectoires
        self._save_trajectories(output_path)

    def _store_frame_data(self, frame_idx: int, detections: sv.Detections, frame_shape: tuple):
        """Stocke les données de détection pour chaque frame"""

        if detections.tracker_id is None:
            return

        for i, tracker_id in enumerate(detections.tracker_id):
            if tracker_id is None:
                continue

            # Conversion explicite de l'ID en entier Python
            tracker_id = int(tracker_id)

            # Extraction des coordonnées
            x1, y1, x2, y2 = detections.xyxy[i]
            confidence = detections.confidence[i] if detections.confidence is not None else 1.0

            # Calcul du centre et des dimensions
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1

            # Stockage dans les trajectoires
            if tracker_id not in self.trajectories:
                self.trajectories[tracker_id] = []

            self.trajectories[tracker_id].append({
                'frame': frame_idx,
                'center_x': float(center_x),
                'center_y': float(center_y),
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'width': float(width),
                'height': float(height),
                'confidence': float(confidence)
            })

    def _annotate_frame(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """Annote la frame avec les bounding boxes et IDs"""

        # Annotateurs avec la nouvelle API de supervision
        try:
            # Essai avec la nouvelle API
            bounding_box_annotator = sv.BoxAnnotator()
            label_annotator = sv.LabelAnnotator()
        except AttributeError:
            # Fallback vers l'ancienne API
            try:
                bounding_box_annotator = sv.BoundingBoxAnnotator()
                label_annotator = sv.LabelAnnotator()
            except AttributeError:
                # Version très ancienne, annotation manuelle
                return self._manual_annotate_frame(frame, detections)

        # Création des labels
        labels = []
        if detections.tracker_id is not None:
            for tracker_id in detections.tracker_id:
                labels.append(f"ID: {int(tracker_id)}")  # Conversion explicite

        # Annotation
        annotated_frame = bounding_box_annotator.annotate(frame.copy(), detections)
        if labels:
            annotated_frame = label_annotator.annotate(annotated_frame, detections, labels)

        return annotated_frame

    def _manual_annotate_frame(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """Annotation manuelle avec OpenCV si supervision n'a pas les annotateurs"""

        annotated_frame = frame.copy()

        if detections.tracker_id is None:
            return annotated_frame

        for i, tracker_id in enumerate(detections.tracker_id):
            if tracker_id is None:
                continue

            # Conversion explicite en entier Python
            tracker_id = int(tracker_id)

            # Coordonnées de la bounding box
            x1, y1, x2, y2 = map(int, detections.xyxy[i])

            # Couleur basée sur l'ID
            color = tuple(map(int, np.random.RandomState(tracker_id).randint(0, 255, 3)))

            # Dessiner la bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # Dessiner le label
            label = f"ID: {tracker_id}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

            # Fond du texte
            cv2.rectangle(annotated_frame,
                          (x1, y1 - label_size[1] - 10),
                          (x1 + label_size[0], y1),
                          color, -1)

            # Texte
            cv2.putText(annotated_frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return annotated_frame

    def _save_trajectories(self, output_path: Path):
        """Sauvegarde les trajectoires en JSON et CSV"""

        # Sauvegarde JSON
        with open(output_path / "trajectories.json", 'w') as f:
            json.dump(self.trajectories, f, indent=2)

        # Conversion en DataFrame pour CSV
        trajectory_data = []
        for person_id, trajectory in self.trajectories.items():
            for point in trajectory:
                trajectory_data.append({
                    'person_id': person_id,
                    'frame': point['frame'],
                    'center_x': point['center_x'],
                    'center_y': point['center_y'],
                    'bbox_x1': point['bbox'][0],
                    'bbox_y1': point['bbox'][1],
                    'bbox_x2': point['bbox'][2],
                    'bbox_y2': point['bbox'][3],
                    'width': point['width'],
                    'height': point['height'],
                    'confidence': point['confidence']
                })

        df = pd.DataFrame(trajectory_data)
        df.to_csv(output_path / "trajectories.csv", index=False)

        print(f"Trajectoires sauvegardées dans {output_path}")

    def analyze_trajectories(self, output_path: str = "results"):
        """Analyse les trajectoires et génère des statistiques"""

        output_path = Path(output_path)
        analysis = {}

        for person_id, trajectory in self.trajectories.items():
            if len(trajectory) < 2:  # Besoin d'au moins 2 points
                continue

            # Conversion en arrays numpy pour les calculs
            points = np.array([[p['center_x'], p['center_y']] for p in trajectory])
            frames = np.array([p['frame'] for p in trajectory])

            # Calculs statistiques
            distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
            total_distance = np.sum(distances)

            # Vitesse (pixels par frame)
            frame_diffs = np.diff(frames)
            speeds = distances / np.maximum(frame_diffs, 1)  # Éviter division par 0
            avg_speed = np.mean(speeds)

            # Direction générale
            start_point = points[0]
            end_point = points[-1]
            direction_vector = end_point - start_point
            direction_angle = np.arctan2(direction_vector[1], direction_vector[0]) * 180 / np.pi

            # Zone occupée (bounding box de la trajectoire)
            min_x, min_y = np.min(points, axis=0)
            max_x, max_y = np.max(points, axis=0)
            area_covered = (max_x - min_x) * (max_y - min_y)

            analysis[person_id] = {
                'trajectory_length': len(trajectory),
                'total_distance_pixels': float(total_distance),
                'average_speed_pixels_per_frame': float(avg_speed),
                'direction_angle_degrees': float(direction_angle),
                'area_covered_pixels2': float(area_covered),
                'start_frame': int(frames[0]),
                'end_frame': int(frames[-1]),
                'duration_frames': int(frames[-1] - frames[0] + 1),
                'bounding_box': {
                    'min_x': float(min_x), 'min_y': float(min_y),
                    'max_x': float(max_x), 'max_y': float(max_y)
                }
            }

        # Sauvegarde de l'analyse
        with open(output_path / "trajectory_analysis.json", 'w') as f:
            json.dump(analysis, f, indent=2)

        print(f"Analyse sauvegardée dans {output_path}")
        return analysis

    def visualize_trajectories(self, output_path: str = "results", frame_shape: tuple = (720, 1280)):
        """Génère une visualisation des trajectoires"""

        output_path = Path(output_path)

        plt.figure(figsize=(15, 10))

        # Couleurs pour chaque personne
        colors = plt.cm.tab20(np.linspace(0, 1, len(self.trajectories)))

        for i, (person_id, trajectory) in enumerate(self.trajectories.items()):
            if len(trajectory) < 2:
                continue

            # Extraction des coordonnées
            x_coords = [p['center_x'] for p in trajectory]
            y_coords = [p['center_y'] for p in trajectory]

            # Tracé de la trajectoire
            plt.plot(x_coords, y_coords, color=colors[i], linewidth=2,
                     label=f'Personne {person_id}', alpha=0.7)

            # Point de départ (cercle vert)
            plt.scatter(x_coords[0], y_coords[0], color='green', s=100,
                        marker='o', edgecolor='black', linewidth=2, zorder=5)

            # Point d'arrivée (cercle rouge)
            plt.scatter(x_coords[-1], y_coords[-1], color='red', s=100,
                        marker='s', edgecolor='black', linewidth=2, zorder=5)

        plt.xlim(0, frame_shape[1])
        plt.ylim(frame_shape[0], 0)  # Inverser Y pour correspondre à l'image
        plt.xlabel('X (pixels)')
        plt.ylabel('Y (pixels)')
        plt.title('Trajectoires des personnes détectées')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)

        # Sauvegarde
        plt.tight_layout()
        plt.savefig(output_path / "trajectories_visualization.png", dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Visualisation sauvegardée dans {output_path}")


# Utilisation
if __name__ == "__main__":
    # Initialisation de l'analyseur
    analyzer = TrajectoryAnalyzer("/Users/lilianvalin/Documents/Projet/TZ/identification-trajectoires-dans-une-video/checking_step/yolo11x.pt")

    # Traitement des frames
    frames_folder = "/Users/lilianvalin/Documents/Projet/TZ/frame_UP_LEFT_short/"  # Remplacez par votre dossier
    analyzer.process_video_frames(frames_folder, "results")

    # Analyse des trajectoires
    analysis = analyzer.analyze_trajectories("results")

    # Visualisation
    analyzer.visualize_trajectories("results")

    # Affichage des statistiques
    print("\n=== STATISTIQUES DES TRAJECTOIRES ===")
    for person_id, stats in analysis.items():
        print(f"\nPersonne {person_id}:")
        print(f"  - Durée: {stats['duration_frames']} frames")
        print(f"  - Distance totale: {stats['total_distance_pixels']:.1f} pixels")
        print(f"  - Vitesse moyenne: {stats['average_speed_pixels_per_frame']:.2f} pixels/frame")
        print(f"  - Direction: {stats['direction_angle_degrees']:.1f}°")
        print(f"  - Zone couverte: {stats['area_covered_pixels2']:.0f} pixels²")