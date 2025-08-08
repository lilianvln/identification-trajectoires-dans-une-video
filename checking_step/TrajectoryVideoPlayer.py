import cv2
import json
import numpy as np
from pathlib import Path
import pandas as pd
from collections import defaultdict
import time


class TrajectoryVideoPlayer:
    def __init__(self, trajectories_json: str, trajectories_csv: str = None):
        """
        Initialise le lecteur vidéo avec trajectoires

        Args:
            trajectories_json: Chemin vers le fichier JSON des trajectoires
            trajectories_csv: Chemin vers le fichier CSV (optionnel, pour validation)
        """
        self.trajectories_json = trajectories_json
        self.trajectories_csv = trajectories_csv

        # Chargement des données
        self.trajectories = self.load_trajectories()

        # Données organisées par frame
        self.frame_data = self.organize_by_frame()

        # Configuration de l'affichage
        self.colors = {}
        self.trail_length = 50  # Longueur de la traînée
        self.show_trails = True
        self.show_bboxes = True
        self.show_ids = True

        # État de lecture
        self.current_frame = 0
        self.playing = True
        self.fps = 30

    def load_trajectories(self) -> dict:
        """Charge les trajectoires depuis le fichier JSON"""

        with open(self.trajectories_json, 'r') as f:
            trajectories = json.load(f)

        # Conversion des clés en entiers si elles sont en string
        converted_trajectories = {}
        for key, value in trajectories.items():
            try:
                person_id = int(key)
                converted_trajectories[person_id] = value
            except ValueError:
                converted_trajectories[key] = value

        print(f"Trajectoires chargées: {len(converted_trajectories)} personnes")
        return converted_trajectories

    def organize_by_frame(self) -> dict:
        """Organise les données par numéro de frame"""

        frame_data = defaultdict(list)

        for person_id, trajectory in self.trajectories.items():
            for point in trajectory:
                frame_num = point['frame']
                frame_data[frame_num].append({
                    'person_id': person_id,
                    'center_x': point['center_x'],
                    'center_y': point['center_y'],
                    'bbox': point['bbox'],
                    'confidence': point['confidence']
                })

        return dict(frame_data)

    def get_color_for_person(self, person_id: int) -> tuple:
        """Génère une couleur unique pour chaque personne"""

        if person_id not in self.colors:
            # Génération de couleur basée sur l'ID
            np.random.seed(person_id)
            color = tuple(map(int, np.random.randint(0, 255, 3)))
            self.colors[person_id] = color

        return self.colors[person_id]

    def draw_trajectory_trail(self, frame: np.ndarray, person_id: int, current_frame: int):
        """Dessine la traînée de trajectoire pour une personne"""

        if not self.show_trails:
            return

        trajectory = self.trajectories.get(person_id, [])
        if len(trajectory) < 2:
            return

        # Filtrer les points jusqu'à la frame actuelle
        trail_points = []
        for point in trajectory:
            if point['frame'] <= current_frame:
                trail_points.append((int(point['center_x']), int(point['center_y'])))
            else:
                break

        # Garder seulement les derniers points
        trail_points = trail_points[-self.trail_length:]

        if len(trail_points) < 2:
            return

        color = self.get_color_for_person(person_id)

        # Dessiner les lignes avec transparence progressive
        for i in range(1, len(trail_points)):
            # Alpha décroissant vers le passé
            alpha = i / len(trail_points)
            thickness = max(1, int(3 * alpha))

            # Couleur avec transparence
            trail_color = tuple(int(c * (0.3 + 0.7 * alpha)) for c in color)

            cv2.line(frame, trail_points[i - 1], trail_points[i], trail_color, thickness)

        # Point actuel plus visible
        if trail_points:
            cv2.circle(frame, trail_points[-1], 6, color, -1)
            cv2.circle(frame, trail_points[-1], 6, (255, 255, 255), 2)

    def draw_bounding_box(self, frame: np.ndarray, detection: dict):
        """Dessine la bounding box"""

        if not self.show_bboxes:
            return

        person_id = detection['person_id']
        bbox = detection['bbox']
        color = self.get_color_for_person(person_id)

        x1, y1, x2, y2 = map(int, bbox)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        if self.show_ids:
            # Label avec ID et confiance
            confidence = detection['confidence']
            label = f"ID:{person_id} ({confidence:.2f})"

            # Taille du texte
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

            # Fond du texte
            cv2.rectangle(frame,
                          (x1, y1 - label_size[1] - 10),
                          (x1 + label_size[0], y1),
                          color, -1)

            # Texte
            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def draw_info_panel(self, frame: np.ndarray):
        """Dessine le panneau d'informations"""

        height, width = frame.shape[:2]

        # Panneau semi-transparent
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

        # Informations
        total_frames = max(self.frame_data.keys()) if self.frame_data else 0
        active_persons = len(self.frame_data.get(self.current_frame, []))

        info_text = [
            f"Frame: {self.current_frame}/{total_frames}",
            f"Personnes actives: {active_persons}",
            f"FPS: {self.fps}",
            f"Status: {'Playing' if self.playing else 'Paused'}"
        ]

        for i, text in enumerate(info_text):
            cv2.putText(frame, text, (20, 35 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return frame

    def draw_controls_help(self, frame: np.ndarray):
        """Dessine l'aide des contrôles"""

        height, width = frame.shape[:2]

        # Panneau d'aide en bas à droite
        help_text = [
            "CONTROLES:",
            "ESPACE - Play/Pause",
            "A/D - Frame precedente/suivante",
            "Q - Quitter",
            "T - Trajectoires on/off",
            "B - Bounding boxes on/off",
            "I - IDs on/off",
            "+/- - Ajuster FPS"
        ]

        # Calculer la taille du panneau
        max_width = max(len(text) for text in help_text) * 8
        panel_height = len(help_text) * 20 + 20

        # Position en bas à droite
        start_x = width - max_width - 20
        start_y = height - panel_height - 20

        # Panneau semi-transparent
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (start_x - 10, start_y - 10),
                      (start_x + max_width, start_y + panel_height),
                      (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.8, overlay, 0.2, 0)

        # Texte d'aide
        for i, text in enumerate(help_text):
            color = (0, 255, 255) if i == 0 else (255, 255, 255)
            cv2.putText(frame, text, (start_x, start_y + 15 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        return frame

    def play_video(self, frames_folder: str, window_name: str = "Trajectoires"):
        """Lance la lecture vidéo avec les trajectoires"""

        frames_path = Path(frames_folder)
        frame_files = sorted(frames_path.glob("*.jpg")) + sorted(frames_path.glob("*.png"))

        if not frame_files:
            print(f"Aucune image trouvée dans {frames_folder}")
            return

        print(f"Lecture de {len(frame_files)} frames...")
        print("Contrôles: ESPACE=Play/Pause, A/D=Frame prec/suiv, Q=Quitter, T=Trajectoires, B=Boxes, I=IDs")

        # Création de la fenêtre avec gestion des versions OpenCV
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_RESIZABLE)
        except AttributeError:
            try:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            except AttributeError:
                cv2.namedWindow(window_name)

        frame_delay = 1000 // self.fps  # Délai en millisecondes

        while True:
            # Lecture de la frame actuelle
            if 0 <= self.current_frame < len(frame_files):
                frame = cv2.imread(str(frame_files[self.current_frame]))
                if frame is None:
                    self.current_frame += 1
                    continue
            else:
                print("Fin de la vidéo")
                break

            # Copie pour les modifications
            display_frame = frame.copy()

            # Dessiner les trajectoires pour toutes les personnes
            detections = self.frame_data.get(self.current_frame, [])

            # D'abord les traînées (en arrière-plan)
            for detection in detections:
                self.draw_trajectory_trail(display_frame, detection['person_id'], self.current_frame)

            # Puis les bounding boxes (au premier plan)
            for detection in detections:
                self.draw_bounding_box(display_frame, detection)

            # Panneaux d'information
            display_frame = self.draw_info_panel(display_frame)
            display_frame = self.draw_controls_help(display_frame)

            # Affichage
            cv2.imshow(window_name, display_frame)

            # Gestion des touches
            key = cv2.waitKey(frame_delay if self.playing else 0) & 0xFF

            if key == ord('q') or key == 27:  # Q ou Escape
                break
            elif key == ord(' '):  # Espace - Play/Pause
                self.playing = not self.playing
            elif key == ord('a'):  # A - Frame précédente
                self.current_frame = max(0, self.current_frame - 1)
            elif key == ord('d'):  # D - Frame suivante
                self.current_frame = min(len(frame_files) - 1, self.current_frame + 1)
            elif key == ord('t'):  # T - Toggle trajectoires
                self.show_trails = not self.show_trails
            elif key == ord('b'):  # B - Toggle bounding boxes
                self.show_bboxes = not self.show_bboxes
            elif key == ord('i'):  # I - Toggle IDs
                self.show_ids = not self.show_ids
            elif key == ord('+') or key == ord('='):  # + - Augmenter FPS
                self.fps = min(60, self.fps + 5)
                frame_delay = 1000 // self.fps
            elif key == ord('-'):  # - - Diminuer FPS
                self.fps = max(5, self.fps - 5)
                frame_delay = 1000 // self.fps
            elif key == ord('r'):  # R - Restart
                self.current_frame = 0

            # Avancement automatique si en lecture
            if self.playing:
                self.current_frame += 1
                if self.current_frame >= len(frame_files):
                    self.current_frame = 0  # Boucle infinie

        cv2.destroyAllWindows()

    def create_summary_video(self, frames_folder: str, output_path: str = "trajectory_video.mp4"):
        """Crée une vidéo complète avec toutes les trajectoires"""

        frames_path = Path(frames_folder)
        frame_files = sorted(frames_path.glob("*.jpg")) + sorted(frames_path.glob("*.png"))

        if not frame_files:
            print(f"Aucune image trouvée dans {frames_folder}")
            return

        # Lire la première frame pour obtenir les dimensions
        first_frame = cv2.imread(str(frame_files[0]))
        height, width = first_frame.shape[:2]

        # Configuration du writer vidéo
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, self.fps, (width, height))

        print(f"Création de la vidéo: {output_path}")

        for i, frame_file in enumerate(frame_files):
            print(f"Processing frame {i + 1}/{len(frame_files)}", end="\r")

            frame = cv2.imread(str(frame_file))
            if frame is None:
                continue

            display_frame = frame.copy()

            # Dessiner les trajectoires
            detections = self.frame_data.get(i, [])

            for detection in detections:
                self.draw_trajectory_trail(display_frame, detection['person_id'], i)
                self.draw_bounding_box(display_frame, detection)

            # Ajouter le panneau d'informations
            self.current_frame = i
            display_frame = self.draw_info_panel(display_frame)

            out.write(display_frame)

        out.release()
        print(f"\nVidéo sauvegardée: {output_path}")


# Utilisation
if __name__ == "__main__":
    # Chemins vers vos données
    trajectories_json = "results/trajectories.json"
    trajectories_csv = "results/trajectories.csv"  # Optionnel
    frames_folder = "/Users/lilianvalin/Documents/Projet/TZ/frame_UP_LEFT_short/"  # Dossier avec les frames

    # Initialisation du lecteur
    player = TrajectoryVideoPlayer(trajectories_json, trajectories_csv)

    # Configuration (optionnelle)
    player.trail_length = 30  # Longueur des traînées
    player.fps = 25  # FPS de lecture

    # Lecture interactive
    print("Lecture interactive...")
    player.play_video(frames_folder)

    # Ou création d'une vidéo complète
    print("\nCréation d'une vidéo complète...")
    player.create_summary_video(frames_folder, "trajectory_summary.mp4")