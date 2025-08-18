#!/usr/bin/env python3
"""
Système d'affichage vidéo avec détections en temps réel
Combine votre TrajectoryVideoPlayer avec les détections YOLO + ReID

Author: Lilian VALIN
Project: TZ - Person tracking in meeting videos
"""

import cv2
import json
import numpy as np
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import time


class VideoDetectionPlayer:
    """
    Lecteur vidéo avec affichage des détections en temps réel.
    Compatible avec les résultats de votre système de tracking.
    """

    def __init__(self, detections_dir: str, trajectories_file: Optional[str] = None):
        """
        Initialise le lecteur vidéo.

        Args:
            detections_dir: Dossier contenant les JSON de détections
            trajectories_file: Fichier trajectoires.json optionnel
        """
        self.detections_dir = detections_dir
        self.trajectories_file = trajectories_file

        # Paramètres d'affichage
        self.show_bboxes = True
        self.show_ids = True
        self.show_trails = True
        self.show_confidence = True
        self.trail_length = 30
        self.fps = 25

        # État du lecteur
        self.current_frame = 0
        self.is_playing = False
        self.frame_delay = int(1000 / self.fps)  # ms

        # Données
        self.detections = {}
        self.trajectories = {}
        self.trails = {}  # Historique des positions

        # Couleurs pour chaque personne
        self.colors = self._generate_colors()

        # Charger les données
        self._load_detections()
        if trajectories_file:
            self._load_trajectories()

    def _generate_colors(self) -> Dict[int, Tuple[int, int, int]]:
        """Génère des couleurs uniques pour chaque personne."""
        colors = {}
        base_colors = [
            (255, 0, 0),  # Rouge
            (0, 255, 0),  # Vert
            (0, 0, 255),  # Bleu
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Jaune
            (128, 0, 128),  # Violet
            (255, 165, 0),  # Orange
            (0, 128, 128),  # Teal
            (128, 128, 0),  # Olive
        ]

        for i in range(20):  # Support jusqu'à 20 personnes
            colors[i] = base_colors[i % len(base_colors)]

        return colors

    def _load_detections(self):
        """Charge les détections depuis les fichiers JSON."""
        print("📁 Chargement des détections...")

        detection_files = sorted(Path(self.detections_dir).glob("frame_*.json"))

        for file_path in detection_files:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)

                frame_idx = data.get('frame_idx', 0)
                self.detections[frame_idx] = data.get('detections', [])

            except Exception as e:
                print(f"⚠️ Erreur lecture {file_path}: {e}")

        print(f"✅ {len(self.detections)} frames de détections chargées")

    def _load_trajectories(self):
        """Charge les trajectoires depuis le fichier JSON."""
        if not os.path.exists(self.trajectories_file):
            print(f"⚠️ Fichier trajectoires non trouvé: {self.trajectories_file}")
            return

        try:
            with open(self.trajectories_file, 'r') as f:
                self.trajectories = json.load(f)
            print(f"✅ Trajectoires chargées pour {len(self.trajectories)} personnes")
        except Exception as e:
            print(f"⚠️ Erreur lecture trajectoires: {e}")

    def _draw_detection(self, frame: np.ndarray, detection: Dict, frame_idx: int):
        """Dessine une détection sur la frame."""
        try:
            # Extraire les informations
            person_id = detection.get('person_id', 0)
            boxes = detection.get('boxes_xyxy', [0, 0, 100, 100])
            confidence = detection.get('confidence', 0.0)
            method = detection.get('method', 'detection')
            id_method = detection.get('identification_method', 'unknown')

            # Coordonnées
            x1, y1, x2, y2 = map(int, boxes)
            center = ((x1 + x2) // 2, (y1 + y2) // 2)

            # Couleur selon la personne
            color = self.colors.get(person_id % len(self.colors), (255, 255, 255))

            # Style de ligne selon la méthode de détection
            line_style = 2 if method == 'detection' else 1
            if method == 'kalman_compensation':
                line_style = 3
                color = tuple(int(c * 0.7) for c in color)  # Plus sombre

            # Dessiner la bounding box
            if self.show_bboxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_style)

            # Labels
            if self.show_ids or self.show_confidence:
                labels = []
                if self.show_ids:
                    labels.append(f"ID:{person_id}")
                if self.show_confidence:
                    labels.append(f"{confidence:.2f}")

                label_text = " ".join(labels)

                # Taille du texte
                font_scale = 0.6
                thickness = 2
                (text_width, text_height), baseline = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )

                # Background du label
                cv2.rectangle(frame,
                              (x1, y1 - text_height - baseline - 5),
                              (x1 + text_width + 5, y1),
                              color, -1)

                # Texte
                cv2.putText(frame, label_text, (x1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

                # Méthode d'identification (petit texte)
                if id_method != 'unknown':
                    method_color = {
                        'memory': (0, 255, 0),
                        'previous_frame': (0, 255, 255),
                        'new': (0, 0, 255)
                    }.get(id_method, (128, 128, 128))

                    cv2.putText(frame, id_method, (x1, y2 + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, method_color, 1)

            # Ajouter au trail
            if self.show_trails:
                if person_id not in self.trails:
                    self.trails[person_id] = []

                self.trails[person_id].append((center, frame_idx))

                # Limiter la longueur du trail
                if len(self.trails[person_id]) > self.trail_length:
                    self.trails[person_id] = self.trails[person_id][-self.trail_length:]

                # Dessiner le trail
                if len(self.trails[person_id]) > 1:
                    points = [point[0] for point in self.trails[person_id]]
                    for i in range(1, len(points)):
                        # Alpha pour faire un fade
                        alpha = i / len(points)
                        trail_color = tuple(int(c * alpha) for c in color)
                        cv2.line(frame, points[i - 1], points[i], trail_color, 2)

        except Exception as e:
            print(f"⚠️ Erreur dessin détection: {e}")

    def _draw_frame_info(self, frame: np.ndarray, frame_idx: int):
        """Dessine les informations de la frame."""
        # Info frame
        info_text = f"Frame: {frame_idx}"
        if frame_idx in self.detections:
            info_text += f" | Personnes: {len(self.detections[frame_idx])}"

        # Status de lecture
        status = "▶️ PLAY" if self.is_playing else "⏸️ PAUSE"
        info_text += f" | {status} | FPS: {self.fps}"

        # Background
        (text_width, text_height), baseline = cv2.getTextSize(
            info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        )
        cv2.rectangle(frame, (10, 10), (text_width + 20, text_height + baseline + 20), (0, 0, 0), -1)

        # Texte
        cv2.putText(frame, info_text, (15, text_height + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Légende des contrôles
        controls = [
            "ESPACE: Play/Pause",
            "A/D: Frame-/+",
            "T: Trails ON/OFF",
            "B: Bboxes ON/OFF",
            "I: IDs ON/OFF",
            "+/-: FPS ±",
            "Q/ESC: Quitter"
        ]

        y_offset = frame.shape[0] - len(controls) * 25 - 10
        for i, control in enumerate(controls):
            cv2.putText(frame, control, (15, y_offset + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    def play_video_from_images(self, images_dir: str, window_name: str = "Person Tracking"):
        """
        Lit la vidéo depuis un dossier d'images avec les détections.

        Args:
            images_dir: Dossier contenant les images
            window_name: Nom de la fenêtre
        """
        # Récupérer les images
        image_files = []
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        for ext in extensions:
            image_files.extend(Path(images_dir).glob(f"*{ext}"))
            image_files.extend(Path(images_dir).glob(f"*{ext.upper()}"))

        image_files = sorted(image_files)

        if not image_files:
            print(f"❌ Aucune image trouvée dans {images_dir}")
            return

        print(f"🎬 Lecture de {len(image_files)} images")
        print("🎮 Utilisez les contrôles affichés dans la vidéo")

        # Créer la fenêtre
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        except AttributeError:
            # Fallback pour anciennes versions OpenCV
            cv2.namedWindow(window_name)

        self.current_frame = 0
        last_time = time.time()

        while True:
            # Charger l'image courante
            if 0 <= self.current_frame < len(image_files):
                image_path = str(image_files[self.current_frame])
                frame = cv2.imread(image_path)

                if frame is None:
                    print(f"⚠️ Impossible de charger {image_path}")
                    self.current_frame += 1
                    continue

                # Dessiner les détections
                if self.current_frame in self.detections:
                    for detection in self.detections[self.current_frame]:
                        self._draw_detection(frame, detection, self.current_frame)

                # Informations de la frame
                self._draw_frame_info(frame, self.current_frame)

                # Afficher
                cv2.imshow(window_name, frame)

            # Gestion du timing
            if self.is_playing:
                current_time = time.time()
                elapsed = current_time - last_time
                if elapsed >= (self.frame_delay / 1000.0):
                    self.current_frame += 1
                    last_time = current_time

                    # Boucle à la fin
                    if self.current_frame >= len(image_files):
                        self.current_frame = 0
                        self.trails.clear()  # Reset trails

            # Gestion des événements clavier
            key = cv2.waitKey(1) & 0xFF

            if key == ord(' '):  # ESPACE: Play/Pause
                self.is_playing = not self.is_playing
                last_time = time.time()

            elif key == ord('a') or key == ord('A'):  # A: Frame précédente
                self.current_frame = max(0, self.current_frame - 1)
                self.is_playing = False

            elif key == ord('d') or key == ord('D'):  # D: Frame suivante
                self.current_frame = min(len(image_files) - 1, self.current_frame + 1)
                self.is_playing = False

            elif key == ord('t') or key == ord('T'):  # T: Toggle trails
                self.show_trails = not self.show_trails
                if not self.show_trails:
                    self.trails.clear()

            elif key == ord('b') or key == ord('B'):  # B: Toggle bboxes
                self.show_bboxes = not self.show_bboxes

            elif key == ord('i') or key == ord('I'):  # I: Toggle IDs
                self.show_ids = not self.show_ids

            elif key == ord('+') or key == ord('='):  # +: Augmenter FPS
                self.fps = min(60, self.fps + 5)
                self.frame_delay = int(1000 / self.fps)

            elif key == ord('-') or key == ord('_'):  # -: Diminuer FPS
                self.fps = max(1, self.fps - 5)
                self.frame_delay = int(1000 / self.fps)

            elif key == ord('r') or key == ord('R'):  # R: Restart
                self.current_frame = 0
                self.trails.clear()
                self.is_playing = False

            elif key == ord('q') or key == ord('Q') or key == 27:  # Q ou ESC: Quitter
                break

        cv2.destroyAllWindows()
        print("🎬 Lecture terminée")

    def play_video_from_file(self, video_path: str, window_name: str = "Person Tracking"):
        """
        Lit directement une vidéo avec les détections.

        Args:
            video_path: Chemin vers le fichier vidéo
            window_name: Nom de la fenêtre
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"❌ Impossible d'ouvrir la vidéo: {video_path}")
            return

        # Informations vidéo
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"🎬 Vidéo: {total_frames} frames à {video_fps:.1f} FPS")
        print("🎮 Utilisez les contrôles affichés dans la vidéo")

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        self.current_frame = 0
        last_time = time.time()

        while True:
            # Positionner à la frame courante
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
            ret, frame = cap.read()

            if not ret:
                print("⚠️ Fin de vidéo ou erreur de lecture")
                break

            # Dessiner les détections
            if self.current_frame in self.detections:
                for detection in self.detections[self.current_frame]:
                    self._draw_detection(frame, detection, self.current_frame)

            # Informations de la frame
            self._draw_frame_info(frame, self.current_frame)

            # Afficher
            cv2.imshow(window_name, frame)

            # Gestion du timing
            if self.is_playing:
                current_time = time.time()
                elapsed = current_time - last_time
                if elapsed >= (self.frame_delay / 1000.0):
                    self.current_frame += 1
                    last_time = current_time

                    # Boucle à la fin
                    if self.current_frame >= total_frames:
                        self.current_frame = 0
                        self.trails.clear()

            # Gestion des événements (même que pour les images)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(' '):
                self.is_playing = not self.is_playing
                last_time = time.time()
            elif key == ord('a') or key == ord('A'):
                self.current_frame = max(0, self.current_frame - 1)
                self.is_playing = False
            elif key == ord('d') or key == ord('D'):
                self.current_frame = min(total_frames - 1, self.current_frame + 1)
                self.is_playing = False
            elif key == ord('t') or key == ord('T'):
                self.show_trails = not self.show_trails
                if not self.show_trails:
                    self.trails.clear()
            elif key == ord('b') or key == ord('B'):
                self.show_bboxes = not self.show_bboxes
            elif key == ord('i') or key == ord('I'):
                self.show_ids = not self.show_ids
            elif key == ord('+') or key == ord('='):
                self.fps = min(60, self.fps + 5)
                self.frame_delay = int(1000 / self.fps)
            elif key == ord('-') or key == ord('_'):
                self.fps = max(1, self.fps - 5)
                self.frame_delay = int(1000 / self.fps)
            elif key == ord('r') or key == ord('R'):
                self.current_frame = 0
                self.trails.clear()
                self.is_playing = False
            elif key == ord('q') or key == ord('Q') or key == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        print("🎬 Lecture terminée")

    def create_output_video(self, images_dir: str, output_path: str,
                            video_fps: int = 30, video_codec: str = 'mp4v'):
        """
        Crée une vidéo de sortie avec les détections.

        Args:
            images_dir: Dossier d'images source
            output_path: Chemin de la vidéo de sortie
            video_fps: FPS de la vidéo de sortie
            video_codec: Codec vidéo
        """
        # Récupérer les images
        image_files = []
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        for ext in extensions:
            image_files.extend(Path(images_dir).glob(f"*{ext}"))
            image_files.extend(Path(images_dir).glob(f"*{ext.upper()}"))

        image_files = sorted(image_files)

        if not image_files:
            print(f"❌ Aucune image trouvée dans {images_dir}")
            return

        # Lire la première image pour obtenir les dimensions
        first_frame = cv2.imread(str(image_files[0]))
        height, width = first_frame.shape[:2]

        # Créer le writer vidéo
        fourcc = cv2.VideoWriter_fourcc(*video_codec)
        out = cv2.VideoWriter(output_path, fourcc, video_fps, (width, height))

        print(f"🎬 Création vidéo: {len(image_files)} frames → {output_path}")

        # Traiter chaque frame
        for frame_idx, image_path in enumerate(image_files):
            frame = cv2.imread(str(image_path))

            if frame is None:
                continue

            # Dessiner les détections
            if frame_idx in self.detections:
                for detection in self.detections[frame_idx]:
                    self._draw_detection(frame, detection, frame_idx)

            # Informations de la frame
            self._draw_frame_info(frame, frame_idx)

            # Écrire la frame
            out.write(frame)

            # Progress
            if frame_idx % 10 == 0:
                print(f"   Frame {frame_idx}/{len(image_files)}")

        out.release()
        print(f"✅ Vidéo créée: {output_path}")


def main():
    """Fonction principale avec interface en ligne de commande."""
    parser = argparse.ArgumentParser(description="Lecteur vidéo avec détections")

    parser.add_argument("--detections_dir", required=True,
                        help="Dossier contenant les JSON de détections")
    parser.add_argument("--images_dir",
                        help="Dossier contenant les images")
    parser.add_argument("--video",
                        help="Fichier vidéo à lire")
    parser.add_argument("--trajectories",
                        help="Fichier trajectories.json")
    parser.add_argument("--output_video",
                        help="Créer une vidéo de sortie")
    parser.add_argument("--fps", type=int, default=25,
                        help="FPS de lecture")

    args = parser.parse_args()

    # Créer le lecteur
    player = VideoDetectionPlayer(args.detections_dir, args.trajectories)
    player.fps = args.fps

    if args.output_video and args.images_dir:
        # Mode création de vidéo
        player.create_output_video(args.images_dir, args.output_video)
    elif args.images_dir:
        # Mode lecture depuis images
        player.play_video_from_images(args.images_dir)
    elif args.video:
        # Mode lecture depuis vidéo
        player.play_video_from_file(args.video)
    else:
        print("❌ Spécifiez --images_dir ou --video")


if __name__ == "__main__":
    main()