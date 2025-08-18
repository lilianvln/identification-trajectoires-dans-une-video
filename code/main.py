#!/usr/bin/env python3
"""
Script Principal - Système Intégré de Suivi de Personnes
Version corrigée avec gestion d'imports flexibles

Author: Lilian VALIN
Project: Suivi d'individus dans des vidéos de réunions
Institution: Université de Technologie de Compiègne
Date: Printemps 2025
"""

import argparse
import json
import os
import sys
from pathlib import Path
import logging
from typing import List, Dict, Optional, Any
import cv2
import numpy as np
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# Configuration du logging de base
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)


def check_dependencies():
    """Vérifie que les dépendances essentielles sont installées."""
    required_packages = {
        'torch': 'PyTorch',
        'ultralytics': 'YOLO (Ultralytics)',
        'cv2': 'OpenCV (opencv-python)',
        'numpy': 'NumPy',
        'tqdm': 'tqdm'
    }

    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            logging.info(f"✅ {name} disponible")
        except ImportError:
            missing.append(name)
            logging.error(f"❌ {name} manquant")

    if missing:
        logging.error(f"Packages manquants: {', '.join(missing)}")
        logging.error("Installez avec: pip install torch ultralytics opencv-python numpy tqdm")
        return False

    return True


def import_optional_modules():
    """Import conditionnel des modules optionnels."""
    modules = {}

    # Essayer d'importer les modules de votre projet
    module_files = [
        'models.py',
        'person_reid_system.py',
        'Système_Intégré_de_Suivi_de_Personnes.py'
    ]

    for module_file in module_files:
        module_name = module_file.replace('.py', '').replace('Système_Intégré_de_Suivi_de_Personnes', 'system_integre')
        try:
            if os.path.exists(module_file):
                if 'models' in module_name:
                    from models import load_model_preset, get_available_devices
                    modules['models'] = True
                    logging.info(f"✅ Module {module_name} importé")
                elif 'system_integre' in module_name:
                    # Import du système intégré
                    sys.path.append('.')
                    import importlib.util
                    spec = importlib.util.spec_from_file_location("system_integre", module_file)
                    system_module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(system_module)
                    modules['PersonTrackingSystem'] = system_module.PersonTrackingSystem
                    logging.info(f"✅ PersonTrackingSystem importé depuis {module_file}")
                else:
                    logging.info(f"✅ Module {module_name} trouvé")
            else:
                logging.warning(f"⚠️ Fichier {module_file} non trouvé")
        except Exception as e:
            logging.warning(f"⚠️ Erreur import {module_name}: {e}")

    return modules


class SimplePersonTracker:
    """
    Version simplifiée du tracker utilisant uniquement YOLO et OpenCV.
    Utilisée comme fallback si les modules avancés ne sont pas disponibles.
    """

    def __init__(self, yolo_weights="yolo11x.pt", conf_threshold=0.3, device="cpu"):
        """Initialise le tracker simple."""
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(yolo_weights)
            self.conf_threshold = conf_threshold
            self.device = device
            self.next_id = 1
            self.tracks = {}
            self.identity_memory = {}

            logging.info(f"✅ Tracker simple initialisé avec {yolo_weights}")

        except Exception as e:
            logging.error(f"❌ Erreur initialisation tracker simple: {e}")
            raise

    def detect_persons(self, image_path: str) -> List[Dict]:
        """Détecte les personnes dans une image."""
        try:
            results = self.yolo_model(image_path)

            detections = []
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    # Filtrer uniquement les personnes (classe 0) avec confiance suffisante
                    person_indices = (boxes.cls == 0) & (boxes.conf > self.conf_threshold)

                    if person_indices.any():
                        person_boxes = boxes.xyxy[person_indices]
                        person_confs = boxes.conf[person_indices]

                        for i, (box, conf) in enumerate(zip(person_boxes, person_confs)):
                            x1, y1, x2, y2 = map(float, box)
                            detection = {
                                'id': i,
                                'person_id': self.next_id,
                                'boxes_xyxy': [x1, y1, x2, y2],
                                'confidence': float(conf),
                                'center': [(x1 + x2) / 2, (y1 + y2) / 2],
                                'method': 'yolo_detection',
                                'identification_method': 'simple'
                            }
                            detections.append(detection)
                            self.next_id += 1

            return detections

        except Exception as e:
            logging.error(f"❌ Erreur détection: {e}")
            return []

    def process_frame(self, image_path: str, frame_idx: int, save_results=True, output_dir="results"):
        """Traite une frame."""
        detections = self.detect_persons(image_path)

        if save_results:
            self.save_frame_results(detections, frame_idx, output_dir)

        return detections

    def save_frame_results(self, detections: List[Dict], frame_idx: int, output_dir: str):
        """Sauvegarde les résultats d'une frame."""
        os.makedirs(output_dir, exist_ok=True)

        # Conversion pour JSON
        json_detections = []
        for det in detections:
            json_det = {
                'person_id': int(det['person_id']),
                'boxes_xyxy': [float(x) for x in det['boxes_xyxy']],
                'confidence': float(det['confidence']),
                'identification_method': det.get('identification_method', 'simple'),
                'method': det.get('method', 'detection')
            }
            json_detections.append(json_det)

        output_file = os.path.join(output_dir, f"frame_{frame_idx:06d}.json")
        with open(output_file, 'w') as f:
            json.dump({
                'frame_idx': frame_idx,
                'detections': json_detections
            }, f, indent=2)

    def get_statistics(self):
        """Retourne les statistiques du système."""
        return {
            'next_person_id': self.next_id,
            'tracker_type': 'simple',
            'memory_size': len(self.identity_memory)
        }


def extract_frames_from_video(video_path: str, output_dir: str,
                              max_frames: Optional[int] = None) -> List[str]:
    """Extrait les frames d'une vidéo."""
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Impossible d'ouvrir la vidéo: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    logging.info(f"Vidéo: {total_frames} frames, {fps:.2f} FPS")

    if max_frames:
        total_frames = min(total_frames, max_frames)

    frame_paths = []

    with tqdm(total=total_frames, desc="Extraction frames") as pbar:
        frame_idx = 0
        while frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret:
                break

            frame_filename = f"frame_{frame_idx:06d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)

            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)

            frame_idx += 1
            pbar.update(1)

    cap.release()
    logging.info(f"{len(frame_paths)} frames extraites dans {output_dir}")

    return frame_paths


def get_image_files(images_dir: str) -> List[str]:
    """Récupère la liste des fichiers images triés."""
    if not os.path.exists(images_dir):
        logging.error(f"❌ Répertoire non trouvé: {images_dir}")
        return []

    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

    image_files = []
    for ext in extensions:
        image_files.extend(Path(images_dir).glob(f"*{ext}"))
        image_files.extend(Path(images_dir).glob(f"*{ext.upper()}"))

    # Tri naturel des fichiers
    image_files = sorted([str(p) for p in image_files])

    logging.info(f"Trouvé {len(image_files)} images dans {images_dir}")
    return image_files


def create_trajectories_json(results_dir: str, output_path: str) -> None:
    """Crée un fichier JSON des trajectoires."""
    trajectories = {}

    # Parcourir tous les fichiers de résultats
    json_files = sorted(Path(results_dir).glob("frame_*.json"))

    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                frame_data = json.load(f)

            frame_idx = frame_data.get('frame_idx', 0)

            for detection in frame_data.get('detections', []):
                person_id = str(detection['person_id'])
                boxes = detection['boxes_xyxy']

                # Centre de la bounding box
                center_x = (boxes[0] + boxes[2]) / 2
                center_y = (boxes[1] + boxes[3]) / 2

                if person_id not in trajectories:
                    trajectories[person_id] = []

                trajectories[person_id].append({
                    'frame': frame_idx,
                    'x': center_x,
                    'y': center_y,
                    'bbox': boxes,
                    'confidence': detection.get('confidence', 0.0)
                })

        except Exception as e:
            logging.warning(f"Erreur lecture {json_file}: {e}")

    # Sauvegarder les trajectoires
    with open(output_path, 'w') as f:
        json.dump(trajectories, f, indent=2)

    logging.info(f"Trajectoires sauvegardées: {output_path}")
    logging.info(f"Nombre de personnes suivies: {len(trajectories)}")


def visualize_detections(image_path: str, detections: List[Dict], output_path: str = None):
    """Visualise les détections sur une image."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            logging.error(f"Impossible de charger l'image: {image_path}")
            return

        # Dessiner les détections
        for det in detections:
            x1, y1, x2, y2 = map(int, det['boxes_xyxy'])
            person_id = det['person_id']
            confidence = det['confidence']

            # Boîte verte
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Label
            label = f"ID:{person_id} ({confidence:.2f})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

            # Background du label
            cv2.rectangle(image, (x1, y1 - label_size[1] - 10),
                          (x1 + label_size[0], y1), (0, 0, 0), -1)

            # Texte
            cv2.putText(image, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if output_path:
            cv2.imwrite(output_path, image)
            logging.info(f"Visualisation sauvegardée: {output_path}")

    except Exception as e:
        logging.error(f"Erreur visualisation: {e}")


def main():
    """Fonction principale."""
    parser = argparse.ArgumentParser(
        description="Système de suivi de personnes - Version robuste",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Arguments principaux
    parser.add_argument("--images_dir", type=str,
                        help="Répertoire contenant les images à traiter")
    parser.add_argument("--video", type=str,
                        help="Chemin vers une vidéo à traiter")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Répertoire de sortie")

    # Options d'extraction
    parser.add_argument("--extract_frames", action="store_true",
                        help="Extraire les frames de la vidéo")
    parser.add_argument("--max_frames", type=int,
                        help="Nombre maximum de frames à traiter")

    # Options de traitement
    parser.add_argument("--conf_threshold", type=float, default=0.3,
                        help="Seuil de confiance YOLO")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device à utiliser")
    parser.add_argument("--yolo_weights", type=str, default="yolo11x.pt",
                        help="Poids YOLO à utiliser")

    # Options de sortie
    parser.add_argument("--create_video", action="store_true",
                        help="Créer une vidéo de trajectoires")
    parser.add_argument("--save_visualizations", action="store_true",
                        help="Sauvegarder les visualisations")
    parser.add_argument("--verbose", action="store_true",
                        help="Mode verbeux")

    args = parser.parse_args()

    # Configuration des logs
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logging.info("🚀 Démarrage du système de suivi de personnes (version robuste)")

    # Vérification des dépendances
    if not check_dependencies():
        return 1

    # Import des modules optionnels
    modules = import_optional_modules()

    # Création du répertoire de sortie
    os.makedirs(args.output_dir, exist_ok=True)

    # Configuration des logs dans fichier
    log_file = os.path.join(args.output_dir, "person_tracking.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)

    # Gestion des sources d'images
    if args.video:
        if args.extract_frames:
            frames_dir = os.path.join(args.output_dir, "frames")
            images = extract_frames_from_video(args.video, frames_dir, args.max_frames)
        else:
            logging.error("Mode vidéo nécessite --extract_frames")
            return 1
    elif args.images_dir:
        images = get_image_files(args.images_dir)
        if args.max_frames:
            images = images[:args.max_frames]
    else:
        logging.error("Vous devez spécifier --images_dir ou --video")
        return 1

    if not images:
        logging.error("Aucune image trouvée à traiter")
        return 1

    logging.info(f"📁 Traitement de {len(images)} images")

    try:
        # Initialisation du tracker
        if 'PersonTrackingSystem' in modules:
            logging.info("🔧 Utilisation du tracker avancé")
            tracker = modules['PersonTrackingSystem'](
                yolo_weights_path=args.yolo_weights,
                device_str=args.device,
                conf_threshold=args.conf_threshold,
                memory_path=os.path.join(args.output_dir, "identity_memory.json")
            )
        else:
            logging.info("🔧 Utilisation du tracker simple (fallback)")
            tracker = SimplePersonTracker(
                yolo_weights=args.yolo_weights,
                conf_threshold=args.conf_threshold,
                device=args.device
            )

        # Traitement des images
        logging.info("🎯 Démarrage du traitement des images...")

        results_dir = os.path.join(args.output_dir, "detections")
        viz_dir = os.path.join(args.output_dir, "visualizations")

        os.makedirs(results_dir, exist_ok=True)
        if args.save_visualizations:
            os.makedirs(viz_dir, exist_ok=True)

        all_results = []

        with tqdm(enumerate(images), total=len(images), desc="Traitement") as pbar:
            for frame_idx, image_path in pbar:
                pbar.set_description(f"Frame {frame_idx}: {os.path.basename(image_path)}")

                try:
                    results = tracker.process_frame(
                        image_path=image_path,
                        frame_idx=frame_idx,
                        save_results=True,
                        output_dir=results_dir
                    )

                    all_results.append(results)

                    # Visualisation optionnelle
                    if args.save_visualizations and results:
                        viz_path = os.path.join(viz_dir, f"frame_{frame_idx:06d}.jpg")
                        visualize_detections(image_path, results, viz_path)

                except Exception as e:
                    logging.error(f"Erreur traitement frame {frame_idx}: {e}")
                    continue

        # Création du fichier trajectoires
        trajectories_path = os.path.join(args.output_dir, "trajectories.json")
        create_trajectories_json(results_dir, trajectories_path)

        # Statistiques finales
        stats = tracker.get_statistics()
        logging.info("📊 Statistiques finales:")
        for key, value in stats.items():
            logging.info(f"   {key}: {value}")

        # Sauvegarde des statistiques
        stats_path = os.path.join(args.output_dir, "statistics.json")
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        # Création d'une vidéo de trajectoires (optionnel)
        if args.create_video:
            logging.info("🎬 Option --create_video détectée")
            logging.info("Pour créer la vidéo, utilisez le TrajectoryVideoPlayer avec:")
            logging.info(f"   Trajectoires: {trajectories_path}")
            if args.images_dir:
                logging.info(f"   Images: {args.images_dir}")
            else:
                logging.info(f"   Images: {os.path.join(args.output_dir, 'frames')}")

        logging.info("✅ Traitement terminé avec succès!")
        logging.info(f"📁 Résultats dans: {args.output_dir}")

        # Résumé des fichiers créés
        output_files = list(Path(args.output_dir).rglob("*"))
        logging.info(f"📄 {len(output_files)} fichiers créés")

    except KeyboardInterrupt:
        logging.info("⚠️ Interruption par l'utilisateur")
    except Exception as e:
        logging.error(f"❌ Erreur fatale: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())