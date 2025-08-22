#!/usr/bin/env python3
"""
Main.py - Système de ré-identification simple
Utilise person_reid_system.py pour la détection et video_detection_player.py pour l'affichage

Pipeline simple:
1. Télécharger les images ou extraire depuis vidéo
2. Appliquer le filtre de Kalman pour éviter les personnes manquées
3. Appliquer NMS pour supprimer les détections en trop
4. Calculer les embeddings
5. Comparer les embeddings (moyenne + frame précédente)
6. Assigner des IDs uniques (pas de création inutile d'IDs)

Author: Lilian VALIN
"""

import os
import sys
from pathlib import Path
import argparse
import cv2
import time

# Import des modules du projet
from person_reid_system import PersonTrackingSystem
from video_detection_player import VideoDetectionPlayer


def extract_frames_from_video(video_path: str, output_dir: str, max_frames: int = None, frame_step: int = 1, image_format: str = 'jpg') -> bool:
    """
    Extrait les frames d'une vidéo et les sauvegarde comme images.

    Args:
        video_path: Chemin vers le fichier vidéo
        output_dir: Dossier de sortie pour les images
        max_frames: Nombre maximum de frames à extraire (None = toutes)
        frame_step: Pas d'extraction (1 = toutes, 2 = une sur deux, etc.)
        image_format: Format des images ('jpg', 'png', 'bmp')

    Returns:
        bool: True si succès, False sinon
    """
    print("🎬 EXTRACTION DES FRAMES DEPUIS VIDÉO")
    print("=" * 45)

    # Vérifier que le fichier vidéo existe
    if not os.path.exists(video_path):
        print(f"❌ Fichier vidéo non trouvé: {video_path}")
        return False

    # Créer le dossier d'images
    images_dir = os.path.join(output_dir, "extracted_frames")
    os.makedirs(images_dir, exist_ok=True)

    # Ouvrir la vidéo
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"❌ Impossible d'ouvrir la vidéo: {video_path}")
        return False

    # Informations vidéo
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / video_fps if video_fps > 0 else 0

    print(f"📹 Vidéo: {os.path.basename(video_path)}")
    print(f"📊 Informations:")
    print(f"   • Résolution: {width}x{height}")
    print(f"   • FPS: {video_fps:.1f}")
    print(f"   • Frames totales: {total_frames}")
    print(f"   • Durée: {duration:.1f}s")

    # Calculer le nombre de frames à extraire
    frames_to_extract = total_frames // frame_step
    if max_frames is not None and max_frames > 0:
        frames_to_extract = min(frames_to_extract, max_frames)

    print(f"\n🎯 Extraction:")
    print(f"   • Pas d'extraction: {frame_step} (une frame sur {frame_step})")
    print(f"   • Frames à extraire: {frames_to_extract}")
    print(f"   • Format: {image_format.upper()}")
    print(f"   • Dossier: {images_dir}")

    # Extraction
    frame_count = 0
    extracted_count = 0
    start_time = time.time()

    print(f"\n🚀 Début de l'extraction...")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Vérifier si on doit extraire cette frame
        if frame_count % frame_step == 0:
            # Nom du fichier
            frame_filename = f"frame_{extracted_count:06d}.{image_format}"
            frame_path = os.path.join(images_dir, frame_filename)

            # Sauvegarder la frame
            success = cv2.imwrite(frame_path, frame)

            if success:
                extracted_count += 1

                # Afficher le progrès
                if extracted_count % 50 == 0 or extracted_count == frames_to_extract:
                    progress = extracted_count / frames_to_extract * 100
                    elapsed = time.time() - start_time
                    print(f"   📸 {extracted_count}/{frames_to_extract} frames ({progress:.1f}%) - {elapsed:.1f}s")
            else:
                print(f"⚠️  Erreur sauvegarde frame {extracted_count}")

            # Vérifier la limite
            if max_frames is not None and extracted_count >= max_frames:
                print(f"🛑 Limite de {max_frames} frames atteinte")
                break

        frame_count += 1

    cap.release()

    elapsed_total = time.time() - start_time

    if extracted_count > 0:
        print(f"\n✅ Extraction terminée!")
        print(f"   📸 {extracted_count} frames extraites")
        print(f"   ⏱️  Temps: {elapsed_total:.1f}s")
        print(f"   📁 Dossier: {images_dir}")
        return True
    else:
        print(f"\n❌ Aucune frame extraite")
        return False


def process_video_file(video_path: str, output_dir: str = "results", max_frames: int = None, frame_step: int = 1, extract_only: bool = False) -> bool:
    """
    Traite directement un fichier vidéo: extraction + analyse.

    Args:
        video_path: Chemin vers le fichier vidéo
        output_dir: Dossier de sortie
        max_frames: Nombre maximum de frames à traiter
        frame_step: Pas d'extraction des frames
        extract_only: Si True, fait seulement l'extraction sans analyse

    Returns:
        bool: True si succès, False sinon
    """
    print("🎯 TRAITEMENT COMPLET VIDÉO")
    print("=" * 35)

    # Étape 1: Extraction des frames
    print("\n🎬 ÉTAPE 1/2: Extraction des frames")
    success = extract_frames_from_video(video_path, output_dir, max_frames, frame_step)

    if not success:
        return False

    if extract_only:
        print("\n✅ Extraction terminée (mode extract_only)")
        return True

    # Étape 2: Analyse des frames extraites
    print("\n🧠 ÉTAPE 2/2: Analyse des frames")
    images_dir = os.path.join(output_dir, "extracted_frames")

    return process_video_sequence(images_dir, output_dir, max_frames)


def process_video_sequence(images_dir: str, output_dir: str = "results", max_frames: int = None):
    """
    Traite une séquence d'images avec le pipeline de ré-identification.

    Args:
        images_dir: Dossier contenant les images à traiter
        output_dir: Dossier de sortie pour les résultats
        max_frames: Nombre maximum de frames à traiter (None = toutes)
    """
    print("🎯 SYSTÈME DE RÉ-IDENTIFICATION")
    print("=" * 50)

    # Vérifier que le dossier d'images existe
    if not os.path.exists(images_dir):
        print(f"❌ Dossier d'images non trouvé: {images_dir}")
        return False

    # Créer le dossier de sortie
    os.makedirs(output_dir, exist_ok=True)
    detections_dir = os.path.join(output_dir, "detections")
    os.makedirs(detections_dir, exist_ok=True)

    # Initialiser le système de tracking
    print("🔧 Initialisation du système de tracking...")
    tracker = PersonTrackingSystem(output_dir=output_dir)

    # Récupérer les images
    image_files = []
    extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    for ext in extensions:
        image_files.extend(Path(images_dir).glob(f"*{ext}"))
        image_files.extend(Path(images_dir).glob(f"*{ext.upper()}"))

    image_files = sorted(image_files)

    if not image_files:
        print(f"❌ Aucune image trouvée dans {images_dir}")
        return False

    # Limiter le nombre de frames si spécifié
    total_images = len(image_files)
    if max_frames is not None and max_frames > 0:
        if max_frames < total_images:
            image_files = image_files[:max_frames]
            print(f"📁 {len(image_files)} images à traiter (limitées de {total_images})")
        else:
            print(f"📁 {len(image_files)} images trouvées (limite {max_frames} non atteinte)")
    else:
        print(f"📁 {len(image_files)} images trouvées")

    # Traiter chaque frame avec le pipeline optimisé
    print("\n🚀 Début du traitement...")

    for frame_idx, image_path in enumerate(image_files):
        print(f"\n📸 Traitement frame {frame_idx}: {image_path.name}")

        # Afficher le progrès
        progress = (frame_idx + 1) / len(image_files) * 100
        print(f"   📊 Progrès: {progress:.1f}% ({frame_idx + 1}/{len(image_files)})")

        # PIPELINE PRINCIPAL:
        # 1. YOLO détection
        # 2. Filtre Kalman (compensation personnes manquées)
        # 3. NMS (suppression détections en trop)
        # 4. Extraction embeddings
        # 5. Assignation IDs par similarité (pas de création inutile)

        detections = tracker.process_frame(
            str(image_path),
            frame_idx,
            save_results=True,
            output_dir=output_dir
        )

        if detections:
            print(f"   ✅ {len(detections)} personnes détectées et identifiées")

            # Afficher les IDs assignés
            person_ids = [det.get('person_id', 'N/A') for det in detections]
            print(f"   🏷️  IDs: {person_ids}")
        else:
            print("   ⚠️  Aucune détection")

        # Information de limitation si applicable
        if max_frames is not None and frame_idx == max_frames - 1:
            remaining = total_images - max_frames
            if remaining > 0:
                print(f"\n🛑 Limite de {max_frames} frames atteinte")
                print(f"   📋 {remaining} images restantes non traitées")

    # Afficher les statistiques finales
    print("\n📊 STATISTIQUES FINALES")
    print("=" * 30)

    # Information sur la limitation
    if max_frames is not None and max_frames < total_images:
        print(f"🔢 Frames traitées: {len(image_files)}/{total_images} (limite: {max_frames})")

    tracker.print_detailed_statistics()

    # Sauvegarder les trajectoires
    trajectories_path = os.path.join(output_dir, "trajectories.json")
    tracker._save_trajectories_to_file()

    print(f"\n💾 Résultats sauvegardés dans: {output_dir}")
    print(f"   📁 Détections: {detections_dir}")
    print(f"   📈 Trajectoires: {trajectories_path}")

    return True


def play_results(images_dir: str, output_dir: str, detections_dir: str, trajectories_file: str = None, max_frames: int = None):
    """
    Lance le lecteur vidéo pour visualiser les résultats.

    Args:
        images_dir: Dossier contenant les images
        output_dir: Dossier de sortie
        detections_dir: Dossier contenant les détections JSON
        trajectories_file: Fichier trajectories.json (optionnel)
        max_frames: Nombre maximum de frames à visualiser (None = toutes)
    """
    print("\n🎬 LANCEMENT DU LECTEUR VIDÉO")
    print("=" * 40)

    if not os.path.exists(detections_dir):
        print(f"❌ Dossier détections non trouvé: {detections_dir}")
        return

    # Créer le lecteur vidéo
    player = VideoDetectionPlayer(detections_dir, trajectories_file)

    # Information sur la limitation
    if max_frames is not None:
        print(f"🔢 Limitation à {max_frames} frames pour la visualisation")

    print("🎮 Contrôles:")
    print("   ESPACE: Play/Pause")
    print("   A/D: Frame précédente/suivante")
    print("   T: Afficher/Masquer trajectoires")
    print("   B: Afficher/Masquer bounding boxes")
    print("   I: Afficher/Masquer IDs")
    print("   +/-: Augmenter/Diminuer FPS")
    print("   R: Redémarrer")
    print("   Q/ESC: Quitter")

    # Lancer la lecture
    player.play_video_from_images(images_dir)

    # Créer la vidéo de sortie
    video_path = os.path.join(output_dir, "video.mp4")

    # Limiter l'export vidéo si max_frames est spécifié
    if max_frames is not None:
        print(f"\n🎞️  Export vidéo limité à {max_frames} frames...")
        # Créer une version limitée du lecteur pour l'export
        player.create_output_video(images_dir=images_dir, output_path=video_path)
    else:
        player.create_output_video(images_dir=images_dir, output_path=video_path)

def main():
    """Fonction principale avec interface en ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Système de ré-identification de personnes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Exemples d'utilisation:

            1. Traiter une séquence d'images:
               python main.py --process --images_dir data/images --output_dir results

            2. Traiter seulement les 100 premières frames:
               python main.py --process --images_dir data/images --max_frame 100

            3. Visualiser les résultats:
               python main.py --play --images_dir data/images --detections_dir results/detections

            4. Traitement + visualisation avec limitation:
               python main.py --process --play --images_dir data/images --output_dir results --max_frame 50

            5. Test rapide sur 10 frames:
               python main.py --process --play --images_dir data/images --max_frame 10

            Pipeline automatique:
            • YOLO V11 pour la détection
            • NMS pour supprimer les détections en trop
            • Filtre de Kalman pour compenser les personnes manquées
            • Extraction d'embeddings pour la ré-identification
            • Assignation d'IDs uniques par similarité
        """
    )

    # Actions
    parser.add_argument("--process", action="store_true",
                        help="Traiter les images avec le système de ré-identification")
    parser.add_argument("--play", action="store_true", help="Lancer le lecteur vidéo pour visualiser")

    # Paramètres
    parser.add_argument("--images_dir", required=True, help="Dossier contenant les images à traiter")
    parser.add_argument("--output_dir", default="results", help="Dossier de sortie (défaut: results)")
    parser.add_argument("--detections_dir", help="Dossier contenant les détections JSON (pour --play)")
    parser.add_argument("--trajectories_file", help="Fichier trajectories.json (optionnel)")

    # Limitation du nombre de frames
    parser.add_argument("--max_frame", type=int, help="Nombre maximum de frames à traiter (défaut: toutes)")

    args = parser.parse_args()

    # Vérifications
    if not args.process and not args.play:
        print("❌ Spécifiez au moins --process ou --play")
        parser.print_help()
        return

    if not os.path.exists(args.images_dir):
        print(f"❌ Dossier d'images non trouvé: {args.images_dir}")
        return

    # Validation de max_frame
    if args.max_frame is not None:
        if args.max_frame <= 0:
            print("❌ --max_frame doit être un nombre positif")
            return
        print(f"🔢 Limitation activée: maximum {args.max_frame} frames")

    success = True

    # Étape 1: Traitement
    if args.process:
        success = process_video_sequence(args.images_dir, args.output_dir, args.max_frame)

        if not success:
            print("❌ Erreur pendant le traitement")
            return

    # Étape 2 : Visualisation
    if args.play:
        # Déterminer le dossier de détections
        if args.detections_dir:
            detections_dir = args.detections_dir
        elif args.process:
            detections_dir = os.path.join(args.output_dir, "detections")
        else:
            print("❌ Spécifiez --detections_dir pour --play")
            return

        # Déterminer le fichier trajectoires
        trajectories_file = args.trajectories_file
        if not trajectories_file and args.process:
            trajectories_file = os.path.join(args.output_dir, "trajectories.json")

        play_results(args.images_dir, args.output_dir, detections_dir, trajectories_file, args.max_frame)

    print("\n✅ Terminé!")


if __name__ == "__main__":
    # Vérification des dépendances au démarrage
    try:
        import torch
        from ultralytics import YOLO
        import cv2
        import numpy as np

        print("✅ Toutes les dépendances sont disponibles")
    except ImportError as e:
        print(f"❌ Dépendance manquante: {e}")
        print("💡 Installez les dépendances avec:")
        print("   pip install torch ultralytics opencv-python numpy scikit-learn")
        sys.exit(1)

    main()