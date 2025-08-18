#!/usr/bin/env python3
"""
Script Complet - Workflow avec Menu interactif
Utilise VideoDetectionPlayer pour l'affichage et la génération vidéo
"""

import subprocess
import sys
import os
import importlib.util
import random


# Import du VideoDetectionPlayer
def import_video_player():
    """Import du VideoDetectionPlayer depuis video_detection_player.py"""
    try:
        if os.path.exists('video_detection_player.py'):
            from video_detection_player import VideoDetectionPlayer
            return VideoDetectionPlayer
        else:
            print("❌ video_detection_player.py non trouvé - fonctions basiques utilisées")
            return None
    except Exception as e:
        print(f"⚠️ Erreur import VideoDetectionPlayer: {e}")
        return None


# Fallback functions (simplified versions)
def create_video_fallback(output_dir, images_dir, output_name="output.mp4"):
    """Version fallback simple pour créer une vidéo"""
    import cv2
    import json

    detection_dir = os.path.join(output_dir, "detections")
    video_path = os.path.join(output_dir, output_name)

    if not os.path.exists(detection_dir):
        print(f"❌ Dossier détections non trouvé: {detection_dir}")
        return

    frames = sorted([f for f in os.listdir(images_dir)
                     if f.lower().endswith((".jpg", ".png"))])

    if not frames:
        print("❌ Aucune image trouvée")
        return

    # Initialiser vidéo
    first_img = cv2.imread(os.path.join(images_dir, frames[0]))
    height, width = first_img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, 15.0, (width, height))

    _id_colors = {}

    def get_color(pid):
        if pid not in _id_colors:
            _id_colors[pid] = (random.randint(50, 255),
                               random.randint(50, 255),
                               random.randint(50, 255))
        return _id_colors[pid]

    for idx, frame_name in enumerate(frames):
        frame_path = os.path.join(images_dir, frame_name)
        img = cv2.imread(frame_path)

        json_path = os.path.join(detection_dir, f"frame_{idx:06d}.json")
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                data = json.load(f)

            for det in data.get("detections", []):
                pid = det.get("person_id", "?")
                x1, y1, x2, y2 = map(int, det["boxes_xyxy"])
                conf = det.get("confidence", 0)

                color = get_color(pid)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, f"ID {pid} ({conf:.2f})", (x1, max(y1 - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        out.write(img)

    out.release()
    print(f"✅ Vidéo générée: {video_path}")


def display_fallback(output_dir, images_dir):
    """Version fallback simple pour afficher"""
    import cv2
    import json

    detection_dir = os.path.join(output_dir, "detections")

    if not os.path.exists(detection_dir):
        print(f"❌ Dossier détections non trouvé: {detection_dir}")
        return

    frames = sorted([f for f in os.listdir(images_dir)
                     if f.lower().endswith((".jpg", ".png"))])

    if not frames:
        print("❌ Aucune image trouvée")
        return

    _id_colors = {}

    def get_color(pid):
        if pid not in _id_colors:
            _id_colors[pid] = (random.randint(50, 255),
                               random.randint(50, 255),
                               random.randint(50, 255))
        return _id_colors[pid]

    for idx, frame_name in enumerate(frames):
        frame_path = os.path.join(images_dir, frame_name)
        img = cv2.imread(frame_path)

        json_path = os.path.join(detection_dir, f"frame_{idx:06d}.json")
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                data = json.load(f)

            for det in data.get("detections", []):
                pid = det.get("person_id", "?")
                x1, y1, x2, y2 = map(int, det["boxes_xyxy"])
                conf = det.get("confidence", 0)

                color = get_color(pid)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, f"ID {pid} ({conf:.2f})", (x1, max(y1 - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imshow("Résultats", img)
        key = cv2.waitKey(100)  # Plus lent pour fallback
        if key == 27:  # ESC
            break

    cv2.destroyAllWindows()
    print("✅ Affichage terminé")


# Commandes prédéfinies
COMMANDS = {
    "1": {
        "name": "Bottom Right (10 frames)",
        "cmd": [
            sys.executable, "main.py",
            "--images_dir", "/Users/lilianvalin/Documents/Projet/TZ/frame_BOTTOM_RIGHT_short",
            "--output_dir", "results/bottom_right",
            "--max_frames", "10",
            "--verbose"
        ],
        "images_dir": "/Users/lilianvalin/Documents/Projet/TZ/frame_BOTTOM_RIGHT_short",
        "output_dir": "results/bottom_right"
    },
    "2": {
        "name": "Up Left (50 frames)",
        "cmd": [
            sys.executable, "main.py",
            "--images_dir", "/Users/lilianvalin/Documents/Projet/TZ/frame_UP_LEFT_short",
            "--output_dir", "results/up_left",
            "--max_frames", "50"
        ],
        "images_dir": "/Users/lilianvalin/Documents/Projet/TZ/frame_UP_LEFT_short",
        "output_dir": "results/up_left"
    },
    "3": {
        "name": "Bottom Right complet",
        "cmd": [
            sys.executable, "main.py",
            "--images_dir", "/Users/lilianvalin/Documents/Projet/TZ/frame_BOTTOM_RIGHT",
            "--output_dir", "results/bottom_right_full"
        ],
        "images_dir": "/Users/lilianvalin/Documents/Projet/TZ/frame_BOTTOM_RIGHT",
        "output_dir": "results/bottom_right_full"
    },
    "4": {
        "name": "Up Left complet",
        "cmd": [
            sys.executable, "main.py",
            "--images_dir", "/Users/lilianvalin/Documents/Projet/TZ/frame_UP_LEFT",
            "--output_dir", "results/up_left_full"
        ],
        "images_dir": "/Users/lilianvalin/Documents/Projet/TZ/frame_UP_LEFT",
        "output_dir": "results/up_left_full"
    },
    "5": {
        "name": "Test avec 5 frames",
        "cmd": [
            sys.executable, "main.py",
            "--images_dir", "/Users/lilianvalin/Documents/Projet/TZ/frame_UP_LEFT_short",
            "--output_dir", "results/test",
            "--max_frames", "5",
            "--verbose"
        ],
        "images_dir": "/Users/lilianvalin/Documents/Projet/TZ/frame_UP_LEFT_short",
        "output_dir": "results/test"
    }
}


def create_video_advanced(output_dir, images_dir, VideoDetectionPlayer):
    """Utilise VideoDetectionPlayer pour créer la vidéo"""
    detection_dir = os.path.join(output_dir, "detections")
    trajectories_file = os.path.join(output_dir, "trajectories.json")
    output_video = os.path.join(output_dir, "tracking_video.mp4")

    # Vérifier que les dossiers existent
    if not os.path.exists(detection_dir):
        print(f"❌ Dossier détections non trouvé: {detection_dir}")
        return

    if not os.path.exists(images_dir):
        print(f"❌ Dossier images non trouvé: {images_dir}")
        return

    try:
        # Créer le player
        player = VideoDetectionPlayer(
            detections_dir=detection_dir,
            trajectories_file=trajectories_file if os.path.exists(trajectories_file) else None
        )

        # Créer la vidéo
        print(f"🎬 Création vidéo avec VideoDetectionPlayer...")
        player.create_output_video(
            images_dir=images_dir,
            output_path=output_video,
            video_fps=25
        )

    except Exception as e:
        print(f"❌ Erreur création vidéo: {e}")


def display_advanced(output_dir, images_dir, VideoDetectionPlayer):
    """Utilise VideoDetectionPlayer pour afficher"""
    detection_dir = os.path.join(output_dir, "detections")
    trajectories_file = os.path.join(output_dir, "trajectories.json")

    # Vérifier que les dossiers existent
    if not os.path.exists(detection_dir):
        print(f"❌ Dossier détections non trouvé: {detection_dir}")
        return

    if not os.path.exists(images_dir):
        print(f"❌ Dossier images non trouvé: {images_dir}")
        return

    try:
        # Créer le player
        player = VideoDetectionPlayer(
            detections_dir=detection_dir,
            trajectories_file=trajectories_file if os.path.exists(trajectories_file) else None
        )

        print("🎮 Affichage avec VideoDetectionPlayer...")
        print("   Contrôles: ESPACE=Play/Pause, A/D=Frame±, T=Trails, B=Bboxes, I=IDs, Q=Quit")

        # Afficher
        player.play_video_from_images(images_dir)

    except Exception as e:
        print(f"❌ Erreur affichage: {e}")


def display_existing_video(output_dir, VideoDetectionPlayer):
    """Affiche une vidéo existante avec les détections"""
    detection_dir = os.path.join(output_dir, "detections")
    trajectories_file = os.path.join(output_dir, "trajectories.json")

    # Chercher des vidéos existantes
    video_files = []
    for ext in ['.mp4', '.avi', '.mov']:
        video_files.extend([f for f in os.listdir(output_dir) if f.endswith(ext)])

    if not video_files:
        print("❌ Aucune vidéo trouvée dans le dossier résultats")
        return

    if len(video_files) == 1:
        video_path = os.path.join(output_dir, video_files[0])
    else:
        print("📹 Vidéos disponibles:")
        for i, video in enumerate(video_files, 1):
            print(f"  {i}. {video}")

        try:
            choice = int(input("Choisir vidéo: "))
            if 1 <= choice <= len(video_files):
                video_path = os.path.join(output_dir, video_files[choice - 1])
            else:
                print("❌ Choix invalide")
                return
        except ValueError:
            print("❌ Choix invalide")
            return

    try:
        # Créer le player avec détections
        player = VideoDetectionPlayer(
            detections_dir=detection_dir,
            trajectories_file=trajectories_file if os.path.exists(trajectories_file) else None
        )

        print(f"🎬 Lecture vidéo: {os.path.basename(video_path)}")
        print("   Contrôles: ESPACE=Play/Pause, A/D=Frame±, T=Trails, B=Bboxes, I=IDs, Q=Quit")

        # Lire la vidéo
        player.play_video_from_file(video_path)

    except Exception as e:
        print(f"❌ Erreur lecture vidéo: {e}")


def post_menu(output_dir, images_dir):
    """Menu pour actions après le tracking"""
    # Importer VideoDetectionPlayer
    VideoDetectionPlayer = import_video_player()

    while True:
        print(f"\n📽️  Actions post-tracking")
        print("=" * 40)
        print(f"📁 Résultats: {output_dir}")
        print(f"🖼️  Images: {images_dir}")
        print()

        if VideoDetectionPlayer:
            print("1. 🎬 Générer vidéo (VideoDetectionPlayer)")
            print("2. 👁 Afficher résultats interactifs (VideoDetectionPlayer)")
            print("3. 🎯 Générer + Afficher (VideoDetectionPlayer)")
            print("4. 📺 Lire vidéo existante (VideoDetectionPlayer)")
        else:
            print("1. 🎬 Générer vidéo (simple)")
            print("2. 👁️  Afficher résultats (simple)")
            print("3. 🎯 Générer + Afficher (simple)")

        print("8. 📊 Afficher statistiques")
        print("9. 📂 Ouvrir dossier résultats")
        print("0. ↩️  Retour au menu principal")

        choice = input("\nChoix: ").strip()

        if VideoDetectionPlayer:
            if choice == "1":
                create_video_advanced(output_dir, images_dir, VideoDetectionPlayer)
            elif choice == "2":
                display_advanced(output_dir, images_dir, VideoDetectionPlayer)
            elif choice == "3":
                create_video_advanced(output_dir, images_dir, VideoDetectionPlayer)
                display_advanced(output_dir, images_dir, VideoDetectionPlayer)
            elif choice == "4":
                display_existing_video(output_dir, VideoDetectionPlayer)
        else:
            if choice == "1":
                create_video_fallback(output_dir, images_dir)
            elif choice == "2":
                display_fallback(output_dir, images_dir)
            elif choice == "3":
                create_video_fallback(output_dir, images_dir)
                display_fallback(output_dir, images_dir)

        if choice == "8":
            show_statistics(output_dir)
        elif choice == "9":
            open_results_folder(output_dir)
        elif choice == "0":
            break
        else:
            print("❌ Choix invalide")


def show_statistics(output_dir):
    """Affiche les statistiques du tracking"""
    stats_file = os.path.join(output_dir, "statistics.json")
    trajectories_file = os.path.join(output_dir, "trajectories.json")
    detection_dir = os.path.join(output_dir, "detections")

    print(f"\n📊 Statistiques - {output_dir}")
    print("=" * 50)

    # Statistiques générales
    if os.path.exists(stats_file):
        try:
            import json
            with open(stats_file, 'r') as f:
                stats = json.load(f)

            print("📈 Statistiques générales:")
            for key, value in stats.items():
                print(f"   {key}: {value}")
        except Exception as e:
            print(f"⚠️ Erreur lecture statistiques: {e}")

    # Statistiques trajectoires
    if os.path.exists(trajectories_file):
        try:
            import json
            with open(trajectories_file, 'r') as f:
                trajectories = json.load(f)

            print(f"\n🛤️  Trajectoires:")
            print(f"   Personnes suivies: {len(trajectories)}")

            if trajectories:
                total_points = sum(len(traj) for traj in trajectories.values())
                avg_length = total_points / len(trajectories)

                print(f"   Points total: {total_points}")
                print(f"   Longueur moyenne: {avg_length:.1f}")

                # Top 3 trajectoires les plus longues
                sorted_trajs = sorted(trajectories.items(),
                                      key=lambda x: len(x[1]), reverse=True)
                print(f"   Top 3 plus longues:")
                for i, (pid, traj) in enumerate(sorted_trajs[:3]):
                    print(f"     {i + 1}. Personne {pid}: {len(traj)} points")

        except Exception as e:
            print(f"⚠️ Erreur lecture trajectoires: {e}")

    # Statistiques détections
    if os.path.exists(detection_dir):
        detection_files = [f for f in os.listdir(detection_dir) if f.endswith('.json')]
        print(f"\n🎯 Détections:")
        print(f"   Frames traitées: {len(detection_files)}")

        if detection_files:
            # Compter détections moyennes
            total_detections = 0
            try:
                import json
                for file in detection_files[:10]:  # Sample des 10 premiers
                    with open(os.path.join(detection_dir, file), 'r') as f:
                        data = json.load(f)
                        total_detections += len(data.get('detections', []))

                avg_detections = total_detections / min(10, len(detection_files))
                print(f"   Détections moyennes/frame: {avg_detections:.1f}")

            except Exception as e:
                print(f"⚠️ Erreur analyse détections: {e}")


def open_results_folder(output_dir):
    """Ouvre le dossier de résultats dans l'explorateur"""
    import platform
    import subprocess

    if not os.path.exists(output_dir):
        print(f"❌ Dossier non trouvé: {output_dir}")
        return

    try:
        system = platform.system()
        if system == "Darwin":  # macOS
            subprocess.run(["open", output_dir])
        elif system == "Windows":
            subprocess.run(["explorer", output_dir])
        elif system == "Linux":
            subprocess.run(["xdg-open", output_dir])
        else:
            print(f"📂 Dossier: {os.path.abspath(output_dir)}")
    except Exception as e:
        print(f"⚠️ Impossible d'ouvrir le dossier: {e}")
        print(f"📂 Dossier: {os.path.abspath(output_dir)}")


def browse_and_generate_video():
    """Browse results folders and generate video from selected detection data"""
    VideoDetectionPlayer = import_video_player()

    if not VideoDetectionPlayer:
        print("❌ VideoDetectionPlayer requis pour cette fonction")
        return

    # Lister les dossiers de résultats disponibles
    results_folders = []
    if os.path.exists("results"):
        for item in os.listdir("results"):
            item_path = os.path.join("results", item)
            if os.path.isdir(item_path):
                detection_dir = os.path.join(item_path, "detections")
                if os.path.exists(detection_dir):
                    results_folders.append(item_path)

    if not results_folders:
        print("❌ Aucun dossier résultats avec détections trouvé")
        return

    # Sélection du dossier
    print("📁 Dossiers résultats disponibles:")
    for i, folder in enumerate(results_folders, 1):
        detection_count = len([f for f in os.listdir(os.path.join(folder, "detections")) if f.endswith('.json')])
        print(f"  {i}. {os.path.basename(folder)} ({detection_count} frames)")

    try:
        choice = int(input("Choisir dossier: "))
        if not (1 <= choice <= len(results_folders)):
            print("❌ Choix invalide")
            return
        output_dir = results_folders[choice - 1]
    except ValueError:
        print("❌ Choix invalide")
        return

    # Demander le dossier d'images source
    images_dir = input("Chemin vers les images source: ").strip()
    if not os.path.exists(images_dir):
        print("❌ Dossier images non trouvé")
        return

    # Générer la vidéo
    create_video_advanced(output_dir, images_dir, VideoDetectionPlayer)


def display_existing_video_standalone():
    """Affiche une vidéo existante depuis n'importe quel dossier résultats"""
    VideoDetectionPlayer = import_video_player()

    if not VideoDetectionPlayer:
        print("❌ VideoDetectionPlayer requis pour cette fonction")
        return

    # Lister les dossiers de résultats disponibles
    results_folders = []
    if os.path.exists("results"):
        for item in os.listdir("results"):
            item_path = os.path.join("results", item)
            if os.path.isdir(item_path):
                # Vérifier qu'il y a des détections et des vidéos
                detection_dir = os.path.join(item_path, "detections")
                if os.path.exists(detection_dir):
                    video_files = []
                    for ext in ['.mp4', '.avi', '.mov']:
                        video_files.extend([f for f in os.listdir(item_path) if f.endswith(ext)])
                    if video_files:
                        results_folders.append(item_path)

    if not results_folders:
        print("❌ Aucun dossier résultats avec vidéos trouvé")
        return

    # Sélection du dossier
    if len(results_folders) == 1:
        output_dir = results_folders[0]
    else:
        print("📁 Dossiers résultats disponibles:")
        for i, folder in enumerate(results_folders, 1):
            print(f"  {i}. {os.path.basename(folder)}")

        try:
            choice = int(input("Choisir dossier: "))
            if 1 <= choice <= len(results_folders):
                output_dir = results_folders[choice - 1]
            else:
                print("❌ Choix invalide")
                return
        except ValueError:
            print("❌ Choix invalide")
            return

    # Utiliser la fonction existante
    display_existing_video(output_dir, VideoDetectionPlayer)


def menu():
    """Affiche le menu et exécute la commande choisie."""
    VideoDetectionPlayer = import_video_player()

    print("\n🚀 Menu - Workflow Complet de Tracking")
    print("=" * 50)

    if VideoDetectionPlayer:
        print("✅ VideoDetectionPlayer disponible (affichage avancé)")
    else:
        print("⚠️  VideoDetectionPlayer non disponible (affichage simple)")

    print()

    for key, config in COMMANDS.items():
        print(f"{key}. {config['name']}")

    if VideoDetectionPlayer:
        print("6. 🎬 Générer vidéo depuis résultats existants")
        print("7. 📺 Lire vidéo existante")

    print("q. Quitter")

    choice = input("\nChoix: ").strip()
    if choice.lower() == "q":
        return

    if choice == "6" and VideoDetectionPlayer:
        browse_and_generate_video()
        return
    elif choice == "7" and VideoDetectionPlayer:
        display_existing_video_standalone()
        return

    if choice in COMMANDS:
        config = COMMANDS[choice]
        cmd = config["cmd"]
        print(f"\n🎯 Exécution: {config['name']}")
        print(f"📁 Sortie: {config['output_dir']}")
        print(f"🖼️  Images: {config['images_dir']}")
        print()

        # Exécuter la commande
        result = subprocess.run(cmd)

        if result.returncode == 0:
            print("\n✅ Traitement terminé avec succès!")
            # Menu post-exécution
            post_menu(config["output_dir"], config["images_dir"])
        else:
            print(f"\n❌ Erreur lors de l'exécution (code: {result.returncode})")
    else:
        print("❌ Choix invalide")


if __name__ == "__main__":
    try:
        menu()
    except KeyboardInterrupt:
        print("\n⚠️ Interruption par l'utilisateur")
    except Exception as e:
        print(f"\n❌ Erreur: {e}")