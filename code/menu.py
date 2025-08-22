#!/usr/bin/env python3
"""
Menu.py - Interface utilisateur interactive pour le système de ré-identification
Propose différentes options de traitement et visualisation

Author: Lilian VALIN
Project: TZ - Person tracking in meeting videos
"""

import os
import sys
from pathlib import Path
import time
import importlib

# Import des modules du projet
try:
    from main import process_video_sequence, play_results, extract_frames_from_video, process_video_file
    from person_reid_system import PersonTrackingSystem
    from video_detection_player import VideoDetectionPlayer
    from setup import SetupManager
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")
    print("💡 Assurez-vous que tous les fichiers sont dans le même dossier")
    # Continuer quand même pour permettre le setup
    process_video_sequence = None
    play_results = None
    PersonTrackingSystem = None
    VideoDetectionPlayer = None

class PersonReIDMenu:
    """Menu interactif pour le système de ré-identification."""

    def __init__(self):
        self.current_images_dir = None
        self.current_video_file = None
        self.current_output_dir = None
        self.current_detections_dir = None
        self.current_trajectories_file = None

        # Historique des sessions
        self.session_history = []

        # Configuration par défaut
        self.default_fps = 30
        self.default_codec = 'mp4v'
        self.default_max_frames = None
        self.default_frame_step = 1

    def clear_screen(self):
        """Efface l'écran du terminal."""
        os.system('cls' if os.name == 'nt' else 'clear')

    def print_header(self):
        """Affiche l'en-tête du menu."""
        print("🎯" + "=" * 70)
        print("🎯 SYSTÈME DE RÉ-IDENTIFICATION DE PERSONNES - MENU PRINCIPAL")
        print("🎯" + "=" * 70)
        print("📊 Pipeline: YOLO V11 → Kalman → NMS → ReID → Tracking")
        print("🔬 Author: Lilian VALIN | Project: TZ")
        print("=" * 72)

    def print_current_config(self):
        """Affiche la configuration actuelle."""
        print("\n📋 CONFIGURATION ACTUELLE:")
        print("─" * 40)
        print(f"📁 Images:      {self.current_images_dir or '❌ Non défini'}")
        print(f"🎬 Vidéo:       {self.current_video_file or '❌ Non défini'}")
        print(f"📤 Sortie:      {self.current_output_dir or '❌ Non défini'}")
        print(f"🎯 Détections:  {self.current_detections_dir or '❌ Auto'}")
        print(f"📈 Trajectoires: {self.current_trajectories_file or '❌ Auto'}")
        print(f"🎞️  FPS:         {self.default_fps}")
        print(f"🔢 Max frames:  {self.default_max_frames or 'Toutes'}")
        print(f"⏭️  Frame step:  {self.default_frame_step}")

    def main_menu(self):
        """Affiche le menu principal et gère les choix."""
        while True:
            self.clear_screen()
            self.print_header()
            self.print_current_config()

            print("\n🎮 OPTIONS DISPONIBLES:")
            print("─" * 30)
            print("1️⃣  Setup et configuration système")
            print("2️⃣  Configuration des sources")
            print("3️⃣  Traitement images/vidéo")
            print("4️⃣  Visualisation des résultats")
            print("5️⃣  Pipeline complet (traitement + visualisation)")
            print("6️⃣  Export vidéo avec détections")
            print("7️⃣  Analyse et statistiques")
            print("8️⃣  Gestion des sessions")
            print("9️⃣  Configuration avancée")
            print("🔧 D. Diagnostics système")
            print("❓ H. Aide et documentation")
            print("🚪 Q. Quitter")

            print("\n" + "─" * 72)
            choice = input("👉 Votre choix: ").strip().upper()

            if choice == '1':
                self.run_setup()
            elif choice == '2':
                self.configure_sources()
            elif choice == '3':
                self.process_data()
            elif choice == '4':
                self.play_only()
            elif choice == '5':
                self.process_and_play()
            elif choice == '6':
                self.export_video()
            elif choice == '7':
                self.analyze_results()
            elif choice == '8':
                self.session_management()
            elif choice == '9':
                self.advanced_config()
            elif choice == 'D':
                self.system_diagnostics()
            elif choice == 'H':
                self.show_help()
            elif choice == 'Q':
                self.quit_application()
                break
            else:
                self.show_error("Option invalide. Appuyez sur Entrée pour continuer.")

    def run_setup(self):
        """Lance le setup du système."""
        self.clear_screen()
        print("🚀 SETUP ET CONFIGURATION SYSTÈME")
        print("=" * 40)

        print("Cette option va:")
        print("1️⃣  Vérifier Python et la structure du projet")
        print("2️⃣  Installer/vérifier les dépendances")
        print("3️⃣  Vérifier les modèles YOLO")
        print("4️⃣  Créer la configuration par défaut")
        print("5️⃣  Tester le système")

        confirm = input("\n▶️  Lancer le setup? (O/n): ").strip().lower()
        if confirm == 'n':
            return

        try:
            success = SetupManager.setup()

            if success:
                print("\n✅ Setup terminé avec succès!")
                print("💡 Vous pouvez maintenant utiliser toutes les fonctionnalités")

                # Recharger les modules après installation
                try:
                    global process_video_sequence, play_results, PersonTrackingSystem, VideoDetectionPlayer
                    from main import process_video_sequence, play_results, extract_frames_from_video, process_video_file
                    from person_reid_system import PersonTrackingSystem
                    from video_detection_player import VideoDetectionPlayer
                    print("🔄 Modules rechargés avec succès")
                except ImportError as e:
                    print(f"⚠️  Modules non rechargés: {e}")
                    print("💡 Redémarrez le menu pour utiliser toutes les fonctionnalités")
            else:
                print("\n⚠️  Setup terminé avec des problèmes")

        except KeyboardInterrupt:
            print("\n⚠️  Setup interrompu par l'utilisateur")
        except Exception as e:
            print(f"\n❌ Erreur pendant le setup: {e}")

        self.pause_and_continue()

    def configure_sources(self):
        """Configuration des sources de données."""
        self.clear_screen()
        print("📁 CONFIGURATION DES SOURCES")
        print("=" * 35)

        print("\n🎯 Type de source:")
        print("1. Dossier résultats")
        print("2. Dossier d'images")
        print("3. Fichier vidéo")
        print("4. Effacer la configuration")

        choice = input("\n👉 Votre choix (1-4): ").strip()

        if choice == '1':
            self.configure_output_dir()
        elif choice == '2':
            self.configure_images_dir()
        elif choice == '3':
            self.configure_video_file()
        elif choice == '4':
            self.current_output_dir = None
            self.current_images_dir = None
            self.current_video_file = None
            print("✅ Configuration effacée")

        self.pause_and_continue("Configuration mise à jour!")

    def configure_output_dir(self):
        """Configure le dossier de résultats."""
        print("\n📁 Configuration dossier résultats:")
        print("   💡 Le dossier sera créé dans le répertoire courant")

        while True:
            path = input("   📂 Nom du dossier de résultats (défaut: results/video_default): ").strip()

            # Utiliser "results" par défaut si rien n'est saisi
            if not path:
                path = "results/video_default"

            folder_name = "results/" + os.path.basename(path)

            try:
                # Créer le dossier dans le répertoire courant
                os.makedirs(folder_name, exist_ok=True)
                self.current_output_dir = folder_name

                # Afficher le chemin complet pour confirmation
                full_path = os.path.abspath(folder_name)
                print(f"   ✅ Dossier configuré: {folder_name}")
                print(f"   📍 Chemin complet: {full_path}")
                break

            except PermissionError:
                print("   ❌ Permissions insuffisantes pour créer le dossier")
            except OSError as e:
                print(f"   ❌ Erreur création dossier: {e}")

    def configure_images_dir(self):
        """Configure le dossier d'images."""
        print("\n📁 Configuration dossier d'images:")

        while True:
            path = input("   📂 Chemin vers les images: ").strip()
            if not path:
                break
            if os.path.exists(path):
                image_count = self.count_images(path)
                if image_count > 0:
                    self.current_images_dir = path
                    self.current_video_file = None  # Reset vidéo
                    print(f"   ✅ {image_count} images trouvées")
                    break
                else:
                    print("   ⚠️  Aucune image trouvée dans ce dossier")
            else:
                print("   ❌ Dossier inexistant")

    def configure_video_file(self):
        """Configure le fichier vidéo."""
        print("\n🎬 Configuration fichier vidéo:")

        while True:
            path = input("   📹 Chemin vers la vidéo: ").strip()
            if not path:
                break
            if os.path.exists(path):
                # Vérifier que c'est un fichier vidéo
                video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']
                if any(path.lower().endswith(ext) for ext in video_extensions):
                    self.current_video_file = path
                    self.current_images_dir = None  # Reset images
                    print(f"   ✅ Fichier vidéo configuré")
                    break
                else:
                    print("   ⚠️  Extension de fichier non reconnue comme vidéo")
            else:
                print("   ❌ Fichier inexistant")

    def process_data(self):
        """Lance le traitement des données."""
        if not self.check_data_source():
            return

        self.clear_screen()
        print("🚀 TRAITEMENT DES DONNÉES")
        print("=" * 30)

        # Afficher la source
        if self.current_images_dir:
            print(f"📁 Source: Images dans {self.current_images_dir}")
        elif self.current_video_file:
            print(f"🎬 Source: Vidéo {self.current_video_file}")

        print(f"📤 Sortie: {self.current_output_dir}")

        # Options de traitement
        if self.current_video_file:
            extract_frames = input("\n🎞️  Extraire les frames de la vidéo? (O/n): ").strip().lower() != 'n'
            if not extract_frames:
                print("❌ Traitement vidéo nécessite l'extraction de frames")
                self.pause_and_continue()
                return

        confirm = input("\n▶️  Lancer le traitement? (O/n): ").strip().lower()
        if confirm == 'n':
            return

        print("\n🔄 Traitement en cours...")
        start_time = time.time()

        try:
            if self.current_video_file:
                # Traitement vidéo
                success = process_video_file(
                    self.current_video_file,
                    self.current_output_dir,
                    self.default_max_frames,
                    self.default_frame_step,
                    extract_only=False
                )

                if success:
                    # Mettre à jour le dossier d'images pour la visualisation
                    self.current_images_dir = os.path.join(self.current_output_dir, "extracted_frames")
            else:
                # Traitement images
                success = process_video_sequence(
                    self.current_images_dir,
                    self.current_output_dir,
                    self.default_max_frames
                )

            elapsed = time.time() - start_time

            if success:
                print(f"\n✅ Traitement terminé en {elapsed:.1f}s")

                # Mettre à jour les chemins
                self.current_detections_dir = os.path.join(self.current_output_dir, "detections")
                self.current_trajectories_file = os.path.join(self.current_output_dir, "trajectories.json")

                # Ajouter à l'historique
                source = self.current_video_file or self.current_images_dir
                self.add_to_history("process", source, self.current_output_dir, elapsed)

                # Proposer la visualisation
                print("\n🎬 Voulez-vous visualiser les résultats?")
                play_choice = input("   (O/n): ").strip().lower()
                if play_choice != 'n':
                    self.play_results_direct()
            else:
                print("\n❌ Erreur pendant le traitement")

        except Exception as e:
            print(f"\n❌ Erreur: {e}")

        self.pause_and_continue()

    def play_only(self):
        """Lance uniquement la visualisation."""
        self.clear_screen()
        print("🎬 VISUALISATION DES RÉSULTATS")
        print("=" * 35)

        # Vérifier les prérequis
        if not self.current_images_dir:
            print("❌ Dossier d'images non configuré")
            print("💡 Utilisez l'option 2 pour configurer une source")
            self.pause_and_continue()
            return

        # Déterminer le dossier de détections
        if not self.current_detections_dir:
            auto_detections = os.path.join(self.current_output_dir, "detections")
            if os.path.exists(auto_detections):
                self.current_detections_dir = auto_detections
            else:
                print("❌ Dossier de détections non trouvé")
                print("💡 Lancez d'abord le traitement")
                self.pause_and_continue()
                return

        # Déterminer le fichier trajectoires
        if not self.current_trajectories_file:
            auto_trajectories = os.path.join(self.current_output_dir, "trajectories.json")
            if os.path.exists(auto_trajectories):
                self.current_trajectories_file = auto_trajectories

        print(f"📁 Images: {self.current_images_dir}")
        print(f"🎯 Détections: {self.current_detections_dir}")
        print(f"📈 Trajectoires: {self.current_trajectories_file or 'Aucun'}")

        confirm = input("\n▶️  Lancer la visualisation? (O/n): ").strip().lower()
        if confirm == 'n':
            return

        self.play_results_direct()

    def process_and_play(self):
        """Lance traitement puis visualisation."""
        if not self.check_data_source():
            return

        self.clear_screen()
        print("🚀🎬 PIPELINE COMPLET")
        print("=" * 25)

        print("Cette option va:")
        print("1️⃣  Traiter les données avec le pipeline complet")
        print("2️⃣  Lancer automatiquement la visualisation")
        print("3️⃣  Proposer l'export vidéo")

        confirm = input("\n▶️  Continuer? (O/n): ").strip().lower()
        if confirm == 'n':
            return

        # Étape 1: Traitement
        print("\n🚀 ÉTAPE 1/3: Traitement...")
        self.process_data()

        # Étape 2: Visualisation
        if self.current_detections_dir:
            print("\n🎬 ÉTAPE 2/3: Visualisation...")
            input("Appuyez sur Entrée pour continuer...")
            self.play_results_direct()

            # Étape 3: Export
            print("\n🎞️  ÉTAPE 3/3: Export vidéo (optionnel)")
            export_choice = input("Créer une vidéo avec détections? (o/N): ").strip().lower()
            if export_choice == 'o':
                self.export_video_direct()

    def export_video(self):
        """Export d'une vidéo avec détections."""
        if not self.check_requirements_for_export():
            return

        self.clear_screen()
        print("🎞️  EXPORT VIDÉO AVEC DÉTECTIONS")
        print("=" * 40)

        print(f"📁 Source: {self.current_images_dir}")
        print(f"🎯 Détections: {self.current_detections_dir}")

        # Paramètres d'export
        output_name = input(f"\n📹 Nom du fichier (défaut: detection_video): ").strip()
        if not output_name:
            output_name = "detection_video"

        output_path = os.path.join(self.current_output_dir, f"{output_name}.mp4")

        fps = input(f"🎬 FPS (défaut: {self.default_fps}): ").strip()
        if fps.isdigit():
            fps = int(fps)
        else:
            fps = self.default_fps

        codec = input(f"🎞️  Codec (défaut: {self.default_codec}): ").strip()
        if not codec:
            codec = self.default_codec

        print(f"\n📤 Sortie: {output_path}")
        print(f"⚙️  Paramètres: {fps} FPS, codec {codec}")

        confirm = input("\n▶️  Créer la vidéo? (O/n): ").strip().lower()
        if confirm == 'n':
            return

        self.export_video_with_params(output_path, fps, codec)

    def analyze_results(self):
        """Analyse et statistiques des résultats."""
        self.clear_screen()
        print("📊 ANALYSE ET STATISTIQUES")
        print("=" * 35)

        if not self.current_output_dir or not os.path.exists(self.current_output_dir):
            print("❌ Aucun résultat à analyser")
            self.pause_and_continue()
            return

        print("Analyse disponible:")
        print("1️⃣  Informations générales")
        print("2️⃣  Statistiques des détections")
        print("3️⃣  Historique des sessions")

        choice = input("\n👉 Votre choix (1-3): ").strip()

        if choice == '1':
            self.show_general_info()
        elif choice == '2':
            self.show_detection_stats()
        elif choice == '3':
            self.show_session_history()
        else:
            print("Option invalide")

        self.pause_and_continue()

    def session_management(self):
        """Gestion des sessions et historique."""
        self.clear_screen()
        print("📚 GESTION DES SESSIONS")
        print("=" * 30)

        if not self.session_history:
            print("📭 Aucune session dans l'historique")
            self.pause_and_continue()
            return

        print(f"📜 Historique ({len(self.session_history)} sessions):")
        print("─" * 50)

        for i, session in enumerate(self.session_history[-10:], 1):
            print(f"{i:2d}. {session['action']:15} | {session['duration']:6.1f}s | {session['timestamp']}")
            print(f"    📁 {session['source_dir']}")
            print(f"    📤 {session['output_dir']}")

        self.pause_and_continue()

    def advanced_config(self):
        """Configuration avancée."""
        self.clear_screen()
        print("🔧 CONFIGURATION AVANCÉE")
        print("=" * 35)

        print(f"FPS par défaut: {self.default_fps}")
        new_fps = input("Nouveau FPS (Entrée=garder): ").strip()
        if new_fps.isdigit():
            self.default_fps = int(new_fps)

        print(f"Codec par défaut: {self.default_codec}")
        new_codec = input("Nouveau codec (Entrée=garder): ").strip()
        if new_codec:
            self.default_codec = new_codec

        print(f"Max frames: {self.default_max_frames or 'Toutes'}")
        new_max = input("Nouveau max frames (Entrée=garder): ").strip()
        if new_max.isdigit():
            self.default_max_frames = int(new_max)
        elif new_max.lower() == 'none':
            self.default_max_frames = None

        print(f"Frame step: {self.default_frame_step}")
        new_step = input("Nouveau frame step (Entrée=garder): ").strip()
        if new_step.isdigit() and int(new_step) > 0:
            self.default_frame_step = int(new_step)

        self.pause_and_continue("Configuration mise à jour!")

    def system_diagnostics(self):
        """Diagnostics du système."""
        self.clear_screen()
        print("🔬 DIAGNOSTICS SYSTÈME")
        print("=" * 30)

        print("📦 Vérification des dépendances...")
        self.check_dependencies()

        print("\n🗂️  Vérification des sources...")
        self.check_sources()

        print("\n📁 Vérification des dossiers...")
        self.check_folders()

        print("\n🧮 Informations système...")
        self.show_system_info()

        self.pause_and_continue()

    def show_help(self):
        """Affiche l'aide et la documentation."""
        self.clear_screen()
        print("❓ AIDE ET DOCUMENTATION")
        print("=" * 35)

        print("🎯 PIPELINE DU SYSTÈME:")
        print("1. YOLO V11: Détection des personnes")
        print("2. Kalman: Compensation des personnes manquées")
        print("3. NMS: Suppression des détections redondantes")
        print("4. ReID: Extraction d'embeddings pour identification")
        print("5. Tracking: Assignation d'IDs uniques")

        print("\n🎮 CONTRÔLES DE VISUALISATION:")
        print("• ESPACE: Play/Pause")
        print("• A/D: Frame précédente/suivante")
        print("• T: Afficher/Masquer trajectoires")
        print("• B: Afficher/Masquer bounding boxes")
        print("• I: Afficher/Masquer IDs")
        print("• +/-: Augmenter/Diminuer FPS")
        print("• R: Redémarrer")
        print("• Q/ESC: Quitter")

        print("\n📁 STRUCTURE DES FICHIERS:")
        print("results/")
        print("├── extracted_frames/        # Frames extraites (si vidéo)")
        print("├── detections/              # JSON des détections par frame")
        print("├── trajectories.json        # Trajectoires complètes")
        print("└── *.mp4                    # Vidéos exportées")

        print("\n💡 CONSEILS D'UTILISATION:")
        print("• Commencez par l'option 1 pour installer les dépendances")
        print("• Configurez une source avec l'option 2")
        print("• Utilisez --max_frame pour des tests rapides")
        print("• Le frame_step permet d'optimiser le traitement vidéo")

        self.pause_and_continue()

    # Méthodes utilitaires

    def check_data_source(self) -> bool:
        """Vérifie qu'une source de données est configurée."""
        if not self.current_images_dir and not self.current_video_file:
            print("❌ Aucune source de données configurée")
            print("💡 Utilisez l'option 2 pour configurer une source")
            self.pause_and_continue()
            return False
        return True

    def check_requirements_for_export(self) -> bool:
        """Vérifie les prérequis pour l'export vidéo."""
        if not self.current_images_dir:
            print("❌ Dossier d'images non configuré")
            self.pause_and_continue()
            return False

        if not self.current_detections_dir:
            auto_detections = os.path.join(self.current_output_dir, "detections")
            if os.path.exists(auto_detections):
                self.current_detections_dir = auto_detections
            else:
                print("❌ Aucune détection trouvée")
                print("💡 Lancez d'abord le traitement")
                self.pause_and_continue()
                return False

        return True

    def count_images(self, directory: str) -> int:
        """Compte les images dans un dossier."""
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        count = 0
        for ext in extensions:
            count += len(list(Path(directory).glob(f"*{ext}")))
            count += len(list(Path(directory).glob(f"*{ext.upper()}")))
        return count

    def play_results_direct(self):
        """Lance la visualisation directement."""
        try:
            if play_results:
                play_results(
                    self.current_images_dir,
                    self.current_output_dir,
                    self.current_detections_dir,
                    self.current_trajectories_file
                )
            else:
                print("❌ Module de visualisation non disponible")
                print("💡 Installez d'abord les dépendances (option 1)")
        except Exception as e:
            print(f"❌ Erreur pendant la visualisation: {e}")

    def export_video_direct(self):
        """Lance l'export vidéo directement."""
        output_path = os.path.join(self.current_output_dir, "detection_video.mp4")
        self.export_video_with_params(output_path, self.default_fps, self.default_codec)

    def export_video_with_params(self, output_path: str, fps: int, codec: str):
        """Export vidéo avec paramètres spécifiés."""
        try:
            if VideoDetectionPlayer:
                player = VideoDetectionPlayer(self.current_detections_dir, self.current_trajectories_file)

                print("\n🚀 Création de la vidéo...")
                success = player.create_output_video(self.current_images_dir, output_path, fps, codec)

                if success:
                    print(f"✅ Vidéo créée: {output_path}")
                else:
                    print("❌ Erreur pendant la création")
            else:
                print("❌ Module d'export non disponible")
                print("💡 Installez d'abord les dépendances (option 1)")
        except Exception as e:
            print(f"❌ Erreur: {e}")

    def add_to_history(self, action: str, source_dir: str, output_dir: str, duration: float):
        """Ajoute une session à l'historique."""
        session = {
            'action': action,
            'source_dir': source_dir,
            'output_dir': output_dir,
            'duration': duration,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        self.session_history.append(session)

    def check_dependencies(self):
        """Vérifie les dépendances."""
        deps = {
            'torch': 'PyTorch',
            'ultralytics': 'YOLO',
            'cv2': 'OpenCV',
            'numpy': 'NumPy',
            'sklearn': 'Scikit-learn'
        }

        for module, name in deps.items():
            try:
                importlib.import_module(module)
                print(f"✅ {name}")
            except ImportError:
                print(f"❌ {name} manquant")

    def check_sources(self):
        """Vérifie l'état des sources."""
        print(f"📁 Images: {self.current_images_dir or '❌ Non configuré'}")
        if self.current_images_dir:
            if os.path.exists(self.current_images_dir):
                count = self.count_images(self.current_images_dir)
                print(f"   ✅ {count} images trouvées")
            else:
                print(f"   ❌ Dossier inexistant")

        print(f"🎬 Vidéo: {self.current_video_file or '❌ Non configuré'}")
        if self.current_video_file:
            if os.path.exists(self.current_video_file):
                size = os.path.getsize(self.current_video_file) / (1024 * 1024)  # MB
                print(f"   ✅ Fichier trouvé ({size:.1f} MB)")
            else:
                print(f"   ❌ Fichier inexistant")

    def check_folders(self):
        """Vérifie l'état des dossiers."""
        folders = {
            'Sortie': self.current_output_dir,
            'Détections': self.current_detections_dir
        }

        for name, path in folders.items():
            if path and os.path.exists(path):
                if name == 'Détections':
                    # Compter les fichiers JSON
                    json_files = len(list(Path(path).glob("*.json")))
                    print(f"✅ {name}: {path} ({json_files} détections)")
                else:
                    print(f"✅ {name}: {path}")
            else:
                print(f"❌ {name}: {path or 'Non défini'}")

    def show_system_info(self):
        """Affiche les informations système."""
        import platform
        print(f"🖥️  OS: {platform.system()} {platform.release()}")
        print(f"🐍 Python: {sys.version.split()[0]}")
        print(f"📂 Répertoire: {os.getcwd()}")

        # Espace disque
        try:
            import shutil
            total, used, free = shutil.disk_usage(os.getcwd())
            free_gb = free / (1024 ** 3)
            print(f"💾 Espace libre: {free_gb:.1f} GB")
        except:
            pass

    def show_general_info(self):
        """Affiche les informations générales."""
        print("\n📊 INFORMATIONS GÉNÉRALES:")
        print("─" * 30)

        if self.current_output_dir and os.path.exists(self.current_output_dir):
            # Taille du dossier de sortie
            total_size = 0
            for dirpath, dirnames, filenames in os.walk(self.current_output_dir):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    try:
                        total_size += os.path.getsize(filepath)
                    except:
                        pass

            size_mb = total_size / (1024 * 1024)
            print(f"📁 Taille résultats: {size_mb:.1f} MB")

            # Compter les fichiers
            detections_dir = os.path.join(self.current_output_dir, "detections")
            if os.path.exists(detections_dir):
                json_count = len(list(Path(detections_dir).glob("*.json")))
                print(f"🎯 Détections: {json_count} frames")

        print(f"📈 Sessions: {len(self.session_history)}")

        if self.session_history:
            total_time = sum(s['duration'] for s in self.session_history)
            print(f"⏱️  Temps total: {total_time:.1f}s")

    def show_detection_stats(self):
        """Affiche les statistiques des détections."""
        print("\n🎯 STATISTIQUES DES DÉTECTIONS:")
        print("─" * 35)

        detections_dir = os.path.join(self.current_output_dir, "detections")
        if not os.path.exists(detections_dir):
            print("❌ Aucune détection trouvée")
            return

        json_files = list(Path(detections_dir).glob("*.json"))
        if not json_files:
            print("❌ Aucun fichier de détection")
            return

        total_detections = 0
        total_persons = set()

        try:
            import json
            for json_file in json_files[:10]:  # Échantillon pour éviter la lenteur
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    detections = data.get('detections', [])
                    total_detections += len(detections)
                    for det in detections:
                        if 'person_id' in det:
                            total_persons.add(det['person_id'])

            print(f"📊 Frames analysées: {len(json_files)}")
            print(f"🎯 Détections totales: {total_detections}")
            print(f"👥 Personnes uniques: {len(total_persons)}")
            if len(json_files) > 0:
                avg_per_frame = total_detections / len(json_files)
                print(f"📈 Moyenne par frame: {avg_per_frame:.1f}")

        except Exception as e:
            print(f"❌ Erreur lecture statistiques: {e}")

    def show_session_history(self):
        """Affiche l'historique détaillé des sessions."""
        print("\n📚 HISTORIQUE DES SESSIONS:")
        print("─" * 40)

        if not self.session_history:
            print("📭 Aucune session enregistrée")
            return

        for i, session in enumerate(self.session_history, 1):
            print(f"\n{i}. {session['action'].upper()}")
            print(f"   📅 {session['timestamp']}")
            print(f"   📁 Source: {session['source_dir']}")
            print(f"   📤 Sortie: {session['output_dir']}")
            print(f"   ⏱️  Durée: {session['duration']:.1f}s")

    def pause_and_continue(self, message: str = "Appuyez sur Entrée pour continuer..."):
        """Pause avec message."""
        input(f"\n{message}")

    def show_error(self, message: str):
        """Affiche un message d'erreur."""
        print(f"\n❌ {message}")
        self.pause_and_continue()

    def quit_application(self):
        """Quitte l'application."""
        print("\n👋 Merci d'avoir utilisé le système de ré-identification!")
        print("🎯 À bientôt!")


def main():
    """Point d'entrée principal."""
    try:
        menu = PersonReIDMenu()
        menu.main_menu()
    except KeyboardInterrupt:
        print("\n\n🛑 Interruption utilisateur")
        print("👋 Au revoir!")
    except Exception as e:
        print(f"\n❌ Erreur critique: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()