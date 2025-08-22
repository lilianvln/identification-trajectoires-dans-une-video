#!/usr/bin/env python3
"""
Menu.py - Interface utilisateur interactive pour le système de ré-identification
Propose différentes options de traitement et visualisation

Author: Lilian VALIN
Project: TZ - Person tracking in meeting videos
"""

import os
import sys
import subprocess
import importlib

# Import des modules du projet
try:
    from main import process_video_sequence, play_results, extract_frames_from_video, process_video_file
    from person_reid_system import PersonTrackingSystem
    from video_detection_player import VideoDetectionPlayer
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")
    print("💡 Assurez-vous que tous les fichiers sont dans le même dossier")
    # Continuer quand même pour permettre le setup
    process_video_sequence = None
    play_results = None
    PersonTrackingSystem = None
    VideoDetectionPlayer = None

class SetupManager:
    """Gestionnaire pour l'installation et la configuration."""

    @staticmethod
    def check_python_version():
        """Vérifie la version de Python."""
        if sys.version_info < (3, 8):
            print("❌ Python 3.8+ requis")
            print(f"   Version actuelle: {sys.version}")
            return False
        print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} OK")
        return True

    @staticmethod
    def install_package(package):
        """Installe un package avec pip."""
        try:
            print(f"   📦 Installation de {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except subprocess.CalledProcessError:
            return False

    @staticmethod
    def check_and_install_dependencies():
        """Vérifie et installe les dépendances."""
        print("🔍 Vérification des dépendances...")

        # Dépendances essentielles
        essential_packages = {
            'torch': 'torch torchvision',
            'ultralytics': 'ultralytics',
            'cv2': 'opencv-python',
            'numpy': 'numpy',
            'tqdm': 'tqdm',
            'sklearn': 'scikit-learn',
            'matplotlib': 'matplotlib',
            'PIL': 'Pillow'
        }

        # Dépendances optionnelles
        optional_packages = {
            'filterpy': 'filterpy',
            'seaborn': 'seaborn',
            'pandas': 'pandas'
        }

        missing_essential = []
        missing_optional = []

        # Vérifier les packages essentiels
        for import_name, pip_name in essential_packages.items():
            try:
                importlib.import_module(import_name)
                print(f"  ✅ {import_name}")
            except ImportError:
                missing_essential.append(pip_name)
                print(f"  ❌ {import_name} manquant")

        # Vérifier les packages optionnels
        for import_name, pip_name in optional_packages.items():
            try:
                importlib.import_module(import_name)
                print(f"  ✅ {import_name} (optionnel)")
            except ImportError:
                missing_optional.append(pip_name)
                print(f"  ⚠️  {import_name} manquant (optionnel)")

        # Installation des packages manquants
        if missing_essential:
            print(f"\n📦 Installation des packages essentiels manquants...")
            for package in missing_essential:
                if SetupManager.install_package(package):
                    print(f"   ✅ {package} installé")
                else:
                    print(f"   ❌ Erreur installation {package}")
                    return False

        if missing_optional:
            print(f"\n📦 Packages optionnels manquants: {', '.join(missing_optional)}")
            install_opt = input("Voulez-vous les installer? (y/N): ").strip().lower()
            if install_opt == 'y':
                for package in missing_optional:
                    if SetupManager.install_package(package):
                        print(f"   ✅ {package} installé")
                    else:
                        print(f"   ⚠️  Erreur installation {package} (optionnel)")

        return True

    @staticmethod
    def check_yolo_weights():
        """Vérifie si les poids YOLO sont disponibles."""
        print("\n🎯 Vérification des modèles YOLO...")

        yolo_files = ['yolo11x.pt']
        found_weights = []

        for weight_file in yolo_files:
            if os.path.exists(weight_file):
                size = os.path.getsize(weight_file) / (1024 * 1024)  # MB
                print(f"  ✅ {weight_file} ({size:.1f} MB)")
                found_weights.append(weight_file)
            else:
                print(f"  ❌ {weight_file} non trouvé")

        if not found_weights:
            print("\n📥 Les poids YOLO se téléchargeront automatiquement au premier lancement")
            print("   Taille approximative: ~130 MB pour yolo11x.pt")

        return len(found_weights) > 0

    @staticmethod
    def check_project_structure():
        """Vérifie la structure du projet."""
        print("\n📁 Vérification de la structure du projet...")

        # Fichiers requis
        required_files = [
            'main.py',
            'menu.py',
            'person_reid_system.py',
            'video_detection_player.py',
        ]

        # Fichiers optionnels mais utiles
        optional_files = [
            'models.py',
            'requirements.txt'
        ]

        missing_required = []

        for file in required_files:
            if os.path.exists(file):
                print(f"  ✅ {file}")
            else:
                missing_required.append(file)
                print(f"  ❌ {file} manquant")

        for file in optional_files:
            if os.path.exists(file):
                print(f"  ✅ {file} (optionnel)")
            else:
                print(f"  ⚠️  {file} manquant (optionnel)")

        if missing_required:
            print(f"\n❌ Fichiers requis manquants: {', '.join(missing_required)}")
            return False

        return True

    @staticmethod
    def create_default_config():
        """Crée un fichier de configuration par défaut."""
        config_path = "config.json"

        if os.path.exists(config_path):
            print(f"  ✅ {config_path} existe déjà")
            return

        default_config = {
            "yolo_weights": "yolo11x.pt",
            "device": "cpu",
            "conf_threshold": 0.3,
            "nms_threshold": 0.45,
            "similarity_threshold": 0.8,
            "visualization": {
                "show_trails": True,
                "show_bboxes": True,
                "show_ids": True,
                "save_steps": False
            }
        }

        try:
            import json
            with open(config_path, 'w') as f:
                json.dump(default_config, f, indent=2)
            print(f"  ✅ {config_path} créé")
        except Exception as e:
            print(f"  ❌ Erreur création {config_path}: {e}")

    @staticmethod
    def run_test():
        """Lance un test simple du système."""
        print("\n🧪 Test du système...")

        try:
            # Test d'import des modules essentiels
            import torch
            import cv2
            import numpy as np
            from ultralytics import YOLO

            print("  ✅ Imports essentiels OK")

            # Test YOLO (sans traitement d'image)
            try:
                model = YOLO('yolo11n.pt')  # Plus léger pour le test
                print("  ✅ Chargement YOLO OK")
            except Exception as e:
                print(f"  ⚠️  Test YOLO échoué: {e}")

            print("  ✅ Système opérationnel!")
            return True

        except Exception as e:
            print(f"  ❌ Erreur test: {e}")
            return False

    @staticmethod
    def setup():
        """Fonction principale d'installation."""
        print("🚀 Installation du Système de Ré-identification de Personnes")
        print("=" * 65)
        print()

        # Vérifications préliminaires
        if not SetupManager.check_python_version():
            return False

        if not SetupManager.check_project_structure():
            print("\n❌ Structure de projet incomplète")
            return False

        # Installation des dépendances
        if not SetupManager.check_and_install_dependencies():
            print("\n❌ Erreur lors de l'installation des dépendances")
            return False

        # Vérification des modèles
        SetupManager.check_yolo_weights()

        # Création de la configuration
        print("\n⚙️  Configuration...")
        SetupManager.create_default_config()

        # Test du système
        if SetupManager.run_test():
            print("\n✅ Installation terminée avec succès!")
            return True
        else:
            print("\n⚠️  Installation terminée mais des problèmes ont été détectés")
            return False