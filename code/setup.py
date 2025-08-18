#!/usr/bin/env python3
"""
Script d'installation et de configuration pour le système de ré-identification
"""

import os
import sys
import subprocess
import importlib
from pathlib import Path


def check_python_version():
    """Vérifie la version de Python."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ requis")
        print(f"   Version actuelle: {sys.version}")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} OK")
    return True


def install_package(package):
    """Installe un package avec pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False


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
        'torchreid': 'torchreid',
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
            print(f"   Installation de {package}...")
            if install_package(package):
                print(f"   ✅ {package} installé")
            else:
                print(f"   ❌ Erreur installation {package}")
                return False

    if missing_optional:
        print(f"\n📦 Packages optionnels manquants: {', '.join(missing_optional)}")
        install_opt = input("Voulez-vous les installer? (y/N): ").strip().lower()
        if install_opt == 'y':
            for package in missing_optional:
                print(f"   Installation de {package}...")
                if install_package(package):
                    print(f"   ✅ {package} installé")
                else:
                    print(f"   ⚠️  Erreur installation {package} (optionnel)")

    return True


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


def check_project_structure():
    """Vérifie la structure du projet."""
    print("\n📁 Vérification de la structure du projet...")

    # Fichiers requis
    required_files = [
        'main.py',
        'menu.py',
        'models.py',
        'person_reid_system.py',
        'video_detection_player.py',
    ]

    # Fichiers optionnels mais utiles
    optional_files = [
        'config.json',
        'requirements.txt'
        'README.md',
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
            model = YOLO('yolo11x.pt')  # Plus léger pour le test
            print("  ✅ Chargement YOLO OK")
        except Exception as e:
            print(f"  ⚠️  Test YOLO échoué: {e}")

        print("  ✅ Système opérationnel!")
        return True

    except Exception as e:
        print(f"  ❌ Erreur test: {e}")
        return False


def show_usage_guide():
    """Affiche un guide d'utilisation."""
    print("\n" + "=" * 60)
    print("🎯 GUIDE D'UTILISATION")
    print("=" * 60)

    print("\n1. TRAITEMENT D'IMAGES:")
    print("   python main.py --images_dir /path/to/images --output_dir results")

    print("\n2. TRAITEMENT D'UNE VIDÉO:")
    print("   python main.py --video video.mp4 --extract_frames --output_dir results")

    print("\n3. TEST RAPIDE:")
    print("   python main.py --images_dir /path/to/images --max_frames 10")

    print("\n4. AVEC VISUALISATIONS:")
    print("   python main.py --images_dir /path/to/images --save_visualizations")

    print("\n5. SCRIPT INTERACTIF:")
    print("   python menu.py")

    print("\n📁 STRUCTURE DES RÉSULTATS:")
    print("   results/")
    print("   ├── images_name")
    print("       ├── detections/               # Détections par frame (JSON)")
    print("       ├── identity_memory.json      # Mémoire d'identité")
    print("       ├── person_tracking.json      # Résumé des détections")
    print("       ├── statistics.json           # Statistiques de suivi")
    print("       ├── trajectories.json         # Trajectoires pour visualisation")
    print("       └── trajectories.json.backup  # Trajectoires sauvegardées")
    print("       ├── tracking_video.mp4        # Vidéo traitée")

    print("\n💡 CONSEILS:")
    print("   • Commencez avec --max_frames 10 pour tester")
    print("   • Utilisez --verbose pour plus de détails")
    print("   • Vérifiez les logs dans person_tracking.log")
    print("   • Les poids YOLO se téléchargent automatiquement")


def main():
    """Fonction principale d'installation."""
    print("🚀 Installation du Système de Ré-identification de Personnes")
    print("=" * 65)
    print()

    # Vérifications préliminaires
    if not check_python_version():
        return 1

    if not check_project_structure():
        print("\n❌ Structure de projet incomplète")
        print("   Assurez-vous d'avoir au moins main.py dans le répertoire")
        return 1

    # Installation des dépendances
    if not check_and_install_dependencies():
        print("\n❌ Erreur lors de l'installation des dépendances")
        return 1

    # Vérification des modèles
    check_yolo_weights()

    # Création de la configuration
    print("\n⚙️  Configuration...")
    create_default_config()

    # Test du système
    if run_test():
        print("\n✅ Installation terminée avec succès!")
        show_usage_guide()
    else:
        print("\n⚠️  Installation terminée mais des problèmes ont été détectés")
        print("   Consultez les messages ci-dessus pour plus de détails")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n⚠️  Installation interrompue par l'utilisateur")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Erreur fatale: {e}")
        sys.exit(1)