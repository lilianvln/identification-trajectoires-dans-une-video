#!/usr/bin/env python3
"""
Script de lancement simplifié pour le système de ré-identification
Version robuste avec gestion d'erreurs
"""

import os
import sys
import subprocess
from pathlib import Path


def check_main_script():
    """Vérifie que le script principal existe."""
    main_scripts = ['main.py', 'person_tracking_system.py']
    for script in main_scripts:
        if os.path.exists(script):
            return script
    return None


def main():
    """Exemples d'utilisation du système de tracking."""

    print("🚀 Système de Ré-identification de Personnes")
    print("=" * 50)
    print()

    # Vérifier que le script principal existe
    main_script = check_main_script()
    if not main_script:
        print("❌ Erreur: Script principal non trouvé")
        print("   Recherché: main.py ou person_tracking_system.py")
        print("   Assurez-vous d'être dans le bon répertoire")
        return

    print(f"✅ Script trouvé: {main_script}")
    print()

    # Configuration des chemins (à adapter selon votre environnement)
    BASE_DIR = Path.cwd()

    # Exemples de configuration adaptés
    examples = {
        "1": {
            "name": "Traitement simple d'images",
            "command": [
                "python", main_script,
                "--images_dir", "/Users/lilianvalin/Documents/Projet/TZ/frame_BOTTOM_RIGHT_short",
                "--output_dir", "results/bottom_right",
                "--max_frames", "50",
                "--save_visualizations"
            ]
        },
        "2": {
            "name": "Traitement de la vidéo principale",
            "command": [
                "python", main_script,
                "--video", "/Users/lilianvalin/Documents/Projet/TZ/video/TD_DIO5_Seance2_Box4_Groupe1_Part1_Bottom_Right.mp4",
                "--extract_frames",
                "--output_dir", "results/video_complete",
                "--max_frames", "100",
                "--save_visualizations"
            ]
        },
        "3": {
            "name": "Test rapide (10 frames)",
            "command": [
                "python", main_script,
                "--images_dir", "/Users/lilianvalin/Documents/Projet/TZ/frame_BOTTOM_RIGHT_short",
                "--output_dir", "results/test_quick",
                "--max_frames", "10",
                "--verbose"
            ]
        },
        "4": {
            "name": "Configuration personnalisée",
            "command": [
                "python", main_script,
                "--images_dir", "/path/to/your/images",
                "--output_dir", "results/custom",
                "--conf_threshold", "0.4",
                "--max_frames", "200"
            ]
        }
    }

    print("Exemples d'utilisation disponibles:")
    print()

    for key, example in examples.items():
        print(f"{key}. {example['name']}")
        print(f"   {' '.join(example['command'])}")
        print()

    print("Options supplémentaires:")
    print("  --verbose                 Mode verbeux")
    print("  --config config.json      Fichier de configuration personnalisé")
    print("  --max_frames N            Limiter le nombre de frames")
    print("  --device cpu/cuda         Forcer le device")
    print()

    # Interface interactive simple
    try:
        choice = input("Choisissez un exemple (1-5) ou 'q' pour quitter: ").strip()

        if choice.lower() == 'q':
            print("Au revoir!")
            return

        if choice in examples:
            example = examples[choice]
            print(f"\n🎯 Exécution: {example['name']}")
            print(f"Commande: {' '.join(example['command'])}")
            print()

            # Vérification des prérequis
            if not os.path.exists("main.py"):
                print("❌ Fichier main.py non trouvé dans le répertoire courant")
                return

            # Confirmation avant exécution
            confirm = input("Voulez-vous exécuter cette commande? (y/N): ").strip().lower()

            if confirm == 'y':
                print("🚀 Lancement...")
                import subprocess
                try:
                    result = subprocess.run(example['command'], check=True)
                    print("✅ Traitement terminé avec succès!")
                except subprocess.CalledProcessError as e:
                    print(f"❌ Erreur lors de l'exécution: {e}")
                except KeyboardInterrupt:
                    print("⚠️ Interruption par l'utilisateur")
            else:
                print("❌ Annulé")
        else:
            print("❌ Choix invalide")

    except KeyboardInterrupt:
        print("\n⚠️ Interruption par l'utilisateur")
    except Exception as e:
        print(f"❌ Erreur: {e}")


def show_help():
    """Affiche l'aide détaillée."""
    help_text = """
🚀 Système de Ré-identification de Personnes

DESCRIPTION:
    Ce système combine YOLO v11 pour la détection de personnes et des embeddings
    ReID pour l'identification et le suivi temporel dans des séquences vidéo.

FONCTIONNALITÉS:
    • Détection automatique de personnes avec YOLO v11
    • Génération d'embeddings pour la ré-identification
    • Suivi temporel avec mémoire d'identité
    • Compensation des détections manquantes (Kalman)
    • Suppression des doublons (NMS)
    • Visualisation des trajectoires
    • Analyse de qualité des embeddings

PRÉREQUIS:
    • Python 3.8+
    • PyTorch
    • Ultralytics (YOLO)
    • TorchReID
    • OpenCV
    • Autres dépendances dans requirements.txt

STRUCTURE DU PROJET:
    main.py                    # Script principal
    models.py                  # Chargement des modèles
    person_reid_system.py      # Système de détection et ReID
    config.json               # Configuration
    yolo11x.pt                # Poids YOLO (à télécharger)

UTILISATION RAPIDE:
    1. Placez vos images dans un dossier
    2. Lancez: python main.py --images_dir /path/to/images
    3. Les résultats seront dans le dossier 'results/'

EXEMPLES DE COMMANDES:
    # Traitement d'images
    python main.py --images_dir ./images --output_dir ./results

    # Traitement d'une vidéo
    python main.py --video video.mp4 --extract_frames --output_dir ./results

    # Avec GPU et visualisation
    python main.py --images_dir ./images --device cuda --visualization

    # Analyse des embeddings
    python main.py --images_dir ./images --mode analysis

FICHIERS DE SORTIE:
    • detections/frame_*.json : Détections par frame
    • trajectories.json       : Trajectoires pour visualisation
    • identity_memory.json    : Mémoire des identités
    • statistics.json         : Statistiques du traitement
    • person_tracking.log     : Logs détaillés

POUR PLUS D'AIDE:
    python main.py --help
    """
    print(help_text)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ['--help', '-h', 'help']:
        show_help()
    else:
        main()