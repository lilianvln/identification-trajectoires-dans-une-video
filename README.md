# 🎯 Système de Ré-identification de Personnes

**Projet TZ - Université de Technologie de Compiègne**  
*Suivi d'individus dans des vidéos de réunions via des embeddings et la détection de boîtes englobantes basée sur YOLO*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![YOLO v11](https://img.shields.io/badge/YOLO-v11-green.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## 📋 Description

Ce système combine YOLO v11 pour la détection de personnes et des embeddings ReID pour l'identification et le suivi temporel dans des séquences vidéo. Il est conçu pour analyser des vidéos de réunions et maintenir l'identité des participants même en cas d'occlusions ou de changements d'apparence.

### 🌟 Fonctionnalités

- **Détection automatique** de personnes avec YOLO v11
- **Ré-identification** basée sur des embeddings deep learning
- **Suivi temporel** avec mémoire d'identité persistante
- **Compensation** des détections manquantes (filtrage Kalman)
- **Suppression** des doublons (Non-Maximum Suppression)
- **Visualisation** des trajectoires et bounding boxes
- **Analyse** de qualité des embeddings
- **Support** images et vidéos

## 🚀 Installation Rapide

### 1. Téléchargement
```bash
# Cloner ou télécharger tous les fichiers dans un dossier
cd votre_dossier_projet
```

### 2. Installation automatique
```bash
# Lance l'installation et la vérification des dépendances
python setup.py
```

### 3. Installation manuelle (alternative)
```bash
# Installer les dépendances
pip install -r requirements.txt

# Ou installer les packages essentiels
pip install torch torchvision ultralytics opencv-python numpy tqdm scikit-learn matplotlib Pillow
```

## 📁 Structure du Projet

```
📁 Projet/
├── 📄 main.py                    # Script principal
├── 📄 setup.py                   # Installation automatique
├── 📄 run_tracking.py             # Interface interactive
├── 📄 config.json                # Configuration
├── 📄 requirements.txt           # Dépendances
├── 📄 models.py                  # Chargement des modèles (optionnel)
├── 📄 person_reid_system.py      # Système ReID (optionnel)
├── 📄 README.md                  # Ce fichier
└── 📁 results/                   # Résultats (créé automatiquement)
    ├── 📁 detections/            # JSON par frame
    ├── 📁 visualizations/        # Images avec annotations
    ├── 📄 trajectories.json      # Trajectoires pour visualisation
    ├── 📄 statistics.json        # Statistiques
    └── 📄 person_tracking.log    # Logs détaillés
```

## 🎮 Utilisation

### Interface Interactive (Recommandée)
```bash
python run_tracking.py
```

### Ligne de Commande

#### Traitement d'Images
```bash
# Basic
python main.py --images_dir /path/to/images --output_dir results

# Avec options
python main.py \
    --images_dir /path/to/images \
    --output_dir results \
    --max_frames 100 \
    --save_visualizations \
    --verbose
```

#### Traitement de Vidéo
```bash
python main.py \
    --video /path/to/video.mp4 \
    --extract_frames \
    --output_dir results \
    --max_frames 200 \
    --save_visualizations
```

#### Test Rapide
```bash
# Test avec 10 frames seulement
python main.py \
    --images_dir /path/to/images \
    --max_frames 10 \
    --output_dir test_results
```

### 📊 Exemples pour Votre Projet

```bash
# Selon vos chemins documentés
python main.py \
    --images_dir "/Users/lilianvalin/Documents/Projet/TZ/frame_BOTTOM_RIGHT_short" \
    --output_dir "results/bottom_right" \
    --max_frames 100 \
    --save_visualizations

# Traitement de votre vidéo principale
python main.py \
    --video "/Users/lilianvalin/Documents/Projet/TZ/video/TD_DIO5_Seance2_Box4_Groupe1_Part1_Bottom_Right.mp4" \
    --extract_frames \
    --output_dir "results/video_complete" \
    --max_frames 200
```

## ⚙️ Configuration

### Fichier `config.json`
```json
{
  "yolo_weights": "yolo11x.pt",
  "device": "cpu",
  "conf_threshold": 0.3,
  "nms_threshold": 0.45,
  "similarity_threshold": 0.8,
  "visualization": {
    "show_trails": true,
    "show_bboxes": true,
    "show_ids": true,
    "save_steps": false
  }
}
```

### Options de Ligne de Commande

| Option | Description | Défaut |
|--------|-------------|---------|
| `--images_dir` | Dossier d'images à traiter | - |
| `--video` | Fichier vidéo à traiter | - |
| `--output_dir` | Dossier de sortie | `results` |
| `--extract_frames` | Extraire frames de la vidéo | `False` |
| `--max_frames` | Nombre max de frames | Toutes |
| `--conf_threshold` | Seuil confiance YOLO | `0.3` |
| `--device` | Device (cpu/cuda) | `cpu` |
| `--save_visualizations` | Sauver images annotées | `False` |
| `--verbose` | Mode verbeux | `False` |

## 📊 Analyse des Résultats

### 1. Vérification des Détections
```python
import json

# Charger une frame
with open('results/detections/frame_000001.json', 'r') as f:
    data = json.load(f)

print(f"Frame {data['frame_idx']}: {len(data['detections'])} personnes")
for det in data['detections']:
    print(f"  ID {det['person_id']}: confiance {det['confidence']:.2f}")
```

### 2. Analyse des Trajectoires
```python
# Charger les trajectoires
with open('results/trajectories.json', 'r') as f:
    trajectories = json.load(f)

for person_id, trajectory in trajectories.items():
    print(f"Personne {person_id}: {len(trajectory)} points")
    if trajectory:
        print(f"  Frames {trajectory[0]['frame']} à {trajectory[-1]['frame']}")
```

### 3. Visualisation avec TrajectoryVideoPlayer
```python
# Utiliser votre lecteur existant
from TrajectoryVideoPlayer import TrajectoryVideoPlayer

player = TrajectoryVideoPlayer("results/trajectories.json")
player.play_video("/path/to/images", "Person Tracking")
```

## 🔍 Résultats selon votre Recherche

Le système reproduit les analyses de votre rapport :

### ✅ Matrices de Similarité
- **Images consécutives** : Cohérence temporelle élevée (>0.95)
- **Images aléatoires** : Robustesse aux variations d'apparence
- **Changements vestimentaires** : Maintien identité (>0.90)

### ✅ Métriques de Performance
- **Suppression NMS** : Seuil optimal à 0.45 IoU
- **Détection YOLO** : Précision adaptative selon confiance
- **Mémoire d'identité** : Moyenne glissante des embeddings

### ✅ Visualisations
- **Heatmaps** de similarité entre frames
- **Courbes d'évolution** des embeddings 
- **Trajectoires** avec bounding boxes colorées
- **Statistiques** de cohérence temporelle

## 🐛 Dépannage

### Problèmes Courants

#### 1. Erreur d'import de modules
```bash
# Solution: Le système utilise un fallback automatique
# Vérifiez que main.py existe et lancez:
python main.py --help
```

#### 2. CUDA non disponible
```bash
# Forcer l'utilisation CPU
python main.py --device cpu [autres options]
```

#### 3. Poids YOLO non trouvés
```bash
# Les poids se téléchargent automatiquement
# Si problème, télécharger manuellement:
# https://github.com/ultralytics/assets/releases/download/v0.0.0/yolo11x.pt
```

#### 4. Mémoire insuffisante
```bash
# Limiter le nombre de frames
python main.py --max_frames 50 [autres options]
```

#### 5. Pas d'images trouvées
```bash
# Vérifier le chemin et les extensions supportées
ls /path/to/images/*.jpg
```

### Logs et Debug
```bash
# Mode verbeux
python main.py --verbose [autres options]

# Consulter les logs
cat results/person_tracking.log

# Test minimal
python main.py --images_dir /path/to/images --max_frames 5
```

## 📈 Optimisation

### Pour des Vidéos Longues
- Utilisez `--max_frames` pour limiter
- Modèles YOLO plus légers : `--yolo_weights yolo11n.pt`
- GPU si disponible : `--device cuda`

### Pour Plus de Précision
- Diminuer seuil confiance : `--conf_threshold 0.2`
- Activer visualisations : `--save_visualizations`
- Analyser les logs : `--verbose`

### Performance Temps Réel
- YOLO nano : `yolo11n.pt` (~6MB vs ~130MB)
- Résolution réduite des images
- Désactiver visualisations en mode batch

## 🎨 Extension et Personnalisation

Le système est modulaire :

- **Nouveaux modèles** : Modifier `models.py`
- **Algorithmes tracking** : Étendre les classes de tracking
- **Visualisations custom** : Adapter les fonctions de visualisation
- **Métriques d'analyse** : Ajouter de nouvelles analyses

## 📞 Support

### Auto-diagnostic
```bash
python setup.py  # Vérifie installation et dépendances
```

### Pour les Problèmes
1. **Logs** : Consulter `results/person_tracking.log`
2. **Test minimal** : `--max_frames 5` d'abord
3. **Verbose** : Utiliser `--verbose`
4. **Chemins** : Vérifier que tous les chemins existent

### Ressources
- [Documentation YOLO](https://docs.ultralytics.com/)
- [PyTorch Installation](https://pytorch.org/get-started/locally/)
- [OpenCV Tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)

## 📋 Checklist de Démarrage

- [ ] ✅ Python 3.8+ installé
- [ ] ✅ `python setup.py` exécuté avec succès
- [ ] ✅ Test avec 5-10 images d'abord
- [ ] ✅ Vérifier que les chemins d'images existent
- [ ] ✅ Consulter les logs en cas de problème
- [ ] ✅ Utiliser `--verbose` pour le debug
- [ ] ✅ Commencer avec CPU puis tester GPU

## 🏆 Résultats Attendus

Après traitement, vous obtiendrez :

- **Détections JSON** par frame avec IDs persistants
- **Trajectoires** pour visualisation vidéo
- **Images annotées** avec bounding boxes et IDs
- **Statistiques** de performance détaillées
- **Logs complets** pour analyse et debug

Le système est prêt à reproduire les analyses de votre rapport de recherche et à traiter vos données vidéo de réunions !

---

**Auteur** : Lilian VALIN  
**Projet** : TZ - Université de Technologie de Compiègne  
**Date** : Printemps 2025