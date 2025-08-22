# 🎯 Système de Ré-identification de Personnes - Pipeline Optimisé

**Projet TZ - Université de Technologie de Compiègne**  
*Suivi d'individus dans des vidéos de réunions via embeddings et détection YOLO v11*

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![YOLO v11](https://img.shields.io/badge/YOLO-v11-green.svg)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/pytorch-1.8+-orange.svg)](https://pytorch.org/)

## 📋 Description

Système intégré de suivi multi-personnes combinant YOLO v11, embeddings ReID et filtrage de Kalman pour maintenir l'identité des participants dans des vidéos de réunions, même lors d'occlusions ou changements d'apparence.

### 🌟 Pipeline Optimisé

1. **Détection YOLO** → Identification personnes (classe 0, conf > 0.3)
2. **Compensation Kalman** → Prédiction positions manquantes (10% frames)
3. **NMS Optimisé** → Suppression doublons (IoU = 0.45, -11.8% détections)
4. **Embeddings ReID** → Extraction signatures 512D via OSNet
5. **Assignation Multi-méthodes** → Kalman + Similarité cosinus + Position
6. **Mémoire d'identité** → Moyennes glissantes persistantes

### ✅ Performances Validées

- **Stabilité temporelle** : Variance réduite 0.10 → 0.00
- **Intervention Kalman** : 10% des frames (compensation ciblée)
- **Précision NMS** : 100% détections valides préservées
- **Similarité embeddings** : >0.95 sur images consécutives

## 🚀 Installation

```bash
# Installation automatique
python setup.py

# Ou manuel
pip install torch torchvision ultralytics opencv-python numpy scikit-learn matplotlib Pillow tqdm
```

## 📁 Structure

```
📁 Projet/
├── 📄 person_reid_system.py      # Système principal (PersonTrackingSystem)
├── 📄 main.py                    # Interface ligne de commande
├── 📄 menu.py                    # Interface interactive
├── 📄 models.py                  # Chargement YOLO + ReID (optionnel)
├── 📄 config.json                # Configuration seuils
└── 📁 results/
    ├── 📁 detections/            # JSON par frame
    ├── 📄 trajectories.json      # Points trajectoires
    ├── 📄 identity_memory.json   # Mémoire embeddings
    └── 📄 statistics.json        # Métriques système
```

## 🎮 Utilisation

### Interface Interactive
```bash
python menu.py
```

### Ligne de Commande
```bash
# Images
python main.py --images_dir /path/to/frames --output_dir results --max_frames 100

# Vidéo
python main.py --video /path/to/video.mp4 --extract_frames --output_dir results

# Test rapide
python main.py --images_dir /path/to/frames --max_frames 10 --verbose
```

### Code Direct
```python
from person_reid_system import PersonTrackingSystem

tracker = PersonTrackingSystem(
    conf_threshold=0.3,
    nms_threshold=0.45, 
    similarity_threshold=0.6
)

detections = tracker.process_frame(image_path, frame_idx)
tracker.print_detailed_statistics()
```

## ⚙️ Configuration

### Seuils Optimisés
```json
{
  "conf_threshold": 0.3,        # Détection YOLO
  "nms_threshold": 0.45,        # Suppression doublons
  "similarity_threshold": 0.6,  # Assignation ID
  "max_missing_frames": 30      # Limite compensation Kalman
}
```

### Classes Principales

#### PersonTrackingSystem
- **Pipeline complet** : YOLO → Kalman → NMS → Embeddings → ID
- **Mémoire persistante** : Sauvegarde automatique JSON
- **Compensation intelligente** : Filtres Kalman par personne
- **Statistiques détaillées** : Métriques Kalman + trajectoires

#### KalmanFilter
- **État 4D** : [x, y, vx, vy] avec matrices transition/observation
- **Prédiction/mise à jour** : Compense non-détections <30 frames
- **Initialisation adaptative** : Première observation

## 📊 Fonctionnalités Avancées

### Assignation Multi-méthodes
```python
def _assign_person_ids_multi_method(self, detections):
    # 1. Priorité Kalman (distance <80px aux prédictions)
    # 2. Similarité embeddings (cosinus >0.6)
    # 3. Proximité position (frame précédente <150px)
    # 4. Nouveaux IDs (détections restantes)
```

### Filtrage Amélioré
- **Ratio aspect** : 0.3-1.2 (forme humaine)
- **Filtrage aire** : 30%-300% médiane
- **Double NMS** : IoU 0.3 puis 0.45

### Analyse Qualité
- **Matrices similarité** : Heatmaps inter-personnes
- **Évolution temporelle** : Courbes embeddings
- **Cohérence trajectoires** : Variance/stabilité

## 🔬 Reproduction Recherche

Le système reproduit les analyses du rapport TZ :

### Validation Embeddings
```python
# Cohérence temporelle
tracker.analyze_embedding_evolution(person_id, frames_range)

# Matrices similarité 
tracker.generate_similarity_heatmaps(frame_pairs)

# Robustesse variations
tracker.test_appearance_changes(image_pairs)
```

### Métriques Système
```python
stats = tracker.get_comprehensive_statistics()
# - Taux compensation Kalman
# - Efficacité NMS 
# - Distribution méthodes assignation
# - Longueurs trajectoires
```

## 🎯 Résultats Attendus

Après traitement :
- **Détections JSON** avec IDs persistants et méthodes
- **Trajectoires complètes** pour chaque personne
- **Statistiques validation** : F1-score, variance, compensation
- **Visualisations** : Heatmaps, courbes, trajectoires annotées

### Structure Détection
```json
{
  "person_id": 2,
  "boxes_xyxy": [x1, y1, x2, y2],
  "confidence": 0.85,
  "embedding": [512 dimensions],
  "similarity_score": 0.73,
  "assignment_method": "kalman|embedding|position|new",
  "kalman_predicted": false,
  "missing_frames": 0
}
```

## 🔧 Debug & Optimisation

### Analyse Pipeline
```python
# Analyse détaillée étape par étape
tracker.analyze_detection_pipeline(image_path, frame_idx)

# Debug Kalman spécifique
tracker.debug_kalman_filter(person_id)

# Export analyse complète
tracker.export_pipeline_analysis("analysis.json")
```

### Logs Détaillés
```
🎯 Frame 72: filename.jpg
   🔍 1. Détection YOLO: 4 personnes
   🎯 2. Filtre Kalman: +1 compensation
   🔧 3. NMS (IoU=0.45): -0 éliminées  
   🧠 4. Embeddings: 4 extraits
   🏷️  5. Assignation: 2 Kalman, 1 embedding, 1 nouveau
```

## 📈 Optimisations Implémentées

- **Pipeline séquentiel** : Ordre optimal YOLO→Kalman→NMS→Embeddings
- **Gestion mémoire** : Limitation trajectoires (5000 points)
- **Mode fallback** : Fonctionnement sans modèles ReID
- **Sauvegarde incrémentale** : Protection données

## 📞 Support

```bash
# Auto-diagnostic
python setup.py

# Test minimal  
python main.py --images_dir path --max_frames 5 --verbose

# Vérification logs
cat results/person_tracking.log
```

---

**Auteur** : Lilian VALIN  
**Système** : Pipeline YOLO→Kalman→NMS→ReID optimisé  
**Validation** : Variance 0.00, F1-score 100%, compensation 10%