#!/usr/bin/env python3
"""
Système Intégré de Suivi de Personnes - Version Optimisée
Pipeline: YOLO → NMS → Kalman → Embeddings → Assignation ID par similarité
CORRECTIONS: Pipeline optimisé, Kalman fonctionnel, assignation ID par priorité

Author: Lilian VALIN
Project: Suivi d'individus dans des vidéos de réunions
"""

import json
import os
import cv2
import torch
import time
import numpy as np
import shutil
from pathlib import Path
from PIL import Image
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from torchvision.ops import nms
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')

try:
    from models import load_yolo_model, load_torchreid_model

    MODELS_AVAILABLE = True
except ImportError:
    MODELS_AVAILABLE = False
    print("⚠️ Modules models non disponibles")


class KalmanFilter:
    """Filtre de Kalman pour le suivi des positions."""

    def __init__(self):
        # État: [x, y, vx, vy]
        self.state = np.zeros(4)
        self.covariance = np.eye(4) * 1000

        # Matrice de transition (mouvement linéaire)
        self.transition_matrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        # Matrice d'observation (on observe position)
        self.observation_matrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

        # Bruit du processus
        self.process_noise = np.array([
            [0.1, 0, 0, 0],
            [0, 0.1, 0, 0],
            [0, 0, 10, 0],
            [0, 0, 0, 10]
        ])

        # Bruit de mesure
        self.measurement_noise = np.eye(2) * 10

        self.is_initialized = False

    def initialize(self, x, y):
        """Initialise le filtre avec une position."""
        self.state = np.array([x, y, 0, 0])
        self.is_initialized = True

    def predict(self):
        """Prédiction de l'état suivant."""
        if not self.is_initialized:
            return None

        # Prédiction d'état
        self.state = self.transition_matrix @ self.state

        # Prédiction de covariance
        self.covariance = (self.transition_matrix @ self.covariance @
                           self.transition_matrix.T + self.process_noise)

        return self.state[:2]  # Retourner position prédite

    def update(self, measurement):
        """Mise à jour avec une mesure."""
        if not self.is_initialized:
            self.initialize(measurement[0], measurement[1])
            return self.state[:2]

        # Innovation
        innovation = measurement - (self.observation_matrix @ self.state)

        # Covariance d'innovation
        innovation_cov = (self.observation_matrix @ self.covariance @
                          self.observation_matrix.T + self.measurement_noise)

        # Gain de Kalman
        kalman_gain = (self.covariance @ self.observation_matrix.T @
                       np.linalg.inv(innovation_cov))

        # Mise à jour d'état
        self.state = self.state + kalman_gain @ innovation

        # Mise à jour de covariance
        identity = np.eye(4)
        self.covariance = ((identity - kalman_gain @ self.observation_matrix) @
                           self.covariance)

        return self.state[:2]


class PersonTrackingSystem:
    """
    Système complet de suivi de personnes avec pipeline optimisé.
    """

    def __init__(self, yolo_weights_path: str = "yolo11x.pt",
                 device_str: str = "cpu", conf_threshold: float = 0.3, first_nms_threshold: float = 0.3,
                 second_nms_threshold: float = 0.45, similarity_threshold: float = 0.6,
                 output_dir: str = "result/video"):
        """
        Initialise le système de suivi.
        """
        memory_path = os.path.join(output_dir, "identity_memory.json")
        trajectories_path = os.path.join(output_dir, "trajectories.json")

        self.conf_threshold = conf_threshold
        self.first_nms_threshold = first_nms_threshold
        self.second_nms_threshold = second_nms_threshold
        self.similarity_threshold = similarity_threshold
        self.memory_path = memory_path
        self.trajectories_path = trajectories_path

        # Chargement des modèles
        print("🔄 Chargement des modèles...")
        if MODELS_AVAILABLE:
            self.yolo_model, self.device = load_yolo_model(yolo_weights_path, device_str)
            self.reid_model, self.engine, self.datamanager = load_torchreid_model(device_str)
        else:
            # Mode fallback
            from ultralytics import YOLO
            self.yolo_model = YOLO(yolo_weights_path)
            self.device = torch.device(device_str)
            self.reid_model = None
            self.engine = None
            self.datamanager = None

        # État du système
        self.identity_memory = self._load_identity_memory()
        self.previous_frame_data = None
        self.next_person_id = self._get_next_person_id()
        self.frame_history = []

        # Système de trajectoires avec accumulation
        self.trajectories = self._load_existing_trajectories()
        self.colors = {}
        self.trail_length = 50
        self.show_trails = True
        self.show_bboxes = True
        self.show_ids = True

        # Filtres de Kalman pour chaque personne
        self.kalman_filters = {}
        self.missing_frames_count = defaultdict(int)
        self.max_missing_frames = 30

        # Statistiques Kalman
        self.kalman_stats = {
            'predictions_made': 0,
            'updates_made': 0,
            'compensations_added': 0
        }

        # Créer le répertoire pour les trajectoires
        os.makedirs(os.path.dirname(self.trajectories_path), exist_ok=True)

        print(f"✅ Système initialisé - Prochain ID: {self.next_person_id}")

    # Pipeline
    def process_frame(self, image_path: str, frame_idx: int, save_results: bool = True, output_dir: str = "results") -> List[Dict]:
        """
        PIPELINE : YOLO → Kalman → NMS → Embeddings → ID par similarité
        """
        print(f"\n{'=' * 60}")
        print(f"🎯 Frame {frame_idx}: {os.path.basename(image_path)}")
        print(f"{'=' * 60}")

        # Vérifier si cette frame a déjà été traitée
        processed_frames = set()
        for trajectory in self.trajectories.values():
            for point in trajectory:
                processed_frames.add(point['frame'])

        if frame_idx in processed_frames:
            print(f"⚠️  Frame {frame_idx} déjà traitée - retraitement...")

        # PIPELINE

        # Étape 1: Détection YOLO brute
        detections = self._extract_yolo_detections(image_path)
        if not detections:
            print("❌ Aucune détection - fin du traitement")
            return []

        # Étape 2: Filtre de Kalman (compensation personnes manquantes)
        detections = self._apply_kalman_filter(detections, frame_idx)

        # Étape 3: Non-Maximum Suppression
        print("   🔧 Double NMS...")

        # Premier NMS agressif (seuil bas pour supprimer plus)
        detections = self._apply_nms(detections, iou_threshold=self.first_nms_threshold)
        print(f"      → Premier NMS (IoU=0.3): {len(detections)} détections")

        # Second NMS normal
        detections = self._apply_nms(detections, iou_threshold=self.second_nms_threshold)
        print(f"      → Second NMS (IoU=0.45): {len(detections)} détections")
        if not detections:
            print("❌ Toutes détections éliminées par NMS")
            return []

        # Étape 4: Extraction embeddings sur détections finales
        detections = self._extract_embeddings_for_detections(image_path, detections)

        # Étape 5: Assignation IDs par similarité
        detections = self._assign_person_ids_by_similarity(detections)

        # Étape 6: Mise à jour des systèmes
        print("   🔄 6. Mise à jour des systèmes...")

        # Mise à jour filtres Kalman
        self._update_kalman_filters(detections)

        # Mise à jour mémoire d'identité
        self._update_final_identities(detections, frame_idx)

        # Mise à jour trajectoires
        trajectories_before = sum(len(traj) for traj in self.trajectories.values())
        self._update_trajectories(detections, frame_idx, image_path)
        trajectories_after = sum(len(traj) for traj in self.trajectories.values())
        new_points = trajectories_after - trajectories_before

        print(f"      📈 Points trajectoire: {trajectories_before} → {trajectories_after} (+{new_points})")

        # Sauvegarde
        if save_results:
            detections_dir = os.path.join(output_dir, "detections")
            self._save_frame_results(detections, frame_idx, detections_dir)
            self._save_identity_memory()    # Sauvegarder les trajectoires
            trajectories_path = os.path.join(output_dir, "trajectories.json")
            self._save_trajectories_to_file()

        # Mise à jour historique
        self.previous_frame_data = detections.copy()
        self.frame_history.append({
            'frame_idx': frame_idx,
            'detections': detections.copy()
        })

        if len(self.frame_history) > 10:
            self.frame_history = self.frame_history[-10:]

        # Résumé final
        print(f"\n✅ Frame {frame_idx} terminée:")
        print(f"   🔍 {len(detections)} personnes détectées")

        # Statistiques par méthode
        method_counts = defaultdict(int)
        id_method_counts = defaultdict(int)

        for det in detections:
            method_counts[det.get('method', 'detection')] += 1
            id_method_counts[det.get('identification_method', 'unknown')] += 1

        for method, count in method_counts.items():
            print(f"   📊 {method}: {count}")

        for id_method, count in id_method_counts.items():
            print(f"   🏷️  {id_method}: {count}")

        print(f"   🎯 Stats Kalman globales: {self.kalman_stats}")

        return detections

    def _extract_yolo_detections(self, image_path: str) -> List[Dict]:
        """
        Étape 1 - Extraction des détections YOLO brutes.
        """
        print("   🔍 1. Détection YOLO...")

        results = self.yolo_model(image_path)
        boxes_all = results[0].boxes

        if boxes_all is None:
            print("      ❌ Aucune détection")
            return []

        # Filtrer uniquement les personnes avec confiance minimale
        person_boxes = boxes_all[(boxes_all.cls == 0) & (boxes_all.conf > self.conf_threshold)]

        if len(person_boxes) == 0:
            print("      ❌ Aucune personne détectée")
            return []

        # Préparer les détections
        detections = []
        for i, box in enumerate(person_boxes):
            bbox = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf.cpu().numpy())

            detection = {
                "temp_id": i,
                "boxes_xyxy": bbox.tolist(),
                "confidence": confidence,
                "center": [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2],
                "method": "yolo_detection"
            }
            detections.append(detection)

        print(f"      ✅ {len(detections)} détections YOLO")
        return detections

    def _apply_kalman_filter(self, detections: List[Dict], frame_idx: int) -> List[Dict]:
        """
        Étape 2 - Application du filtre de Kalman.
        """
        print("   🎯 2. Filtre de Kalman...")

        if not self.previous_frame_data:
            print("      ⚠️  Première frame - pas de prédiction Kalman")
            return detections

        # Prédictions pour toutes les personnes connues
        predictions = {}
        for person_id, kalman_filter in self.kalman_filters.items():
            predicted_pos = kalman_filter.predict()
            if predicted_pos is not None:
                predictions[person_id] = predicted_pos
                self.kalman_stats['predictions_made'] += 1

        print(f"      📊 {len(predictions)} prédictions Kalman générées")

        # Vérifier quelles personnes sont manquantes
        current_positions = {}
        enhanced_detections = detections.copy()

        # Associer les détections actuelles aux positions prédites
        for detection in detections:
            center = detection['center']
            best_person_id = None
            min_distance = float('inf')

            # Trouver la prédiction la plus proche
            for person_id, predicted_pos in predictions.items():
                distance = np.sqrt((center[0] - predicted_pos[0]) ** 2 +
                                   (center[1] - predicted_pos[1]) ** 2)
                if distance < min_distance and distance < 100:  # Seuil de distance
                    min_distance = distance
                    best_person_id = person_id

            if best_person_id is not None:
                current_positions[best_person_id] = center
                detection['kalman_matched_id'] = best_person_id
                detection['kalman_distance'] = min_distance

        # Ajouter des détections compensées pour les personnes manquantes
        compensated_count = 0
        for person_id, predicted_pos in predictions.items():
            if person_id not in current_positions:
                # Incrémenter le compteur de frames manquantes
                self.missing_frames_count[person_id] += 1

                print(f"      🔍 Personne {person_id} manquante (frame {self.missing_frames_count[person_id]})")

                # Seulement compenser si pas trop de frames manquantes
                if self.missing_frames_count[person_id] <= self.max_missing_frames:
                    # Récupérer les dernières dimensions connues
                    last_detection = None
                    for prev_det in self.previous_frame_data:
                        if prev_det.get('person_id') == person_id:
                            last_detection = prev_det
                            break

                    if last_detection:
                        # Créer une détection compensée
                        width = last_detection['boxes_xyxy'][2] - last_detection['boxes_xyxy'][0]
                        height = last_detection['boxes_xyxy'][3] - last_detection['boxes_xyxy'][1]

                        compensated_bbox = [
                            predicted_pos[0] - width / 2,
                            predicted_pos[1] - height / 2,
                            predicted_pos[0] + width / 2,
                            predicted_pos[1] + height / 2
                        ]

                        compensated_detection = {
                            'person_id': person_id,
                            'boxes_xyxy': compensated_bbox,
                            'confidence': 0.5,  # Confiance réduite
                            'center': predicted_pos.tolist(),
                            'method': 'kalman_compensation',
                            'missing_frames': self.missing_frames_count[person_id],
                            'kalman_predicted': True
                        }

                        enhanced_detections.append(compensated_detection)
                        compensated_count += 1
                        self.kalman_stats['compensations_added'] += 1

                        print(f"      ✅ Compensation Kalman ajoutée pour personne {person_id}")
                else:
                    print(f"      ❌ Personne {person_id} perdue (trop de frames manquantes)")
                    # Nettoyer le filtre de Kalman
                    if person_id in self.kalman_filters:
                        del self.kalman_filters[person_id]
                    del self.missing_frames_count[person_id]
            else:
                # Personne retrouvée, réinitialiser le compteur
                self.missing_frames_count[person_id] = 0

        if compensated_count > 0:
            print(f"      🎯 {compensated_count} détections compensées ajoutées")

        print(f"      📈 Stats Kalman: {self.kalman_stats}")

        return enhanced_detections

    def _apply_nms(self, detections: List[Dict], iou_threshold: float) -> List[Dict]:
        """
        Étape 3 - Application de Non-Maximum Suppression.
        """
        if not detections:
            return []

        print("   🔧 3. Application NMS...")

        try:
            boxes = torch.tensor([det["boxes_xyxy"] for det in detections], dtype=torch.float32)
            scores = torch.tensor([float(det["confidence"]) for det in detections], dtype=torch.float32)

            keep_indices = nms(boxes, scores, iou_threshold=iou_threshold)
            filtered_detections = [detections[i] for i in keep_indices]

            eliminated = len(detections) - len(filtered_detections)
            if eliminated > 0:
                print(f"      ✅ NMS: {eliminated} détections éliminées")
            else:
                print(f"      ✅ NMS: Aucune élimination")

            return filtered_detections

        except Exception as e:
            print(f"      ❌ Erreur NMS: {e}")
            return detections

    def _extract_embeddings_for_detections(self, image_path: str, detections: List[Dict]) -> List[Dict]:
        """
        Étape 5 - Extraction des embeddings sur les détections finales.
        """
        if not detections:
            return []

        print("   🧠 5. Extraction embeddings...")

        # Charger l'image
        image_pil = Image.open(image_path).convert("RGB")

        # Extraire les crops pour toutes les détections (y compris compensées)
        crops = []
        for detection in detections:
            if detection.get('method') == 'kalman_compensation':
                # Pour les détections compensées, utiliser l'embedding précédent si disponible
                detection['embedding'] = detection.get('previous_embedding', np.random.randn(512))
                crops.append(None)  # Placeholder
            else:
                # Crop normal pour les vraies détections
                bbox = detection['boxes_xyxy']
                crop = self._crop_person(image_pil, bbox)
                crops.append(crop)

        # Extraire les embeddings pour les vraies détections
        valid_crops = [crop for crop in crops if crop is not None]
        if valid_crops:
            embeddings = self._extract_embeddings_batch(valid_crops)
        else:
            embeddings = []

        # Assigner les embeddings aux détections
        embedding_idx = 0
        for i, detection in enumerate(detections):
            if crops[i] is not None:  # Vraie détection
                detection['embedding'] = embeddings[embedding_idx]
                embedding_idx += 1
            # Les détections compensées gardent leur embedding assigné précédemment

        print(f"      ✅ {len(valid_crops)} nouveaux embeddings extraits")
        return detections

    def _assign_person_ids_by_similarity(self, detections: List[Dict]) -> List[Dict]:
        """
        Assignation IDs avec filtrage temporel pour éviter les nouveaux IDs parasites
        """
        print("   🏷️  5. Assignation IDs avec filtrage temporel...")

        # Séparer détections déjà identifiées
        already_identified = [det for det in detections if 'person_id' in det]
        to_identify = [det for det in detections if 'person_id' not in det]

        if not to_identify:
            return detections

        # Collecter IDs disponibles (excluant ceux déjà utilisés)
        available_ids = set(int(pid) for pid in self.identity_memory.keys())
        if self.previous_frame_data:
            for prev_det in self.previous_frame_data:
                if 'person_id' in prev_det:
                    available_ids.add(prev_det['person_id'])

        used_ids = {det['person_id'] for det in already_identified}
        available_ids -= used_ids

        # **NOUVEAUTÉ: Filtrage temporel des nouveaux IDs**
        # Vérifier si une détection "nouvelle" correspond à une position récente
        recent_positions = self._get_recent_positions()

        assigned_detections = []
        assigned_detection_indices = set()
        assigned_person_ids = set()

        # Calculer similarités comme avant
        similarity_matrix = []
        for det_idx, detection in enumerate(to_identify):
            embedding = detection['embedding']
            center = detection['center']

            for person_id in available_ids:
                best_similarity = self._get_best_similarity(person_id, embedding)

                # **BONUS: Vérifier proximité temporelle**
                position_bonus = 0
                if person_id in recent_positions:
                    recent_center = recent_positions[person_id]
                    distance = np.sqrt((center[0] - recent_center[0]) ** 2 +
                                       (center[1] - recent_center[1]) ** 2)
                    if distance < 100:  # Seuil de proximité
                        position_bonus = 0.1  # Bonus de similarité

                total_similarity = best_similarity + position_bonus

                if total_similarity > self.similarity_threshold:
                    similarity_matrix.append({
                        'detection_idx': det_idx,
                        'person_id': person_id,
                        'similarity': total_similarity,
                        'position_bonus': position_bonus > 0
                    })

        # Assignation par priorité
        similarity_matrix.sort(key=lambda x: x['similarity'], reverse=True)

        for sim_entry in similarity_matrix:
            det_idx = sim_entry['detection_idx']
            person_id = sim_entry['person_id']

            if det_idx not in assigned_detection_indices and person_id not in assigned_person_ids:
                detection = to_identify[det_idx]
                detection['person_id'] = person_id
                detection['similarity_score'] = sim_entry['similarity']
                detection['position_bonus'] = sim_entry['position_bonus']

                assigned_detections.append(detection)
                assigned_detection_indices.add(det_idx)
                assigned_person_ids.add(person_id)

        # **FILTRAGE: Retarder la création de nouveaux IDs**
        for det_idx, detection in enumerate(to_identify):
            if det_idx not in assigned_detection_indices:
                # Vérifier si cette position était récemment occupée
                center = detection['center']
                nearby_recent_id = self._find_nearby_recent_id(center, recent_positions, max_distance=150)

                if nearby_recent_id and nearby_recent_id not in assigned_person_ids:
                    # Réutiliser l'ID récent au lieu de créer un nouveau
                    detection['person_id'] = nearby_recent_id
                    detection['similarity_score'] = 0.5  # Score modéré
                    detection['identification_method'] = 'temporal_recovery'
                    print(f"         🔄 Récupération temporelle: ID {nearby_recent_id}")
                else:
                    # Créer nouveau ID seulement si vraiment nécessaire
                    detection['person_id'] = self.next_person_id
                    detection['similarity_score'] = 0.0
                    detection['identification_method'] = 'new'
                    print(f"         🆕 Nouveau ID: {self.next_person_id}")
                    self.next_person_id += 1

                assigned_detections.append(detection)

        return already_identified + assigned_detections

    def _get_recent_positions(self) -> Dict[int, List[float]]:
        """Récupère les positions récentes (dernières frames)"""
        recent_positions = {}

        # Positions de la frame précédente
        if self.previous_frame_data:
            for det in self.previous_frame_data:
                if 'person_id' in det:
                    recent_positions[det['person_id']] = det['center']

        # Positions des dernières frames dans l'historique
        for frame_data in self.frame_history[-3:]:  # 3 dernières frames
            for det in frame_data['detections']:
                if 'person_id' in det:
                    recent_positions[det['person_id']] = det['center']

        return recent_positions

    def _find_nearby_recent_id(self, center: List[float], recent_positions: Dict, max_distance: float = 150) -> Optional[int]:
        """Trouve un ID récent proche de cette position"""
        min_distance = float('inf')
        closest_id = None

        for person_id, recent_center in recent_positions.items():
            distance = np.sqrt((center[0] - recent_center[0]) ** 2 +
                               (center[1] - recent_center[1]) ** 2)
            if distance < min_distance and distance <= max_distance:
                min_distance = distance
                closest_id = person_id

        return closest_id

    def _get_best_similarity(self, person_id: int, embedding: np.ndarray) -> float:
        """Calcule la meilleure similarité pour un ID donné"""
        person_id_str = str(person_id)
        best_similarity = 0

        # Mémoire d'identité
        if person_id_str in self.identity_memory:
            memory_embedding = np.array(self.identity_memory[person_id_str]['embedding_avg'])
            try:
                similarity = cosine_similarity([embedding], [memory_embedding])[0][0]
                best_similarity = max(best_similarity, similarity)
            except:
                pass

        # Frame précédente
        if self.previous_frame_data:
            for prev_det in self.previous_frame_data:
                if prev_det.get('person_id') == person_id:
                    try:
                        similarity = cosine_similarity([embedding], [prev_det['embedding']])[0][0]
                        best_similarity = max(best_similarity, similarity)
                    except:
                        pass

        return best_similarity

    # functions loading
    def _load_identity_memory(self) -> Dict:
        """Charge la mémoire d'identité depuis le fichier JSON."""
        if os.path.exists(self.memory_path):
            try:
                with open(self.memory_path, 'r') as f:
                    memory = json.load(f)
                print(f"📂 Mémoire d'identité chargée: {len(memory)} personnes")
                return memory
            except Exception as e:
                print(f"❌ Erreur lors du chargement de la mémoire: {e}")
        return {}

    # functions saving
    def _load_existing_trajectories(self) -> defaultdict:
        """Charge les trajectoires existantes depuis le fichier."""
        trajectories = defaultdict(list)

        if os.path.exists(self.trajectories_path):
            try:
                with open(self.trajectories_path, 'r') as f:
                    existing_data = json.load(f)

                for person_id_str, trajectory in existing_data.items():
                    person_id = int(person_id_str)
                    trajectories[person_id] = trajectory.copy()

                total_points = sum(len(traj) for traj in trajectories.values())
                print(f"📂 Trajectoires existantes chargées:")
                print(f"   - {len(trajectories)} personnes")
                print(f"   - {total_points} points de trajectoire")

            except Exception as e:
                print(f"⚠️  Erreur chargement trajectoires existantes: {e}")
                trajectories = defaultdict(list)
        else:
            print("📝 Aucune trajectoire existante - démarrage à zéro")

        return trajectories

    def _save_identity_memory(self):
        """Sauvegarde la mémoire d'identité dans le fichier JSON."""
        try:
            memory_serializable = {}
            for person_id, data in self.identity_memory.items():
                memory_serializable[person_id] = {
                    'embedding_avg': data['embedding_avg'].tolist() if isinstance(data['embedding_avg'],
                                                                                  np.ndarray) else data[
                        'embedding_avg'],
                    'embedding_count': data['embedding_count'],
                    'last_seen_frame': data.get('last_seen_frame', 0)
                }

            with open(self.memory_path, 'w') as f:
                json.dump(memory_serializable, f, indent=2)
            print(f"💾 Mémoire d'identité sauvegardée: {len(memory_serializable)} personnes")
        except Exception as e:
            print(f"❌ Erreur lors de la sauvegarde: {e}")

    def _save_trajectories_to_file(self):
        """
        Sauvegarde les trajectoires dans un fichier spécifique.

        Args:
            file_path: Chemin du fichier où sauvegarder les trajectoires
        """
        try:
            # Préparer les données sérialisables
            trajectories_serializable = {}
            total_points = 0

            for person_id, trajectory in self.trajectories.items():
                trajectories_serializable[str(person_id)] = trajectory
                total_points += len(trajectory)

            # Sauvegarder au format JSON
            with open(self.trajectories_path, 'w') as f:
                json.dump(trajectories_serializable, f, indent=2)
            print(f"💾 Trajectoires sauvegardé: {len(trajectories_serializable)}")
        except Exception as e:
            print(f"❌ Erreur lors de la sauvegarde: {e}")

    def _save_frame_results(self, detections: List[Dict], frame_idx: int, output_dir: str):
        """Sauvegarde les résultats d'une frame."""
        os.makedirs(output_dir, exist_ok=True)

        json_detections = []
        for det in detections:
            json_det = {
                'person_id': int(det['person_id']),
                'boxes_xyxy': [float(x) for x in det['boxes_xyxy']],
                'confidence': float(det['confidence']),
                'embedding': det['embedding'].tolist() if isinstance(det['embedding'], np.ndarray) else det[
                    'embedding'],
                'similarity_score': float(det.get('similarity_score', 0.0)),
                'identification_method': det.get('identification_method', 'unknown'),
                'method': det.get('method', 'detection'),
                'kalman_predicted': det.get('kalman_predicted', False),
                'missing_frames': det.get('missing_frames', 0),
                'kalman_distance': det.get('kalman_distance', None)
            }
            json_detections.append(json_det)

        output_file = os.path.join(output_dir, f"frame_{frame_idx:06d}.json")
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        with open(output_file, 'w') as f:
            json.dump({
                'frame_idx': frame_idx,
                'detections': json_detections,
                'kalman_stats': self.kalman_stats
            }, f, indent=2)

    # function utilities
    def _get_next_person_id(self) -> int:
        """Determine le prochain ID de personne disponible."""
        if not self.identity_memory:
            return 0
        return max([int(pid) for pid in self.identity_memory.keys()]) + 1

    def _crop_person(self, image_pil: Image.Image, bbox: List[float]) -> Optional[any]:
        """Crop une région de personne avec padding."""
        try:
            x1, y1, x2, y2 = map(int, bbox)

            # Padding
            h_pad = int(0.1 * (y2 - y1))
            w_pad = int(0.1 * (x2 - x1))
            x1_p = max(x1 - w_pad, 0)
            y1_p = max(y1 - h_pad, 0)
            x2_p = min(x2 + w_pad, image_pil.width)
            y2_p = min(y2 + h_pad, image_pil.height)

            crop = image_pil.crop((x1_p, y1_p, x2_p, y2_p))

            if self.datamanager:
                return self.datamanager.transform_te(crop)
            else:
                return np.array(crop)

        except Exception as e:
            print(f"      ❌ Erreur crop: {e}")
            return None

    def _extract_embeddings_batch(self, crops: List) -> List:
        """Extrait les embeddings pour un batch de crops."""
        if not crops:
            return []

        if self.reid_model and hasattr(crops[0], 'to'):
            try:
                batch = torch.stack(crops).to(self.device)
                self.reid_model.eval()
                with torch.no_grad():
                    embeddings = self.reid_model(batch)
                    embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
                return [emb.cpu().numpy() for emb in embeddings]
            except Exception as e:
                print(f"      ❌ Erreur embeddings: {e}")
                return [np.random.randn(512) for _ in crops]
        else:
            return [np.random.randn(512) for _ in crops]

    # functions updates
    def _update_kalman_filters(self, detections: List[Dict]):
        """Met à jour les filtres de Kalman avec les détections finales."""
        for detection in detections:
            person_id = detection['person_id']
            center = detection['center']

            # Créer ou mettre à jour le filtre de Kalman
            if person_id not in self.kalman_filters:
                self.kalman_filters[person_id] = KalmanFilter()
                print(f"      🎯 Nouveau filtre Kalman pour personne {person_id}")

            # Mise à jour avec la position actuelle
            if detection.get('method') != 'kalman_compensation':  # Ne pas mettre à jour avec nos propres prédictions
                updated_pos = self.kalman_filters[person_id].update(np.array(center))
                self.kalman_stats['updates_made'] += 1

                # Sauvegarder l'embedding pour les compensations futures
                detection['previous_embedding'] = detection['embedding']

    def _update_final_identities(self, detections: List[Dict], frame_idx: int):
        """Met à jour la mémoire d'identité avec les détections finales."""
        for detection in detections:
            if detection.get('method') != 'kalman_compensation':  # Ne pas apprendre des compensations
                person_id = detection['person_id']
                embedding = detection['embedding']
                self._update_identity_memory(person_id, embedding, frame_idx)
        print(f"      💾 Mémoire d'identité mise à jour")

    def _update_identity_memory(self, person_id: int, embedding: np.ndarray, frame_idx: int):
        """Met à jour la mémoire d'identité avec un nouvel embedding."""
        person_id_str = str(person_id)

        if person_id_str in self.identity_memory:
            current_avg = np.array(self.identity_memory[person_id_str]['embedding_avg'])
            count = self.identity_memory[person_id_str]['embedding_count']
            new_avg = (current_avg * count + embedding) / (count + 1)

            self.identity_memory[person_id_str].update({
                'embedding_avg': new_avg,
                'embedding_count': count + 1,
                'last_seen_frame': frame_idx
            })
        else:
            self.identity_memory[person_id_str] = {
                'embedding_avg': embedding.copy(),
                'embedding_count': 1,
                'last_seen_frame': frame_idx
            }

    def _update_trajectories(self, detections: List[Dict], frame_idx: int, image_path: str):
        """Met à jour les trajectoires."""
        for det in detections:
            person_id = det['person_id']
            center_x, center_y = det['center']

            trajectory_point = {
                'frame': frame_idx,
                'image_path': image_path,
                'center_x': float(center_x),
                'center_y': float(center_y),
                'bbox': [float(x) for x in det['boxes_xyxy']],
                'confidence': float(det['confidence']),
                'method': det.get('method', 'detection'),
                'identification_method': det.get('identification_method', 'unknown'),
                'similarity_score': float(det.get('similarity_score', 0.0)),
                'timestamp': time.time(),
                'kalman_predicted': det.get('kalman_predicted', False),
                'missing_frames': det.get('missing_frames', 0)
            }

            # Vérifier si le point existe déjà
            existing_frames = [p['frame'] for p in self.trajectories[person_id]]

            if frame_idx not in existing_frames:
                self.trajectories[person_id].append(trajectory_point)
                self.trajectories[person_id].sort(key=lambda x: x['frame'])
            else:
                # Mettre à jour le point existant
                for i, point in enumerate(self.trajectories[person_id]):
                    if point['frame'] == frame_idx:
                        self.trajectories[person_id][i] = trajectory_point
                        break

            # Limiter la longueur pour économiser la mémoire
            max_trajectory_length = 5000
            if len(self.trajectories[person_id]) > max_trajectory_length:
                self.trajectories[person_id] = self.trajectories[person_id][-max_trajectory_length:]

    # functions statistics
    def get_kalman_statistics(self) -> Dict:
        """Retourne les statistiques détaillées du système Kalman."""
        active_filters = len(self.kalman_filters)
        total_missing = sum(self.missing_frames_count.values())

        return {
            'active_kalman_filters': active_filters,
            'total_predictions_made': self.kalman_stats['predictions_made'],
            'total_updates_made': self.kalman_stats['updates_made'],
            'total_compensations_added': self.kalman_stats['compensations_added'],
            'persons_currently_missing': len(self.missing_frames_count),
            'total_missing_frames': total_missing,
            'missing_frames_by_person': dict(self.missing_frames_count),
            'max_missing_frames_threshold': self.max_missing_frames
        }

    def get_trajectory_statistics(self) -> Dict:
        """Statistiques détaillées des trajectoires."""
        stats = {
            'total_persons_tracked': len(self.trajectories),
            'trajectory_lengths': {},
            'total_points': 0,
            'average_trajectory_length': 0,
            'frame_range': None,
            'methods_distribution': defaultdict(int),
            'kalman_compensation_points': 0
        }

        all_frames = []

        for person_id, trajectory in self.trajectories.items():
            length = len(trajectory)
            stats['trajectory_lengths'][person_id] = length
            stats['total_points'] += length

            for point in trajectory:
                frame = point['frame']
                all_frames.append(frame)
                method = point.get('method', 'detection')
                stats['methods_distribution'][method] += 1

                if point.get('kalman_predicted', False):
                    stats['kalman_compensation_points'] += 1

        if self.trajectories:
            stats['average_trajectory_length'] = stats['total_points'] / len(self.trajectories)

        if all_frames:
            stats['frame_range'] = (min(all_frames), max(all_frames))

        return stats

    def get_comprehensive_statistics(self):
        """Retourne toutes les statistiques du système."""
        trajectory_stats = self.get_trajectory_statistics()
        kalman_stats = self.get_kalman_statistics()

        return {
            'system_info': {
                'total_persons_in_memory': len(self.identity_memory),
                'next_person_id': self.next_person_id,
                'frames_processed': len(self.frame_history),
                'memory_file': self.memory_path,
                'trajectories_file': self.trajectories_path
            },
            'trajectory_stats': trajectory_stats,
            'kalman_stats': kalman_stats,
            'thresholds': {
                'confidence_threshold': self.conf_threshold,
                'first_nms_threshold': self.first_nms_threshold,
                'second_nms_threshold': self.second_nms_threshold,
                'similarity_threshold': self.similarity_threshold,
                'max_missing_frames': self.max_missing_frames
            }
        }

    def print_detailed_statistics(self):
        """Affiche des statistiques détaillées formatées."""
        stats = self.get_comprehensive_statistics()

        print(f"\n{'=' * 70}")
        print(f"📊 STATISTIQUES DÉTAILLÉES DU SYSTÈME")
        print(f"{'=' * 70}")

        # Informations système
        sys_info = stats['system_info']
        print(f"\n🖥️  SYSTÈME:")
        print(f"   Personnes en mémoire: {sys_info['total_persons_in_memory']}")
        print(f"   Prochain ID: {sys_info['next_person_id']}")
        print(f"   Frames traitées: {sys_info['frames_processed']}")

        # Statistiques trajectoires
        traj_stats = stats['trajectory_stats']
        print(f"\n🎯 TRAJECTOIRES:")
        print(f"   Personnes trackées: {traj_stats['total_persons_tracked']}")
        print(f"   Points total: {traj_stats['total_points']}")
        print(f"   Longueur moyenne: {traj_stats['average_trajectory_length']:.1f}")

        if traj_stats['frame_range']:
            print(f"   Plage frames: {traj_stats['frame_range'][0]} → {traj_stats['frame_range'][1]}")

        print(f"   Points Kalman: {traj_stats['kalman_compensation_points']}")

        # Distribution des méthodes
        print(f"\n📈 DISTRIBUTION MÉTHODES:")
        for method, count in traj_stats['methods_distribution'].items():
            percentage = (count / traj_stats['total_points']) * 100
            print(f"   {method}: {count} ({percentage:.1f}%)")

        # Statistiques Kalman
        kalman_stats = stats['kalman_stats']
        print(f"\n🎯 FILTRE DE KALMAN:")
        print(f"   Filtres actifs: {kalman_stats['active_kalman_filters']}")
        print(f"   Prédictions totales: {kalman_stats['total_predictions_made']}")
        print(f"   Mises à jour totales: {kalman_stats['total_updates_made']}")
        print(f"   Compensations ajoutées: {kalman_stats['total_compensations_added']}")
        print(f"   Personnes actuellement manquantes: {kalman_stats['persons_currently_missing']}")

        if kalman_stats['missing_frames_by_person']:
            print(f"   Détail frames manquantes:")
            for person_id, missing_count in kalman_stats['missing_frames_by_person'].items():
                print(f"      Personne {person_id}: {missing_count} frames")

        # Seuils
        thresholds = stats['thresholds']
        print(f"\n⚙️  SEUILS:")
        print(f"   Confiance: {thresholds['confidence_threshold']}")
        print(f"   NMS: {thresholds['first_nms_threshold']}, {thresholds['second_nms_threshold']}")
        print(f"   Similarité: {thresholds['similarity_threshold']}")
        print(f"   Max frames manquantes: {thresholds['max_missing_frames']}")

        print(f"\n{'=' * 70}")