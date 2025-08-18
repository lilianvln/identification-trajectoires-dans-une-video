#!/usr/bin/env python3
"""
Système Intégré de Suivi de Personnes - Version avec Accumulation des Trajectoires
Combine YOLO v11, ReID embeddings, NMS, compensation et mémoire d'identité
CORRECTION: Préserve et accumule les trajectoires au lieu de les écraser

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
    print("⚠️ Modules models non disponibles - mode dégradé")


class PersonTrackingSystem:
    """
    Système complet de suivi de personnes avec accumulation des trajectoires.
    """

    def __init__(self, yolo_weights_path: str = "yolo11x.pt",
                 device_str: str = "cpu", conf_threshold: float = 0.3,
                 nms_threshold: float = 0.45, similarity_threshold: float = 0.8,
                 memory_path: str = "identity_memory.json",
                 trajectories_path: str = "tracking_results/trajectories.json"):
        """
        Initialise le système de suivi.
        """
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.similarity_threshold = similarity_threshold
        self.memory_path = memory_path
        self.trajectories_path = trajectories_path

        # Chargement des modèles
        print("Chargement des modèles...")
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

        # CORRECTION: Système de trajectoires avec accumulation
        self.trajectories = self._load_existing_trajectories()
        self.colors = {}
        self.trail_length = 50
        self.show_trails = True
        self.show_bboxes = True
        self.show_ids = True

        # Créer le répertoire pour les trajectoires
        os.makedirs(os.path.dirname(self.trajectories_path), exist_ok=True)

        print(f"Système initialisé - Prochain ID: {self.next_person_id}")

    def _load_identity_memory(self) -> Dict:
        """Charge la mémoire d'identité depuis le fichier JSON."""
        if os.path.exists(self.memory_path):
            try:
                with open(self.memory_path, 'r') as f:
                    memory = json.load(f)
                print(f"Mémoire d'identité chargée: {len(memory)} personnes")
                return memory
            except Exception as e:
                print(f"Erreur lors du chargement de la mémoire: {e}")
        return {}

    def _load_existing_trajectories(self) -> defaultdict:
        """
        NOUVEAU: Charge les trajectoires existantes depuis le fichier.
        """
        trajectories = defaultdict(list)

        if os.path.exists(self.trajectories_path):
            try:
                with open(self.trajectories_path, 'r') as f:
                    existing_data = json.load(f)

                # Convertir et charger les trajectoires existantes
                for person_id_str, trajectory in existing_data.items():
                    person_id = int(person_id_str)
                    trajectories[person_id] = trajectory.copy()

                total_points = sum(len(traj) for traj in trajectories.values())
                print(f"📂 Trajectoires existantes chargées:")
                print(f"   - {len(trajectories)} personnes")
                print(f"   - {total_points} points de trajectoire")

                # Afficher la plage de frames existantes
                if total_points > 0:
                    all_frames = []
                    for trajectory in trajectories.values():
                        for point in trajectory:
                            all_frames.append(point['frame'])

                    if all_frames:
                        min_frame = min(all_frames)
                        max_frame = max(all_frames)
                        print(f"   - Plage de frames: {min_frame} → {max_frame}")

            except Exception as e:
                print(f"⚠️  Erreur chargement trajectoires existantes: {e}")
                print("   Démarrage avec trajectoires vides")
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
            print(f"Mémoire d'identité sauvegardée: {len(memory_serializable)} personnes")
        except Exception as e:
            print(f"Erreur lors de la sauvegarde: {e}")

    def _save_trajectories(self):
        """
        CORRECTION: Sauvegarde avec vérification et backup.
        """
        try:
            # Créer le répertoire si nécessaire
            os.makedirs(os.path.dirname(self.trajectories_path), exist_ok=True)

            # Backup de l'ancien fichier si il existe
            if os.path.exists(self.trajectories_path):
                backup_path = f"{self.trajectories_path}.backup"
                shutil.copy2(self.trajectories_path, backup_path)

            # Conversion pour JSON avec statistiques
            trajectories_serializable = {}
            total_points = 0

            for person_id, trajectory in self.trajectories.items():
                trajectories_serializable[str(person_id)] = trajectory
                total_points += len(trajectory)

            # Sauvegarder
            with open(self.trajectories_path, 'w') as f:
                json.dump(trajectories_serializable, f, indent=2)

            print(f"💾 Trajectoires sauvegardées:")
            print(f"   - Fichier: {self.trajectories_path}")
            print(f"   - {len(trajectories_serializable)} personnes")
            print(f"   - {total_points} points total")

            # Afficher la plage de frames
            if total_points > 0:
                all_frames = []
                for trajectory in self.trajectories.values():
                    for point in trajectory:
                        all_frames.append(point['frame'])

                if all_frames:
                    min_frame = min(all_frames)
                    max_frame = max(all_frames)
                    print(f"   - Plage: frames {min_frame} → {max_frame}")

        except Exception as e:
            print(f"❌ Erreur sauvegarde trajectoires: {e}")

    def _get_next_person_id(self) -> int:
        """Determine le prochain ID de personne disponible."""
        if not self.identity_memory:
            return 0
        return max([int(pid) for pid in self.identity_memory.keys()]) + 1

    def _extract_person_embeddings(self, image_path: str) -> List[Dict]:
        """Extrait les embeddings des personnes détectées dans l'image."""
        # Étape 1: Détection YOLO
        results = self.yolo_model(image_path)
        boxes_all = results[0].boxes

        if boxes_all is None:
            return []

        person_boxes = boxes_all[(boxes_all.cls == 0) & (boxes_all.conf > self.conf_threshold)]

        if len(person_boxes) == 0:
            return []

        # Étape 2: Chargement de l'image
        image_pil = Image.open(image_path).convert("RGB")

        # Étape 3: Extraction des boîtes et confidences
        boxes_xyxy = [list(map(int, box.tolist())) for box in person_boxes.xyxy]
        confidences = person_boxes.conf.cpu().numpy().tolist()

        # Étape 4: Crop et transformation des personnes détectées
        crops = self._crop_persons(image_pil, boxes_xyxy)

        # Étape 5: Extraction des embeddings en batch
        embeddings = self._extract_embeddings_batch(crops)

        # Étape 6: Préparation des résultats
        detections = []
        for i in range(len(embeddings)):
            detections.append({
                "temp_id": i,
                "boxes_xyxy": boxes_xyxy[i],
                "confidence": confidences[i],
                "embedding": embeddings[i].cpu().numpy() if hasattr(embeddings[i], 'cpu') else embeddings[i],
                "center": [(boxes_xyxy[i][0] + boxes_xyxy[i][2]) / 2,
                           (boxes_xyxy[i][1] + boxes_xyxy[i][3]) / 2]
            })

        return detections

    def _crop_persons(self, image_pil: Image.Image, boxes_xyxy: List[List[int]]) -> List:
        """Crop les régions de personnes avec padding."""
        crops = []
        for (x1, y1, x2, y2) in boxes_xyxy:
            try:
                h_pad = int(0.1 * (y2 - y1))
                w_pad = int(0.1 * (x2 - x1))
                x1_p = max(x1 - w_pad, 0)
                y1_p = max(y1 - h_pad, 0)
                x2_p = min(x2 + w_pad, image_pil.width)
                y2_p = min(y2 + h_pad, image_pil.height)

                crop = image_pil.crop((x1_p, y1_p, x2_p, y2_p))

                if self.datamanager:
                    crops.append(self.datamanager.transform_te(crop))
                else:
                    # Fallback simple
                    crops.append(np.array(crop))
            except Exception as e:
                print(f"Erreur crop: {e}")
                crops.append(np.random.randn(256, 128, 3))

        return crops

    def _extract_embeddings_batch(self, crops: List) -> List:
        """Extrait les embeddings pour un batch de crops."""
        if not crops:
            return []

        if self.reid_model and hasattr(crops[0], 'to'):
            # Mode ReID complet
            try:
                batch = torch.stack(crops).to(self.device)
                self.reid_model.eval()
                with torch.no_grad():
                    embeddings = self.reid_model(batch)
                    embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
                return [emb for emb in embeddings]
            except Exception as e:
                print(f"Erreur embeddings: {e}")
                return [torch.randn(512) for _ in crops]
        else:
            # Mode fallback - embeddings factices
            return [np.random.randn(512) for _ in crops]

    def _apply_nms(self, detections: List[Dict]) -> List[Dict]:
        """Applique Non-Maximum Suppression pour éliminer les détections redondantes."""
        if not detections:
            return []

        try:
            boxes = torch.tensor([det["boxes_xyxy"] for det in detections], dtype=torch.float32)
            scores = torch.tensor([float(det["confidence"]) for det in detections], dtype=torch.float32)

            keep_indices = nms(boxes, scores, iou_threshold=self.nms_threshold)
            return [detections[i] for i in keep_indices]
        except Exception as e:
            print(f"Erreur NMS: {e}")
            return detections

    def _apply_kalman_compensation(self, detections: List[Dict], frame_idx: int) -> List[Dict]:
        """Applique la compensation Kalman pour les personnes manquantes."""
        if not self.previous_frame_data or len(self.frame_history) < 2:
            return detections

        compensated_detections = detections.copy()
        current_centers = [det['center'] for det in detections]

        for prev_det in self.previous_frame_data:
            if 'person_id' not in prev_det:
                continue

            prev_center = prev_det['center']

            min_distance = float('inf')
            for curr_center in current_centers:
                distance = np.sqrt((prev_center[0] - curr_center[0]) ** 2 +
                                   (prev_center[1] - curr_center[1]) ** 2)
                min_distance = min(min_distance, distance)

            if len(current_centers) == 0 or min_distance > 100:
                print(f"Compensation ajoutée pour personne {prev_det['person_id']}")

                width = prev_det['boxes_xyxy'][2] - prev_det['boxes_xyxy'][0]
                height = prev_det['boxes_xyxy'][3] - prev_det['boxes_xyxy'][1]

                compensated_boxes = [
                    prev_center[0] - width / 2,
                    prev_center[1] - height / 2,
                    prev_center[0] + width / 2,
                    prev_center[1] + height / 2
                ]

                compensated_detection = {
                    'person_id': prev_det['person_id'],
                    'boxes_xyxy': compensated_boxes,
                    'confidence': 0.6,
                    'embedding': prev_det['embedding'],
                    'center': prev_center,
                    'method': 'kalman_compensation'
                }

                compensated_detections.append(compensated_detection)

        return compensated_detections

    def _resolve_id_conflicts(self, detections: List[Dict]) -> List[Dict]:
        """Résout les conflits d'IDs."""
        if not detections:
            return detections

        id_groups = defaultdict(list)
        for i, detection in enumerate(detections):
            if 'person_id' in detection:
                id_groups[detection['person_id']].append((i, detection))

        resolved_detections = detections.copy()

        for person_id, detection_list in id_groups.items():
            if len(detection_list) > 1:
                print(f"⚠️  Conflit détecté pour l'ID {person_id}: {len(detection_list)} détections")

                detection_list.sort(key=lambda x: x[1]['confidence'], reverse=True)

                best_idx, best_detection = detection_list[0]
                print(f"   ✅ ID {person_id} gardé pour la détection avec confiance {best_detection['confidence']:.3f}")

                for idx, (det_idx, detection) in enumerate(detection_list[1:], 1):
                    old_id = detection['person_id']
                    new_id = self.next_person_id
                    self.next_person_id += 1

                    resolved_detections[det_idx]['person_id'] = new_id
                    resolved_detections[det_idx]['identification_method'] = "conflict_resolution"
                    resolved_detections[det_idx]['original_conflicted_id'] = old_id

                    print(f"   🔄 Nouveau ID {new_id} assigné (anciennement {old_id})")

        return resolved_detections

    def _assign_person_ids(self, detections: List[Dict], frame_idx: int) -> List[Dict]:
        """Assigne les IDs de personnes."""
        identified_detections = []

        for detection in detections:
            if 'person_id' in detection:
                identified_detections.append(detection)
                continue

            embedding = detection['embedding']
            best_id = None
            best_similarity = 0
            identification_method = "new"

            # Comparaison avec la mémoire d'identité
            for person_id, memory_data in self.identity_memory.items():
                memory_embedding = np.array(memory_data['embedding_avg'])
                try:
                    similarity = cosine_similarity([embedding], [memory_embedding])[0][0]
                except:
                    similarity = 0.0

                if similarity > best_similarity and similarity > self.similarity_threshold:
                    best_similarity = similarity
                    best_id = int(person_id)
                    identification_method = "memory"

            # Comparaison avec la frame précédente
            if self.previous_frame_data and best_similarity < 0.95:
                for prev_det in self.previous_frame_data:
                    if 'person_id' not in prev_det:
                        continue

                    prev_embedding = prev_det['embedding']
                    try:
                        similarity = cosine_similarity([embedding], [prev_embedding])[0][0]
                    except:
                        similarity = 0.0

                    if similarity > best_similarity and similarity > self.similarity_threshold:
                        best_similarity = similarity
                        best_id = prev_det['person_id']
                        identification_method = "previous_frame"

            # Assignation de l'ID
            if best_id is not None:
                detection['person_id'] = best_id
                detection['similarity_score'] = best_similarity
                detection['identification_method'] = identification_method
                print(
                    f"Personne {best_id} identifiée (similarité: {best_similarity:.3f}, méthode: {identification_method})")
            else:
                detection['person_id'] = self.next_person_id
                detection['similarity_score'] = 0.0
                detection['identification_method'] = "new"
                print(f"Nouvelle personne détectée: ID {self.next_person_id}")
                self.next_person_id += 1

            identified_detections.append(detection)

        identified_detections = self._resolve_id_conflicts(identified_detections)
        return identified_detections

    def _update_final_identities(self, detections: List[Dict], frame_idx: int):
        """Met à jour la mémoire d'identité avec les détections finales."""
        for detection in detections:
            person_id = detection['person_id']
            embedding = detection['embedding']
            self._update_identity_memory(person_id, embedding, frame_idx)
        print(f"Mémoire d'identité mise à jour pour {len(detections)} personnes")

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
        """
        CORRECTION: Met à jour les trajectoires en AJOUTANT les nouveaux points.
        """
        for det in detections:
            person_id = det['person_id']
            center_x, center_y = det['center']

            # Créer le point de trajectoire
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
                'timestamp': time.time()
            }

            # CORRECTION: Vérifier si le point existe déjà pour éviter les doublons
            existing_frames = [p['frame'] for p in self.trajectories[person_id]]

            if frame_idx not in existing_frames:
                # Ajouter le nouveau point
                self.trajectories[person_id].append(trajectory_point)

                # Garder les trajectoires triées par frame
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

    def process_frame_with_trajectory_check(self, image_path: str, frame_idx: int,
                                            save_results: bool = True, output_dir: str = "results") -> List[Dict]:
        """
        NOUVEAU: Traitement avec vérification des trajectoires.
        """
        print(f"\n=== Frame {frame_idx}: {os.path.basename(image_path)} ===")

        # Vérifier si cette frame a déjà été traitée
        processed_frames = set()
        for trajectory in self.trajectories.values():
            for point in trajectory:
                processed_frames.add(point['frame'])

        if frame_idx in processed_frames:
            print(f"⚠️  Frame {frame_idx} déjà traitée - mise à jour...")
        else:
            print(f"✨ Nouvelle frame {frame_idx}")

        # Traitement normal
        detections = self._extract_person_embeddings(image_path)
        print(f"1. Détections initiales: {len(detections)}")

        detections = self._apply_nms(detections)
        print(f"2. Après NMS: {len(detections)}")

        detections = self._apply_kalman_compensation(detections, frame_idx)
        print(f"3. Après compensation: {len(detections)}")

        detections = self._assign_person_ids(detections, frame_idx)
        print(f"4. Après assignation: {len(detections)}")

        # Mise à jour de la mémoire d'identité
        self._update_final_identities(detections, frame_idx)

        # Sauvegarde
        if save_results:
            self._save_frame_results(detections, frame_idx, output_dir)
            self._save_identity_memory()

        # CORRECTION: Mise à jour des trajectoires avec vérification
        print("5. Mise à jour des trajectoires...")
        trajectories_before = sum(len(traj) for traj in self.trajectories.values())

        self._update_trajectories(detections, frame_idx, image_path)

        trajectories_after = sum(len(traj) for traj in self.trajectories.values())
        new_points = trajectories_after - trajectories_before

        print(f"   Points de trajectoire: {trajectories_before} → {trajectories_after} (+{new_points})")

        # Sauvegarde des trajectoires
        if save_results:
            self._save_trajectories()

        # Mise à jour de l'historique
        self.previous_frame_data = detections.copy()
        self.frame_history.append({
            'frame_idx': frame_idx,
            'detections': detections.copy()
        })

        if len(self.frame_history) > 10:
            self.frame_history = self.frame_history[-10:]

        print(f"✅ Frame {frame_idx} traitée: {len(detections)} personnes")

        return detections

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
                'original_conflicted_id': det.get('original_conflicted_id', None)
            }
            json_detections.append(json_det)

        # chemin complet du fichier
        output_file = os.path.join(output_dir, f"frame_{frame_idx:06d}.json")

        # s’assurer que le dossier existe
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        # écrire le fichier JSON
        with open(output_file, 'w') as f:
            json.dump({
                'frame_idx': frame_idx,
                'detections': json_detections
            }, f, indent=2)

    def get_trajectory_statistics(self) -> Dict:
        """Statistiques détaillées des trajectoires."""
        stats = {
            'total_persons_tracked': len(self.trajectories),
            'trajectory_lengths': {},
            'total_points': 0,
            'average_trajectory_length': 0,
            'frame_range': None,
            'persons_by_frame_count': {}
        }

        all_frames = []
        frame_counts = defaultdict(int)

        for person_id, trajectory in self.trajectories.items():
            length = len(trajectory)
            stats['trajectory_lengths'][person_id] = length
            stats['total_points'] += length

            for point in trajectory:
                frame = point['frame']
                all_frames.append(frame)
                frame_counts[length] += 1

        if self.trajectories:
            stats['average_trajectory_length'] = stats['total_points'] / len(self.trajectories)

        if all_frames:
            stats['frame_range'] = (min(all_frames), max(all_frames))

        for length, count in frame_counts.items():
            stats['persons_by_frame_count'][length] = count

        return stats

    def get_statistics(self):
        """Retourne les statistiques du système."""
        trajectory_stats = self.get_trajectory_statistics()
        return {
            'total_persons_in_memory': len(self.identity_memory),
            'next_person_id': self.next_person_id,
            'frames_processed': len(self.frame_history),
            'memory_file': self.memory_path,
            'trajectories_file': self.trajectories_path,
            'total_persons_tracked': trajectory_stats['total_persons_tracked'],
            'total_trajectory_points': trajectory_stats['total_points'],
            'frame_range': trajectory_stats['frame_range']
        }


# Fonctions utilitaires pour compatibilité
def load_embeddings_from_json(file_path: str) -> List[Dict]:
    """Charge les embeddings depuis un fichier JSON."""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)

        if isinstance(data, dict) and "detections" in data:
            detections = data["detections"]
        elif isinstance(data, dict) and "persons" in data:
            detections = data["persons"]
        elif isinstance(data, list):
            detections = data
        else:
            return []

        results = []
        for detection in detections:
            try:
                result = {
                    "id": detection.get("person_id", detection.get("id")),
                    "boxes_xyxy": np.array(detection["boxes_xyxy"]),
                    "confidence": float(detection.get("confidence", 0.0)),
                    "embedding": np.array(detection.get("embedding", np.random.randn(512)))
                }
                results.append(result)
            except Exception as e:
                print(f"Erreur traitement détection: {e}")
                continue

        return results
    except Exception as e:
        print(f"Erreur chargement {file_path}: {e}")
        return []


def repair_trajectories_file(trajectories_path: str):
    """Fonction utilitaire pour réparer un fichier de trajectoires corrompu."""
    print(f"🔧 Réparation du fichier: {trajectories_path}")

    if not os.path.exists(trajectories_path):
        print("❌ Fichier introuvable")
        return

    try:
        # Créer une sauvegarde
        backup_path = f"{trajectories_path}.repair_backup"
        shutil.copy2(trajectories_path, backup_path)
        print(f"💾 Backup créé: {backup_path}")

        # Charger et analyser
        with open(trajectories_path, 'r') as f:
            data = json.load(f)

        print(f"📊 Analyse du fichier:")
        print(f"   Personnes: {len(data)}")

        repaired_data = {}
        total_points = 0

        for person_id, trajectory in data.items():
            if isinstance(trajectory, list) and trajectory:
                # Trier par frame
                trajectory.sort(key=lambda x: x.get('frame', 0))

                # Supprimer les doublons de frame
                seen_frames = set()
                cleaned_trajectory = []

                for point in trajectory:
                    frame = point.get('frame')
                    if frame not in seen_frames:
                        seen_frames.add(frame)
                        cleaned_trajectory.append(point)

                repaired_data[person_id] = cleaned_trajectory
                total_points += len(cleaned_trajectory)

                print(f"   Personne {person_id}: {len(trajectory)} → {len(cleaned_trajectory)} points")

        # Sauvegarder la version réparée
        with open(trajectories_path, 'w') as f:
            json.dump(repaired_data, f, indent=2)

        print(f"✅ Réparation terminée: {total_points} points au total")

    except Exception as e:
        print(f"❌ Erreur réparation: {e}")


# Classe de visualisation complète
class TrajectoryVisualizer:
    """Visualiseur avancé pour les trajectoires avec OpenCV."""

    def __init__(self, tracking_system: PersonTrackingSystem):
        self.tracker = tracking_system
        self.window_name = "Person Tracking - Trajectoires Accumulées"

    def visualize_detections_realtime(self, image_path: str, detections: List[Dict], frame_idx: int = 0):
        """Visualise les détections en temps réel avec OpenCV et trajectoires."""
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Erreur: impossible de charger {image_path}")
            return -1

        # D'abord dessiner toutes les trajectoires (en arrière-plan)
        if self.tracker.show_trails:
            for person_id in self.tracker.trajectories.keys():
                self._draw_trajectory_trail(frame, person_id, frame_idx)

        # Configuration des couleurs selon le mode de détection
        colors_bgr = {
            'detection': (0, 255, 0),  # Vert
            'kalman_compensation': (0, 165, 255),  # Orange
            'interpolation': (255, 0, 255)  # Magenta
        }

        # Configuration des couleurs selon la méthode d'identification
        id_method_colors = {
            'memory': (255, 0, 0),  # Bleu
            'previous_frame': (255, 255, 0),  # Cyan
            'new': (0, 0, 255),  # Rouge
            'conflict_resolution': (128, 0, 128)  # Violet
        }

        # Puis dessiner les bounding boxes actuelles (au premier plan)
        if self.tracker.show_bboxes:
            for det in detections:
                x1, y1, x2, y2 = map(int, det['boxes_xyxy'])
                person_id = det['person_id']
                confidence = det['confidence']
                method = det.get('method', 'detection')
                sim_score = det.get('similarity_score', 0.0)
                id_method = det.get('identification_method', 'unknown')

                # Couleur unique pour cette personne
                person_color = self._get_color_for_person(person_id)

                # Couleur du rectangle selon le mode de détection
                if method in colors_bgr:
                    rect_color = colors_bgr[method]
                else:
                    rect_color = person_color

                # Épaisseur selon le type
                thickness = 3 if method == 'kalman_compensation' else 2

                # Style de ligne selon le type
                if method == 'kalman_compensation':
                    self._draw_dashed_rectangle(frame, (x1, y1), (x2, y2), rect_color, thickness)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), rect_color, thickness)

                if self.tracker.show_ids:
                    # Couleur du texte selon la méthode d'identification
                    text_color = id_method_colors.get(id_method, (255, 255, 255))

                    # Label principal avec ID
                    main_label = f"ID:{person_id}"

                    # Position du texte
                    label_y = y1 - 10 if y1 - 10 > 10 else y1 + 25

                    # Background du label principal
                    label_size = cv2.getTextSize(main_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(frame, (x1, label_y - label_size[1] - 5),
                                  (x1 + label_size[0] + 5, label_y + 5), (0, 0, 0), -1)

                    # Texte principal
                    cv2.putText(frame, main_label, (x1, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)

                    # Label secondaire avec confiance et similarité
                    if sim_score > 0:
                        second_label = f"C:{confidence:.2f} S:{sim_score:.2f}"
                    else:
                        second_label = f"C:{confidence:.2f}"

                    # Position du texte secondaire
                    second_y = label_y + 20
                    if second_y + 15 > frame.shape[0]:
                        second_y = y1 - 35

                    # Background du label secondaire
                    second_size = cv2.getTextSize(second_label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                    cv2.rectangle(frame, (x1, second_y - second_size[1] - 3),
                                  (x1 + second_size[0] + 3, second_y + 3), (50, 50, 50), -1)

                    # Texte secondaire
                    cv2.putText(frame, second_label, (x1, second_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                    # Indicateur de conflit résolu
                    if 'original_conflicted_id' in det:
                        conflict_label = f"(was {det['original_conflicted_id']})"
                        conflict_y = second_y + 15
                        cv2.putText(frame, conflict_label, (x1, conflict_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128, 0, 128), 1)

                # Indicateur du mode de détection (petit carré coloré)
                indicator_size = 8
                cv2.rectangle(frame, (x2 - indicator_size, y1),
                              (x2, y1 + indicator_size), rect_color, -1)

        # Informations générales en haut à gauche
        self._draw_info_panel(frame, image_path, detections, frame_idx)

        # Légende et contrôles en bas
        self._draw_controls_help(frame)

        # Afficher la frame
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        except AttributeError:
            cv2.namedWindow(self.window_name)

        cv2.imshow(self.window_name, frame)

        # Attendre une touche (1ms pour permettre l'affichage)
        key = cv2.waitKey(1) & 0xFF
        return key

    def _get_color_for_person(self, person_id: int) -> tuple:
        """Génère une couleur unique pour chaque personne."""
        if person_id not in self.tracker.colors:
            np.random.seed(person_id)
            color = tuple(map(int, np.random.randint(50, 255, 3)))
            self.tracker.colors[person_id] = color
        return self.tracker.colors[person_id]

    def _draw_trajectory_trail(self, frame: np.ndarray, person_id: int, current_frame: int):
        """Dessine la traînée de trajectoire pour une personne."""
        if not self.tracker.show_trails or person_id not in self.tracker.trajectories:
            return

        trajectory = self.tracker.trajectories[person_id]
        if len(trajectory) < 2:
            return

        # Filtrer les points jusqu'à la frame actuelle
        trail_points = []
        for point in trajectory:
            if point['frame'] <= current_frame:
                trail_points.append((int(point['center_x']), int(point['center_y'])))
            else:
                break

        # Garder seulement les derniers points
        trail_points = trail_points[-self.tracker.trail_length:]

        if len(trail_points) < 2:
            return

        color = self._get_color_for_person(person_id)

        # Dessiner les lignes avec transparence progressive
        for i in range(1, len(trail_points)):
            alpha = i / len(trail_points)
            thickness = max(1, int(3 * alpha))
            trail_color = tuple(int(c * (0.3 + 0.7 * alpha)) for c in color)
            cv2.line(frame, trail_points[i - 1], trail_points[i], trail_color, thickness)

        # Point actuel plus visible
        if trail_points:
            cv2.circle(frame, trail_points[-1], 4, color, -1)
            cv2.circle(frame, trail_points[-1], 4, (255, 255, 255), 1)

    def _draw_info_panel(self, frame: np.ndarray, image_path: str, detections: List[Dict], frame_idx: int):
        """Dessine le panneau d'informations."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (450, 150), (0, 0, 0), -1)
        frame_with_overlay = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        frame[:] = frame_with_overlay[:]

        info_lines = [
            f"Frame {frame_idx}: {os.path.basename(image_path)}",
            f"Detections: {len(detections)}",
            f"Persons in memory: {len(self.tracker.identity_memory)}",
            f"Active trajectories: {len([t for t in self.tracker.trajectories.values() if t])}",
            f"Next person ID: {self.tracker.next_person_id}"
        ]

        # Compter les types de détection
        detection_counts = defaultdict(int)
        method_counts = defaultdict(int)
        for det in detections:
            method = det.get('method', 'detection')
            id_method = det.get('identification_method', 'unknown')
            detection_counts[method] += 1
            method_counts[id_method] += 1

        if detection_counts['kalman_compensation'] > 0:
            info_lines.append(f"Compensated: {detection_counts['kalman_compensation']}")

        if method_counts['conflict_resolution'] > 0:
            info_lines.append(f"Conflicts resolved: {method_counts['conflict_resolution']}")

        for i, line in enumerate(info_lines):
            y_pos = 30 + i * 18
            cv2.putText(frame, line, (20, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def _draw_controls_help(self, frame: np.ndarray):
        """Dessine l'aide des contrôles."""
        height, width = frame.shape[:2]

        help_text = [
            "CONTROLES:",
            "ESPACE - Image suivante",
            "Q/ESC - Quitter",
            "T - Trajectoires on/off",
            "B - Bounding boxes on/off",
            "I - IDs on/off",
            "R - Recommencer",
            "P - Image precedente",
            "S - Sauvegarder"
        ]

        max_width = max(len(text) for text in help_text) * 7
        panel_height = len(help_text) * 16 + 20
        start_x = width - max_width - 20
        start_y = height - panel_height - 10

        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (start_x - 10, start_y - 10),
                      (start_x + max_width, start_y + panel_height),
                      (0, 0, 0), -1)
        frame_with_overlay = cv2.addWeighted(frame, 0.8, overlay, 0.2, 0)
        frame[:] = frame_with_overlay[:]

        for i, text in enumerate(help_text):
            color = (0, 255, 255) if i == 0 else (255, 255, 255)
            cv2.putText(frame, text, (start_x, start_y + 15 + i * 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def _draw_dashed_rectangle(self, img, pt1, pt2, color, thickness):
        """Dessine un rectangle en pointillés pour simuler la compensation Kalman."""
        x1, y1 = pt1
        x2, y2 = pt2

        # Ligne du haut
        self._draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness)
        # Ligne du bas
        self._draw_dashed_line(img, (x1, y2), (x2, y2), color, thickness)
        # Ligne de gauche
        self._draw_dashed_line(img, (x1, y1), (x1, y2), color, thickness)
        # Ligne de droite
        self._draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness)

    def _draw_dashed_line(self, img, pt1, pt2, color, thickness, dash_length=10):
        """Dessine une ligne en pointillés."""
        x1, y1 = pt1
        x2, y2 = pt2

        total_length = int(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)

        if total_length == 0:
            return

        num_dashes = total_length // (dash_length * 2)

        for i in range(num_dashes + 1):
            start_ratio = (i * 2 * dash_length) / total_length
            end_ratio = min(((i * 2 + 1) * dash_length) / total_length, 1.0)

            if start_ratio >= 1.0:
                break

            start_x = int(x1 + start_ratio * (x2 - x1))
            start_y = int(y1 + start_ratio * (y2 - y1))
            end_x = int(x1 + end_ratio * (x2 - x1))
            end_y = int(y1 + end_ratio * (y2 - y1))

            cv2.line(img, (start_x, start_y), (end_x, end_y), color, thickness)


# Fonctions utilitaires supplémentaires
def export_trajectories_csv(trajectories: Dict, output_path: str = "tracking_results/trajectories.csv"):
    """Exporte les trajectoires au format CSV."""
    import csv

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', newline='') as csvfile:
        fieldnames = ['person_id', 'frame', 'center_x', 'center_y', 'bbox_x1', 'bbox_y1',
                      'bbox_x2', 'bbox_y2', 'confidence', 'method', 'identification_method',
                      'similarity_score', 'timestamp', 'image_path']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for person_id, trajectory in trajectories.items():
            for point in trajectory:
                row = {
                    'person_id': person_id,
                    'frame': point['frame'],
                    'center_x': point['center_x'],
                    'center_y': point['center_y'],
                    'bbox_x1': point['bbox'][0],
                    'bbox_y1': point['bbox'][1],
                    'bbox_x2': point['bbox'][2],
                    'bbox_y3': point['bbox'][3],
                    'confidence': point['confidence'],
                    'method': point['method'],
                    'identification_method': point['identification_method'],
                    'similarity_score': point['similarity_score'],
                    'timestamp': point['timestamp'],
                    'image_path': point['image_path']
                }
                writer.writerow(row)

    print(f"Trajectoires exportées au format CSV: {output_path}")


def main():
    """Fonction de test et d'exemple."""
    print("🎯 Système de Ré-identification avec Accumulation de Trajectoires")
    print("=" * 70)

    # Test d'import des dépendances
    print("\n📦 Vérification des dépendances...")
    try:
        import torch
        print(f"   ✅ PyTorch: {torch.__version__}")
    except ImportError:
        print("   ❌ PyTorch manquant")

    try:
        from ultralytics import YOLO
        print("   ✅ Ultralytics YOLO")
    except ImportError:
        print("   ❌ Ultralytics manquant")

    try:
        import cv2
        print(f"   ✅ OpenCV: {cv2.__version__}")
    except ImportError:
        print("   ❌ OpenCV manquant")

    if MODELS_AVAILABLE:
        print("   ✅ Modules models disponibles")
    else:
        print("   ⚠️  Modules models non disponibles - mode fallback")

    print("\n✅ Module person_reid_system.py prêt!")
    print("\nUtilisation:")
    print("   from person_reid_system import PersonTrackingSystem")
    print("   tracker = PersonTrackingSystem()")
    print("   detections = tracker.process_frame_with_trajectory_check(image_path, frame_idx)")


if __name__ == "__main__":
    main()