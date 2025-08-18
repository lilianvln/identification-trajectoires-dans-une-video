#!/usr/bin/env python3
"""
Model Loading Utilities for Person Re-identification System

This module provides functions to load and configure YOLO and TorchReID models
for person detection and re-identification tasks.

Author: Lilian VALIN
Project: Person tracking in meeting videos via embeddings and YOLO-based detection
"""

import torch
import torchreid
from ultralytics import YOLO
from pathlib import Path
from typing import Tuple, Optional


def load_yolo_model(yolo_weights_path: str = "yolo11x.pt", 
                   device_str: str = "cpu") -> Tuple[YOLO, torch.device]:
    """
    Load YOLO model with specified weights and device configuration.

    Args:
        yolo_weights_path: Path to YOLO weights file
        device_str: Device string ("cpu", "cuda", "cuda:0", etc.)

    Returns:
        Tuple of (YOLO model, torch device)
        
    Raises:
        FileNotFoundError: If weights file doesn't exist
        RuntimeError: If device is not available
    """
    # Validate weights file exists
    weights_path = Path(yolo_weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"YOLO weights file not found: {yolo_weights_path}")
    
    # Configure device
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = torch.device("cpu")
    
    try:
        # Load YOLO model
        model_yolo = YOLO(str(weights_path))
        model_yolo = model_yolo.to(device)
        
        print(f"YOLO model loaded successfully on {device}")
        return model_yolo, device
        
    except Exception as e:
        raise RuntimeError(f"Failed to load YOLO model: {e}")


def load_torchreid_model(device_str: str = "cpu", 
                        reid_dataset: str = "market1501",
                        model_name: str = "resnet50",
                        data_root: str = "reid-data",
                        image_height: int = 256,
                        image_width: int = 128) -> Tuple[torch.nn.Module, torchreid.engine.ImageSoftmaxEngine, torchreid.data.ImageDataManager]:
    """
    Load and configure TorchReID model for person re-identification.

    Args:
        device_str: Device string ("cpu", "cuda", "cuda:0", etc.)
        reid_dataset: ReID dataset name (default: "market1501")
        model_name: Model architecture name (default: "resnet50")
        data_root: Root directory for ReID data
        image_height: Input image height for ReID model
        image_width: Input image width for ReID model

    Returns:
        Tuple of (ReID model, engine, data manager)
        
    Raises:
        RuntimeError: If model loading fails
    """
    # Configure device
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = torch.device("cpu")
    
    try:
        # Initialize data manager
        datamanager = torchreid.data.ImageDataManager(
            root=data_root,
            sources=reid_dataset,
            targets=reid_dataset,
            height=image_height,
            width=image_width,
            batch_size_train=32,
            batch_size_test=100,
            transforms=["random_flip", "random_crop"]
        )
        
        # Build ReID model
        model_reid = torchreid.models.build_model(
            name=model_name,
            num_classes=datamanager.num_train_pids,
            loss="softmax",
            pretrained=True
        )
        
        # Move model to device
        model_reid = model_reid.to(device)
        
        # Configure optimizer
        optimizer = torchreid.optim.build_optimizer(
            model_reid,
            optim="adam",
            lr=0.0003
        )
        
        # Configure learning rate scheduler
        scheduler = torchreid.optim.build_lr_scheduler(
            optimizer,
            lr_scheduler="single_step",
            stepsize=20
        )
        
        # Create training engine
        engine = torchreid.engine.ImageSoftmaxEngine(
            datamanager,
            model_reid,
            optimizer=optimizer,
            scheduler=scheduler,
            label_smooth=True
        )
        
        print(f"TorchReID model ({model_name}) loaded successfully on {device}")
        print(f"Dataset: {reid_dataset}, Classes: {datamanager.num_train_pids}")
        
        return model_reid, engine, datamanager
        
    except Exception as e:
        raise RuntimeError(f"Failed to load TorchReID model: {e}")


def get_available_devices() -> list:
    """
    Get list of available computing devices.
    
    Returns:
        List of available device strings
    """
    devices = ["cpu"]
    
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            devices.append(f"cuda:{i}")
            
    return devices


def validate_device_compatibility(device_str: str) -> bool:
    """
    Validate if specified device is available.
    
    Args:
        device_str: Device string to validate
        
    Returns:
        True if device is available, False otherwise
    """
    try:
        device = torch.device(device_str)
        if device.type == "cuda":
            return torch.cuda.is_available()
        return True
    except:
        return False


# Model configuration presets
MODEL_CONFIGS = {
    "lightweight": {
        "yolo_weights": "yolo11n.pt",
        "reid_model": "mobilenetv2_x1_0",
        "image_size": (128, 64)
    },
    "standard": {
        "yolo_weights": "yolo11x.pt", 
        "reid_model": "resnet50",
        "image_size": (256, 128)
    },
    "high_accuracy": {
        "yolo_weights": "yolo11x.pt",
        "reid_model": "osnet_x1_0", 
        "image_size": (384, 192)
    }
}


def load_model_preset(preset_name: str = "standard", 
                     device_str: str = "cpu",
                     yolo_weights_path: Optional[str] = None) -> Tuple[YOLO, torch.nn.Module, torchreid.engine.ImageSoftmaxEngine, torchreid.data.ImageDataManager, torch.device]:
    """
    Load models using predefined configuration presets.
    
    Args:
        preset_name: Configuration preset ("lightweight", "standard", "high_accuracy")
        device_str: Device string
        yolo_weights_path: Optional custom YOLO weights path
        
    Returns:
        Tuple of (YOLO model, ReID model, engine, data manager, device)
    """
    if preset_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown preset: {preset_name}. Available: {list(MODEL_CONFIGS.keys())}")
    
    config = MODEL_CONFIGS[preset_name]
    
    # Load YOLO model
    yolo_path = yolo_weights_path or config["yolo_weights"]
    model_yolo, device = load_yolo_model(yolo_path, device_str)
    
    # Load ReID model
    height, width = config["image_size"]
    model_reid, engine, datamanager = load_torchreid_model(
        device_str=str(device),
        model_name=config["reid_model"],
        image_height=height,
        image_width=width
    )
    
    print(f"Models loaded with '{preset_name}' preset")
    return model_yolo, model_reid, engine, datamanager, device