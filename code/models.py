import torch
import torchreid
from ultralytics import YOLO

#------------------------------------------------------------------------------------------------------------------------
# Fonction pour charger les modèles YOLO et TorchReID
#------------------------------------------------------------------------------------------------------------------------
def load_yolo_model(yolo_weights_path="yolo11x.pt", device_str="cpu"):
    """
    Load the YOLO model with the specified weights and device.

    Args:
        yolo_weights_path (str): Path to the YOLO weights file.
        device_str (str): Device string (e.g., "cpu", "cuda:0").

    Returns:
        YOLO: Loaded YOLO model.
    """
    device = torch.device(device_str)
    model_YOLO = YOLO(yolo_weights_path).to(device)
    return model_YOLO, device


#------------------------------------------------------------------------------------------------------------------------
# Fonction pour charger les modèles YOLO et TorchReID
#------------------------------------------------------------------------------------------------------------------------
def load_torchreid_model(device_str="cpu", reid_weights_path="market1501"):
    """
    Load the TorchReID model with the specified device and dataset.

    Args:
        device_str (str): Device string (e.g., "cpu", "cuda:0").
        reid_weights_path (str): Path to the re-identification dataset.

    Returns:
        tuple: Loaded TorchReID model and data manager.
    """
    datamanager = torchreid.data.ImageDataManager(
        root="code/reid-data",
        sources="market1501",
        targets="market1501",
        height=256,
        width=128,
        batch_size_train=32,
        batch_size_test=100,
        transforms=["random_flip", "random_crop"]
    )

    device = torch.device(device_str)

    model_torch = torchreid.models.build_model(
        name="resnet50",
        num_classes=datamanager.num_train_pids,
        loss="softmax",
        pretrained=True
    )

    model_torch = model_torch.to(device)

    optimizer = torchreid.optim.build_optimizer(
        model_torch,
        optim="adam",
        lr=0.0003
    )

    scheduler = torchreid.optim.build_lr_scheduler(
        optimizer,
        lr_scheduler="single_step",
        stepsize=20
    )

    engine = torchreid.engine.ImageSoftmaxEngine(
        datamanager,
        model_torch,
        optimizer=optimizer,
        scheduler=scheduler,
        label_smooth=True
    )

    return model_torch, engine, datamanager