
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.datasets.deepglobe_dataset import DeepGlobeDataset
from src.datasets.degradation import SyntheticDegradation
from src.models.da_bpsnet import DA_BPSNet
from src.losses.combined_loss import DABPSNetLoss
from src.training.trainer import Trainer


# ---------------- CONFIGURATION ----------------

PROJECT_ROOT = Path(__file__).resolve().parent

TRAIN_MANIFEST = Path(
    r"D:\DeepGlobe\patches\all_patches\train_patch_manifest.csv"
)

VAL_MANIFEST = Path(
    r"D:\DeepGlobe\patches\all_patches\validation_patch_manifest.csv"
)

CLASS_WEIGHTS_PATH = (
    PROJECT_ROOT / "outputs" / "metrics" / "class_weights.npy"
)

EXPERIMENT_NAME = "extended_experiment"

CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints" / EXPERIMENT_NAME
)

LOG_DIR = (
    PROJECT_ROOT / "outputs" / "logs" / EXPERIMENT_NAME
)

SEED = 42

MAX_TRAIN_SAMPLES = 4096
MAX_VAL_SAMPLES = 512

NUM_CLASSES = 7

BATCH_SIZE = 1
EPOCHS = 20

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0
USE_AMP = True


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- VALIDATION ----------------

def validate_configuration():

    required_files = [
        TRAIN_MANIFEST,
        VAL_MANIFEST,
        CLASS_WEIGHTS_PATH
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # Prevent accidental overwriting of previous experiments.
    for directory in [CHECKPOINT_DIR, LOG_DIR]:

        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(
                f"Experiment directory is not empty: {directory}\n"
                "Choose a new EXPERIMENT_NAME or inspect the existing "
                "experiment before running again."
            )


# ---------------- MAIN ----------------

def main():

    print("========== DA-BPSNet EXTENDED EXPERIMENT ==========")

    validate_configuration()
    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.empty_cache()

    # ---------------- DATASETS ----------------

    print("\nLoading datasets...")

    train_dataset = DeepGlobeDataset(
        TRAIN_MANIFEST,
        augment=True
    )

    val_dataset = DeepGlobeDataset(
        VAL_MANIFEST,
        augment=False
    )

    if len(train_dataset) < 1 or len(val_dataset) < 1:
        raise RuntimeError("Dataset is empty.")

    # Reproducible random subsets.
    rng = np.random.default_rng(SEED)

    train_indices = rng.choice(
        len(train_dataset),
        size=min(MAX_TRAIN_SAMPLES, len(train_dataset)),
        replace=False
    ).tolist()

    val_indices = rng.choice(
        len(val_dataset),
        size=min(MAX_VAL_SAMPLES, len(val_dataset)),
        replace=False
    ).tolist()

    train_subset = Subset(
        train_dataset,
        train_indices
    )

    val_subset = Subset(
        val_dataset,
        val_indices
    )

    print("Full training dataset:", len(train_dataset))
    print("Full validation dataset:", len(val_dataset))
    print("Selected training samples:", len(train_subset))
    print("Selected validation samples:", len(val_subset))

    # ---------------- DATALOADERS ----------------

    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    # ---------------- CLASS WEIGHTS ----------------

    class_weights = np.load(CLASS_WEIGHTS_PATH)

    if class_weights.shape != (NUM_CLASSES,):
        raise ValueError(
            f"Expected {NUM_CLASSES} class weights, "
            f"got shape {class_weights.shape}"
        )

    if not np.isfinite(class_weights).all():
        raise ValueError("Class weights contain invalid values.")

    print("\nClass weights:", class_weights)

    # ---------------- MODEL ----------------

    print("\nBuilding DA-BPSNet...")

    model = DA_BPSNet(
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(device)

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model parameters: {total_params:,}")

    # ---------------- LOSS ----------------

    criterion = DABPSNetLoss(
        class_weights=class_weights,
        dice_weight=1.0,
        restoration_weight=1.0,
        boundary_weight=0.5
    ).to(device)

    # ---------------- OPTIMIZER ----------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # ---------------- DEGRADATION ----------------

    degradation = SyntheticDegradation().to(device)

    # ---------------- EXPERIMENT DIRECTORIES ----------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ---------------- TRAINER ----------------

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=CHECKPOINT_DIR,
        log_dir=LOG_DIR,
        use_amp=USE_AMP,
        max_grad_norm=1.0,
        num_classes=NUM_CLASSES
    )

    trainer.set_degradation(degradation)

    # ---------------- TRAINING CONFIGURATION ----------------

    print("\n========== EXPERIMENT CONFIGURATION ==========")

    print("Experiment:", EXPERIMENT_NAME)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Training samples:", MAX_TRAIN_SAMPLES)
    print("Validation samples:", MAX_VAL_SAMPLES)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("AMP:", USE_AMP)
    print("Checkpoint directory:", CHECKPOINT_DIR)
    print("Log directory:", LOG_DIR)

    # ---------------- START TRAINING ----------------

    print("\nStarting extended training...")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = trainer.train(
        epochs=EPOCHS,
        scheduler=scheduler
    )

    # ---------------- RESULTS ----------------

    print("\n========== TRAINING FINISHED ==========")

    if device.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

        print(f"Peak GPU memory: {peak_memory:.2f} GB")

    print("Epochs completed:", len(history))

    print(
        "Best checkpoint:",
        CHECKPOINT_DIR / "best_model.pth"
    )

    print(
        "Latest checkpoint:",
        CHECKPOINT_DIR / "latest_model.pth"
    )

    print(
        "Training log:",
        LOG_DIR / "training_log.csv"
    )


if __name__ == "__main__":
    main()
