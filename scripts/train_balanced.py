
import sys
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.deepglobe_dataset import DeepGlobeDataset
from src.datasets.degradation import SyntheticDegradation
from src.datasets.balanced_sampler import ClassBalancedPatchSampler
from src.models.da_bpsnet import DA_BPSNet
from src.losses.combined_loss import DABPSNetLoss
from src.training.trainer import Trainer


# ---------------- CONFIGURATION ----------------

TRAIN_MANIFEST = (
    r"D:\DeepGlobe\patches\all_patches\train_patch_manifest.csv"
)

VAL_MANIFEST = (
    r"D:\DeepGlobe\patches\all_patches\validation_patch_manifest.csv"
)

CLASS_WEIGHTS_PATH = (
    PROJECT_ROOT / "outputs" / "metrics" / "class_weights.npy"
)

SEED = 42

MAX_TRAIN_SAMPLES = 512
MAX_VAL_SAMPLES = 128

BATCH_SIZE = 1
EPOCHS = 5

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():

    print("========== DA-BPSNet PIXEL-BALANCED TRAINING ==========")

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.empty_cache()

    # Check required files
    for path in [
        TRAIN_MANIFEST,
        VAL_MANIFEST,
        CLASS_WEIGHTS_PATH
    ]:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # Load datasets
    train_dataset = DeepGlobeDataset(
        TRAIN_MANIFEST,
        augment=True
    )

    val_dataset = DeepGlobeDataset(
        VAL_MANIFEST,
        augment=False
    )

    # Preserve the exact validation subset used in previous experiments.
    rng = np.random.default_rng(SEED)

    _ = rng.choice(
        len(train_dataset),
        size=min(MAX_TRAIN_SAMPLES, len(train_dataset)),
        replace=False
    )

    val_indices = rng.choice(
        len(val_dataset),
        size=min(MAX_VAL_SAMPLES, len(val_dataset)),
        replace=False
    ).tolist()

    val_subset = Subset(
        val_dataset,
        val_indices
    )

    print("Complete training pool:", len(train_dataset))
    print("Training samples per epoch:", MAX_TRAIN_SAMPLES)
    print("Validation samples:", len(val_subset))

    # Pixel-aware sampler
    sampler_builder = ClassBalancedPatchSampler(
        manifest_path=TRAIN_MANIFEST,
        num_samples=MAX_TRAIN_SAMPLES,
        seed=SEED
    )

    train_sampler = sampler_builder.create_sampler()

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    # Class weights
    class_weights = np.load(CLASS_WEIGHTS_PATH)

    print("Class weights:", class_weights)

    # Fresh model
    model = DA_BPSNet(
        num_classes=7,
        pretrained=True
    ).to(device)

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model parameters: {total_params:,}")

    # Same loss configuration as previous experiments
    criterion = DABPSNetLoss(
        class_weights=class_weights,
        dice_weight=1.0,
        restoration_weight=1.0,
        boundary_weight=0.5
    ).to(device)

    # Optimizer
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

    # Synthetic degradation
    degradation = SyntheticDegradation().to(device)

    # Separate experiment directories
    checkpoint_dir = (
        PROJECT_ROOT
        / "checkpoints"
        / "pixel_balanced_experiment"
    )

    log_dir = (
        PROJECT_ROOT
        / "outputs"
        / "logs"
        / "pixel_balanced_experiment"
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        use_amp=True,
        max_grad_norm=1.0
    )

    trainer.set_degradation(degradation)

    print("\nStarting pixel-balanced training...")
    print("Training samples per epoch:", MAX_TRAIN_SAMPLES)
    print("Validation samples:", MAX_VAL_SAMPLES)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = trainer.train(
        epochs=EPOCHS,
        scheduler=scheduler
    )

    print("\n========== PIXEL-BALANCED TRAINING FINISHED ==========")

    if device.type == "cuda":
        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
        )
        print(f"Peak GPU memory: {peak_memory:.2f} GB")

    print("Epochs completed:", len(history))
    print("Best checkpoint:", checkpoint_dir / "best_model.pth")
    print("Training log:", log_dir / "training_log.csv")


if __name__ == "__main__":
    main()
