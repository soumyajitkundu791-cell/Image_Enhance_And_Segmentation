
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.deepglobe_dataset import DeepGlobeDataset
from src.datasets.degradation import SyntheticDegradation
from src.models.da_bpsnet import DA_BPSNet
from src.losses.combined_loss import DABPSNetLoss
from src.training.trainer import Trainer


def main():

    print("========== TRAINER SMOKE TEST ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        print("GPU:", torch.cuda.get_device_name(0))

    train_manifest = (
        r"D:\DeepGlobe\patches\all_patches\train_patch_manifest.csv"
    )

    val_manifest = (
        r"D:\DeepGlobe\patches\all_patches\validation_patch_manifest.csv"
    )

    train_dataset = DeepGlobeDataset(
        train_manifest,
        augment=True
    )

    val_dataset = DeepGlobeDataset(
        val_manifest,
        augment=False
    )

    # Only two samples per split for smoke testing
    train_subset = Subset(train_dataset, [0, 1])
    val_subset = Subset(val_dataset, [0, 1])

    train_loader = DataLoader(
        train_subset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    class_weights = np.load(
        PROJECT_ROOT / "outputs" / "metrics" / "class_weights.npy"
    )

    model = DA_BPSNet(
        num_classes=7,
        pretrained=False
    ).to(device)

    criterion = DABPSNetLoss(
        class_weights=class_weights,
        restoration_weight=1.0,
        boundary_weight=0.5
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    degradation = SyntheticDegradation().to(device)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=PROJECT_ROOT / "outputs" / "smoke_test_checkpoints",
        log_dir=PROJECT_ROOT / "outputs" / "smoke_test_logs",
        use_amp=True
    )

    trainer.set_degradation(degradation)

    history = trainer.train(epochs=1)

    assert len(history) == 1
    assert np.isfinite(history[0]["train"]["total"])
    assert np.isfinite(history[0]["validation"]["total"])

    print("\nGPU memory:")
    if device.type == "cuda":
        print(
            f"Peak allocated: "
            f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB"
        )

    print("\nTRAINER SMOKE TEST PASS")


if __name__ == "__main__":
    main()
