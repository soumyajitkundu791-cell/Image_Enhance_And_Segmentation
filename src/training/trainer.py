
import csv
from pathlib import Path

import torch
from torch.amp import autocast, GradScaler
from tqdm import tqdm


class Trainer:

    def __init__(
        self,
        model,
        criterion,
        optimizer,
        train_loader,
        val_loader,
        device,
        checkpoint_dir="checkpoints",
        log_dir="outputs/logs",
        use_amp=True,
        max_grad_norm=1.0,
        num_classes=7
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(device)
        self.num_classes = num_classes

        self.use_amp = use_amp and self.device.type == "cuda"

        self.scaler = GradScaler(
            "cuda",
            enabled=self.use_amp
        )

        self.max_grad_norm = max_grad_norm

        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)

        self.checkpoint_dir.mkdir(
            parents=True, exist_ok=True
        )
        self.log_dir.mkdir(
            parents=True, exist_ok=True
        )

        self.best_val_miou = float("-inf")
        self.best_val_loss = float("inf")

        self.log_path = self.log_dir / "training_log.csv"

        if not self.log_path.exists():
            with open(self.log_path, "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "train_miou",
                    "val_miou",
                    "train_oa",
                    "val_oa",
                    "restoration_loss",
                    "segmentation_loss",
                    "boundary_loss",
                    "learning_rate"
                ])

    def _run_epoch(self, training=True):

        if training:
            self.model.train()
            loader = self.train_loader
            description = "Training"
        else:
            self.model.eval()
            loader = self.val_loader
            description = "Validation"

        totals = {
            "total": 0.0,
            "restoration": 0.0,
            "segmentation": 0.0,
            "boundary": 0.0
        }

        confusion_matrix = torch.zeros(
            self.num_classes,
            self.num_classes,
            dtype=torch.int64,
            device=self.device
        )

        num_batches = 0

        progress = tqdm(loader, desc=description)

        for clean_images, masks in progress:

            clean_images = clean_images.to(
                self.device,
                non_blocking=True
            )

            masks = masks.to(
                self.device,
                non_blocking=True
            )

            if training:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):

                with autocast(
                    device_type=self.device.type,
                    enabled=self.use_amp
                ):

                    degraded_images = self.degradation(
                        clean_images
                    )

                    outputs = self.model(degraded_images)

                    losses = self.criterion(
                        outputs,
                        clean_images,
                        masks
                    )

                if not torch.isfinite(losses["total"]):
                    raise RuntimeError(
                        "Non-finite loss detected"
                    )

                if training:

                    self.scaler.scale(
                        losses["total"]
                    ).backward()

                    self.scaler.unscale_(
                        self.optimizer
                    )

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.max_grad_norm
                    )

                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            # Segmentation predictions
            predictions = outputs["segmentation"].argmax(dim=1)

            valid = (
                (masks >= 0) &
                (masks < self.num_classes)
            )

            encoded = (
                masks[valid] * self.num_classes
                + predictions[valid]
            )

            confusion_matrix += torch.bincount(
                encoded,
                minlength=self.num_classes ** 2
            ).reshape(
                self.num_classes,
                self.num_classes
            )

            for key in totals:
                totals[key] += losses[key].detach().item()

            num_batches += 1

            progress.set_postfix(
                loss=f"{losses['total'].item():.4f}"
            )

        if num_batches == 0:
            raise RuntimeError("DataLoader returned no batches")

        # Global metrics from the accumulated confusion matrix
        true_positive = torch.diag(confusion_matrix).float()

        actual = confusion_matrix.sum(dim=1).float()
        predicted = confusion_matrix.sum(dim=0).float()

        union = actual + predicted - true_positive

        present_classes = union > 0

        iou = torch.zeros_like(union)
        iou[present_classes] = (
            true_positive[present_classes] /
            union[present_classes]
        )

        miou = iou[present_classes].mean().item()

        total_pixels = confusion_matrix.sum().float()

        oa = (
            true_positive.sum() / total_pixels
        ).item() if total_pixels > 0 else 0.0

        metrics = {
            key: value / num_batches
            for key, value in totals.items()
        }

        metrics["miou"] = miou
        metrics["oa"] = oa

        return metrics

    def set_degradation(self, degradation):
        self.degradation = degradation.to(self.device)

    def train(self, epochs, scheduler=None):

        if not hasattr(self, "degradation"):
            raise RuntimeError(
                "Call set_degradation() before training"
            )

        history = []

        for epoch in range(1, epochs + 1):

            print(
                f"\n========== EPOCH {epoch}/{epochs} =========="
            )

            train_metrics = self._run_epoch(training=True)

            # Keep validation degradation identical across epochs.
            cpu_rng_state = torch.get_rng_state()

            cuda_rng_states = None
            if self.device.type == "cuda":
                cuda_rng_states = torch.cuda.get_rng_state_all()

            torch.manual_seed(12345)

            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(12345)

            try:
                val_metrics = self._run_epoch(training=False)

            finally:
                torch.set_rng_state(cpu_rng_state)

                if cuda_rng_states is not None:
                    torch.cuda.set_rng_state_all(cuda_rng_states)

            # Scheduler uses validation total loss.
            if scheduler is not None:
                scheduler.step(val_metrics["total"])

            # Read LR after scheduler update.
            current_lr = self.optimizer.param_groups[0]["lr"]

            print("\nEpoch results:")
            print(f"Train loss: {train_metrics['total']:.6f}")
            print(f"Val loss:   {val_metrics['total']:.6f}")

            print(f"Train mIoU: {train_metrics['miou']:.6f}")
            print(f"Val mIoU:   {val_metrics['miou']:.6f}")

            print(f"Train OA:   {train_metrics['oa']:.6f}")
            print(f"Val OA:     {val_metrics['oa']:.6f}")

            print(
                f"Restoration: {val_metrics['restoration']:.6f}"
            )
            print(
                f"Segmentation: {val_metrics['segmentation']:.6f}"
            )
            print(
                f"Boundary: {val_metrics['boundary']:.6f}"
            )
            print(f"Learning rate: {current_lr:.8f}")

            history.append({
                "epoch": epoch,
                "train": train_metrics,
                "validation": val_metrics
            })

            with open(self.log_path, "a", newline="") as file:
                writer = csv.writer(file)

                writer.writerow([
                    epoch,
                    train_metrics["total"],
                    val_metrics["total"],
                    train_metrics["miou"],
                    val_metrics["miou"],
                    train_metrics["oa"],
                    val_metrics["oa"],
                    val_metrics["restoration"],
                    val_metrics["segmentation"],
                    val_metrics["boundary"],
                    current_lr
                ])

            # Save best checkpoint based on validation mIoU.
            if val_metrics["miou"] > self.best_val_miou:

                self.best_val_miou = val_metrics["miou"]
                self.best_val_loss = val_metrics["total"]

                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "best_val_miou": self.best_val_miou,
                    "best_val_loss": self.best_val_loss,
                    "validation_metrics": val_metrics,
                    "num_classes": self.num_classes
                }

                torch.save(
                    checkpoint,
                    self.checkpoint_dir / "best_model.pth"
                )

                print("Best mIoU checkpoint saved.")

            # Save latest checkpoint.
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "validation_metrics": val_metrics,
                    "num_classes": self.num_classes
                },
                self.checkpoint_dir / "latest_model.pth"
            )

        return history
