
import torch
import torch.nn as nn
import torch.nn.functional as F


class SyntheticDegradation(nn.Module):

    def __init__(
        self,
        noise_prob=0.5,
        blur_prob=0.4,
        brightness_prob=0.4,
        haze_prob=0.3
    ):
        super().__init__()

        self.noise_prob = noise_prob
        self.blur_prob = blur_prob
        self.brightness_prob = brightness_prob
        self.haze_prob = haze_prob

        # Fixed 5x5 Gaussian blur kernel
        kernel = torch.tensor([
            [1,  4,  6,  4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1,  4,  6,  4, 1]
        ], dtype=torch.float32)

        kernel = kernel / kernel.sum()

        self.register_buffer(
            "blur_kernel",
            kernel.view(1, 1, 5, 5)
        )

    def forward(self, images):
        """
        images: clean images [B, 3, H, W], range [0, 1]
        returns: synthetically degraded images [B, 3, H, W]
        """

        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected images with shape [B, 3, H, W]")

        if not torch.is_floating_point(images):
            raise TypeError("Images must be floating-point tensors")

        if images.min() < 0 or images.max() > 1:
            raise ValueError("Input images must be in [0, 1] range")

        degraded = images.clone()
        batch_size = images.shape[0]

        # 1. Gaussian noise
        apply_noise = (
            torch.rand(batch_size, 1, 1, 1, device=images.device)
            < self.noise_prob
        )

        noise_std = torch.empty(
            batch_size, 1, 1, 1, device=images.device
        ).uniform_(0.01, 0.06)

        noise = torch.randn_like(degraded) * noise_std

        noisy = degraded + noise
        degraded = torch.where(apply_noise, noisy, degraded)

        # 2. Gaussian blur
        apply_blur = (
            torch.rand(batch_size, 1, 1, 1, device=images.device)
            < self.blur_prob
        )

        kernel = self.blur_kernel.expand(3, 1, 5, 5)

        blurred = F.conv2d(
            degraded,
            kernel,
            padding=2,
            groups=3
        )

        degraded = torch.where(apply_blur, blurred, degraded)

        # 3. Brightness and contrast variation
        apply_brightness = (
            torch.rand(batch_size, 1, 1, 1, device=images.device)
            < self.brightness_prob
        )

        brightness = torch.empty(
            batch_size, 1, 1, 1, device=images.device
        ).uniform_(-0.15, 0.15)

        contrast = torch.empty(
            batch_size, 1, 1, 1, device=images.device
        ).uniform_(0.7, 1.3)

        mean = degraded.mean(dim=(2, 3), keepdim=True)

        adjusted = (degraded - mean) * contrast + mean + brightness

        degraded = torch.where(
            apply_brightness, adjusted, degraded
        )

        # 4. Simple haze approximation
        apply_haze = (
            torch.rand(batch_size, 1, 1, 1, device=images.device)
            < self.haze_prob
        )

        haze_strength = torch.empty(
            batch_size, 1, 1, 1, device=images.device
        ).uniform_(0.05, 0.25)

        atmospheric_light = 0.85

        hazy = (
            degraded * (1.0 - haze_strength)
            + atmospheric_light * haze_strength
        )

        degraded = torch.where(apply_haze, hazy, degraded)

        return torch.clamp(degraded, 0.0, 1.0)
