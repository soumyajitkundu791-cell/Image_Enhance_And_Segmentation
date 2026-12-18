# DA-BPSNet
### Degradation-Aware Satellite Image Enhancement and Boundary-Preserving Land-Cover Segmentation

DA-BPSNet is a research-oriented deep learning project for satellite image enhancement and multi-class land-cover segmentation using the DeepGlobe 2018 Land Cover Classification dataset.

The project combines a residual image enhancement module, a MobileNetV2-based multi-scale encoder, a skip-connected segmentation decoder, and an auxiliary boundary prediction head.

The objective is to investigate whether jointly learning image enhancement, land-cover segmentation, and boundary prediction can improve satellite image analysis under synthetic image degradation.

> **Research prototype:** The current implementation is experimental. Minority-class segmentation performance remains limited, and boundary-preserving performance has not yet been independently quantified.

---

## 1. Project Overview

Satellite images may contain visual degradations such as noise, blur, brightness variations, and reduced contrast. These degradations can make land-cover classification and boundary identification more challenging.

This project investigates a joint learning framework that includes:

- Residual-based satellite image enhancement.
- Multi-scale feature extraction using MobileNetV2.
- Seven-class land-cover segmentation.
- Auxiliary boundary prediction.
- Synthetic image degradation during training.
- Joint optimization of enhancement, segmentation, and boundary losses.

### Main Components

| Component | Description |
|---|---|
| Enhancement Module | Learns residual corrections to the input image |
| Encoder | Pretrained MobileNetV2 feature extractor |
| Decoder | Multi-scale feature fusion with skip connections |
| Segmentation Head | Predicts seven land-cover classes |
| Boundary Head | Predicts a single-channel boundary map |

---

## 2. Model Architecture

DA-BPSNet consists of four main components.

### 2.1 Residual Enhancement Module

The enhancement module learns a residual correction for the input satellite image.

Its architecture contains:

- A 3×3 convolutional stem.
- 32 feature channels.
- Three residual blocks.
- A final 3×3 convolutional output layer.

Each residual block contains two 3×3 convolutional layers with batch normalization and ReLU activation, followed by a residual connection.

The enhancement operation is:

\[
I_r = \operatorname{clip}(I_d + F_\theta(I_d), 0, 1)
\]

Where:

- \(I_d\) represents the input image.
- \(F_\theta\) represents the learned residual correction.
- \(I_r\) represents the enhanced image.

The final convolution is initialized with zero weights and zero bias. Therefore, the enhancement module initially behaves as an identity mapping.

### 2.2 MobileNetV2 Encoder

The encoder uses the MobileNetV2 architecture from TorchVision.

When pretrained mode is enabled, ImageNet pretrained weights are loaded using `MobileNet_V2_Weights.DEFAULT`.

Four intermediate feature maps are extracted:

| Feature stage | Layer index | Channels |
|---|---:|---:|
| Feature 1 | 3 | 24 |
| Feature 2 | 6 | 32 |
| Feature 3 | 13 | 96 |
| Feature 4 | 18 | 1280 |

ImageNet mean and standard deviation normalization is applied to the enhanced image before encoder feature extraction.

### 2.3 Segmentation Decoder

The decoder progressively upsamples deeper feature maps and combines them with corresponding encoder features using skip connections.

The decoder uses bilinear interpolation and feature concatenation.

| Decoder stage | Input channels | Output channels |
|---|---:|---:|
| conv4 | 1280 | 256 |
| conv3 | 256 + 96 | 128 |
| conv2 | 128 + 32 | 64 |
| conv1 | 64 + 24 | 32 |
| Classifier | 32 | 7 |

Each decoder convolution block contains:

- 3×3 convolution.
- Batch normalization.
- ReLU activation.

The final classifier generates seven-channel segmentation logits at the original input resolution.

### 2.4 Auxiliary Boundary Head

The boundary head receives the 32-channel decoder feature representation.

Its architecture consists of:

- 3×3 convolution: 32 → 32 channels.
- Batch normalization and ReLU.
- 3×3 convolution: 32 → 16 channels.
- Batch normalization and ReLU.
- 1×1 convolution: 16 → 1 channel.

Bilinear interpolation resizes the boundary logits to the original input resolution.

The output is a single-channel boundary logit map.

**Note:** The boundary head provides an auxiliary boundary prediction. Its effectiveness has not been independently established using Boundary F1 or another dedicated boundary evaluation metric.

### 2.5 Model Outputs

The model returns a dictionary containing:

| Output key | Description |
|---|---|
| `enhanced` | Enhanced RGB image |
| `segmentation` | Seven-class segmentation logits |
| `boundary` | Single-channel boundary logits |

The model contains approximately **5.77 million trainable parameters**.

---

## 3. Loss Function

The training framework uses a joint loss objective consisting of image restoration, segmentation, and boundary supervision.

The overall objective is:

\[
L_{\text{total}} =
L_{\text{restoration}} +
L_{\text{segmentation}} +
\lambda_b L_{\text{boundary}}
\]

The segmentation loss combines weighted cross-entropy and Dice loss:

\[
L_{\text{segmentation}} =
L_{\text{CE}} + L_{\text{Dice}}
\]

The implemented objective includes:

- L1 restoration loss.
- Class-weighted cross-entropy loss.
- Dice loss.
- Boundary binary cross-entropy loss.

The boundary loss weight is set to 0.5 in the documented training configuration.

The restoration and Dice loss weights are 1.0.

Class weights are calculated from training mask pixel frequencies to address class imbalance.

---

## 4. Dataset

This project uses the **DeepGlobe 2018 Land Cover Classification dataset**.

The dataset contains 803 original image-mask pairs.

### Dataset Distribution

The original dataset contains:

- 683 images in the training portion.
- 120 images in the held-out test portion.

The 683-image training portion is further divided into training and validation subsets.

| Split | Original images |
|---|---:|
| Training | 546 |
| Validation | 137 |
| Held-out test | 120 |
| **Total** | **803** |

### 4.1 Data Split Integrity

The original image-level splits were checked for overlapping image IDs.

| Split comparison | Overlapping images |
|---|---:|
| Training–Validation | 0 |
| Training–Test | 0 |
| Validation–Test | 0 |

No shared original image IDs were found across the three splits.

This ensures that patches extracted from the same original image are not distributed across different dataset splits, provided the corresponding manifests are used during patch extraction.

### 4.2 Land-Cover Classes

The segmentation task contains seven classes.

| Class ID | Land-cover class | RGB mask color |
|---:|---|---|
| 0 | Urban | (0, 255, 255) |
| 1 | Agriculture | (255, 255, 0) |
| 2 | Rangeland | (255, 0, 255) |
| 3 | Forest | (0, 255, 0) |
| 4 | Water | (0, 0, 255) |
| 5 | Barren | (255, 255, 255) |
| 6 | Unknown | (0, 0, 0) |

### 4.3 Patch Extraction

Images are divided into fixed-size patches.

| Parameter | Value |
|---|---:|
| Patch size | 256 × 256 |
| Patch stride | 224 |
| Overlap | 32 pixels |
| Image patch format | JPEG, quality 95 |
| Mask patch format | PNG |

The patch extraction script aligns the final patch with image boundaries.

Generated patch counts:

| Split | Original images | Patches |
|---|---:|---:|
| Training | 546 | 66,066 |
| Validation | 137 | 16,577 |
| Test | 120 | 14,520 |
| **Total** | **803** | **97,163** |

---

## 5. Dataset Preparation

### 5.1 Required Original Dataset Manifests

Before extracting patches, three original image-level CSV manifests must be prepared.

Required directory:

```text
D:\DeepGlobe\verification\
├── train_manifest.csv
├── validation_manifest.csv
└── test_manifest.csv
```

Each CSV must contain these columns:

```text
image_id
image_path
mask_path
```

The manifests must reference the corresponding original images and segmentation masks.

**Important:** The repository does not currently include a dedicated script for generating these original image-level manifests. They must be prepared separately from the downloaded dataset.

Keep the held-out test images separate from training and validation data.

### 5.2 Extract Patches

Run:

```bash
python scripts/extract_patches.py
```

The script:

1. Reads original images and corresponding masks.
2. Checks that image and mask dimensions match.
3. Converts RGB mask colors into integer class IDs.
4. Extracts 256×256 patches using stride 224.
5. Saves image patches as JPEG and masks as PNG.
6. Generates a CSV manifest for each split.

Generated directory:

```text
D:\DeepGlobe\patches\all_patches\
├── train\
│   ├── images\
│   └── masks\
├── validation\
│   ├── images\
│   └── masks\
├── test\
│   ├── images\
│   └── masks\
├── train_patch_manifest.csv
├── validation_patch_manifest.csv
└── test_patch_manifest.csv
```

Each patch manifest contains:

```text
patch_id
image_id
image_path
mask_path
split
x
y
```

### 5.3 Verify Extracted Patches

Run:

```bash
python scripts/verify_patches.py
```

The verification script checks:

- Duplicate patch IDs.
- Missing image and mask files.
- Sampled patch dimensions.
- Valid segmentation class IDs.

It checks 30 randomly sampled patches per split for dimensions and class validity, using a fixed random seed.

**Limitation:** This is a sampled verification, not a complete pixel-level validation of every generated patch.

### 5.4 Calculate Class Weights

Run:

```bash
python scripts/calculate_class_weights.py
```

Class weights are calculated using inverse square-root pixel frequency:

\[
w_c = \frac{1}{\sqrt{f_c}}
\]

Where \(f_c\) is the pixel frequency of class \(c\).

The calculation:

1. Uses training patch masks only.
2. Calculates pixel frequencies for all seven classes.
3. Applies a maximum cap of 5.0 to raw weights.
4. Normalizes the resulting weights to a mean of 1.0.
5. Saves the weights as a NumPy array.

Output:

```text
outputs/metrics/class_weights.npy
```

Validation and test masks are not used for class-weight calculation.

---

## 6. Repository Structure

```text
DA-BPSNet/
│
├── checkpoints/
│
├── configs/
│
├── data/
│
├── docs/
│
├── notebooks/
│
├── outputs/
│
├── scripts/
│   ├── analyze_patch_distribution.py
│   ├── calculate_class_weights.py
│   ├── compare_validation.py
│   ├── diagnose_mixed_patches.py
│   ├── diagnose_model_gradients.py
│   ├── diagnose_train_predictions.py
│   ├── evaluate_test.py
│   ├── evaluate_validation.py
│   ├── extract_patches.py
│   ├── select_diagnostic_patches.py
│   ├── test_balanced_sampler.py
│   ├── test_dataset.py
│   ├── test_degradation.py
│   ├── test_loss.py
│   ├── test_model.py
│   ├── test_trainer.py
│   ├── train_balanced.py
│   └── verify_patches.py
│
├── src/
│   ├── datasets/
│   │   ├── balanced_sampler.py
│   │   ├── deepglobe_dataset.py
│   │   └── degradation.py
│   │
│   ├── losses/
│   │   ├── boundary_loss.py
│   │   ├── boundary_targets.py
│   │   ├── combined_loss.py
│   │   └── segmentation_loss.py
│   │
│   ├── models/
│   │   ├── boundary.py
│   │   ├── da_bpsnet.py
│   │   ├── decoder.py
│   │   ├── encoder.py
│   │   └── enhancement.py
│   │
│   └── training/
│       ├── __init__.py
│       └── trainer.py
│
├── .gitignore
├── config.py
├── evaluate.py
├── README.md
├── requirements.txt
├── train.py
└── .git/
```

Some directories are reserved for project artifacts and may be empty in the current repository.

---

## 7. Installation

### 7.1 Clone the Repository

```bash
git clone https://github.com/Krishna-007-ninja/DA-BPSNet.git
cd DA-BPSNet
```

### 7.2 Create a Virtual Environment

For Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 7.3 Install Dependencies

```bash
pip install -r requirements.txt
```

The `requirements.txt` file contains:

```text
numpy==2.5.4
pandas==3.1.2
opencv-python==5.1.0.95
Pillow==13.0.0
matplotlib==3.11.2
scikit-learn==1.10.0
tqdm==4.70.2
```




### 7.4 Install PyTorch and TorchVision

PyTorch and TorchVision are installed separately because their compatible builds depend on the operating system and CUDA environment.

The development environment used for this project was:

```text
PyTorch: 2.14.1+cu126
TorchVision: 0.29.1+cu126
CUDA available: True
GPU: NVIDIA GeForce RTX 3050 Laptop GPU
```

Install a compatible PyTorch and TorchVision build using the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

Verify the installation:

```python
import torch
import torchvision

print("PyTorch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### 7.4 Install PyTorch and TorchVision

For the tested CUDA 12.6 environment, install PyTorch and TorchVision using:

```bash
pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu126
```

For CPU-only systems or other CUDA versions, use the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

### 7.5 Verify Installation

```python
import torch
import torchvision

print("PyTorch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```




---

## 8. Training

The root-level `train.py` runs the extended training experiment.

### Extended Training Configuration

| Parameter | Value |
|---|---:|
| Experiment name | extended_experiment |
| Epochs | 20 |
| Maximum training samples per epoch | 4,096 |
| Maximum validation samples | 512 |
| Batch size | 1 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Random seed | 42 |
| Mixed precision | Enabled |
| Number of classes | 7 |
| Data loader workers | 0 |

Run:

```bash
python train.py
```

The script uses the following dataset manifests:

```text
D:\DeepGlobe\patches\all_patches\train_patch_manifest.csv
D:\DeepGlobe\patches\all_patches\validation_patch_manifest.csv
```

It also requires the calculated class weights:

```text
outputs/metrics/class_weights.npy
```

The experiment saves checkpoints under:

```text
checkpoints/extended_experiment/
```

Training logs are stored under:

```text
outputs/logs/extended_experiment/
```

**Important implementation details:**

- The root `train.py` defines its own experiment configuration.
- It does not automatically use the settings defined in `config.py`.
- It uses a sampled subset of the available training and validation patches.
- The script prevents accidental overwriting of existing non-empty checkpoint and log directories.

The repository also includes a separate balanced training script:

```text
scripts/train_balanced.py
```

The exact settings for individual experiments should be checked in their respective scripts.

---

## 9. Evaluation

The repository provides separate validation and held-out test evaluation scripts.

### 9.1 Validation Evaluation

Run:

```bash
python scripts/evaluate_validation.py
```

This script evaluates the baseline checkpoint on the validation dataset.

Required files:

```text
checkpoints/best_model.pth
D:\DeepGlobe\patches\all_patches\validation_patch_manifest.csv
```

Outputs:

```text
outputs/metrics/
├── validation_metrics.npz
└── validation_confusion_matrix.npy
```

### 9.2 Held-Out Test Evaluation

Run:

```bash
python scripts/evaluate_test.py
```

The test evaluation script compares four trained checkpoints:

1. Baseline.
2. Balanced sampling.
3. Pixel-balanced sampling.
4. Extended training.

Required checkpoints:

```text
checkpoints/best_model.pth
checkpoints/balanced_experiment/best_model.pth
checkpoints/pixel_balanced_experiment/best_model.pth
checkpoints/extended_experiment/best_model.pth
```

The evaluation uses:

| Parameter | Value |
|---|---:|
| Test patches | 14,520 |
| Batch size | 1 |
| Evaluation seed | 12345 |
| Number of classes | 7 |

Output:

```text
outputs/metrics/test_evaluation/four_model_test_results.npz
```

**Important:**

- The test evaluation script prevents overwriting existing result files.
- The held-out test set should not be used for model tuning or checkpoint selection.
- Existing final test results should be preserved.

### 9.3 Dataset and Environment Requirements

The current training and evaluation scripts use Windows-specific absolute dataset paths under:

```text
D:\DeepGlobe
```

Update these paths when running the project in another environment.

Original manifests, patch files, class weights, and trained checkpoints must be prepared separately. They are not included in the Git repository.

---

## 10. Experimental Results

Four model configurations were evaluated on clean and synthetically degraded test patches.

### 10.1 Overall Test Results

| Experiment | Condition | Overall Accuracy | mIoU | Mean F1 |
|---|---|---:|---:|---:|
| Baseline | Clean | 0.6001 | 0.1591 | 0.2043 |
| Balanced | Clean | 0.5979 | 0.1583 | 0.2049 |
| Pixel-balanced | Clean | 0.5984 | 0.1587 | 0.2056 |
| Extended | Clean | 0.5887 | 0.1742 | 0.2434 |
| Baseline | Degraded | 0.5877 | 0.1387 | 0.1853 |
| Balanced | Degraded | 0.5877 | 0.1430 | 0.1925 |
| Pixel-balanced | Degraded | 0.5898 | 0.1453 | 0.1931 |
| Extended | Degraded | 0.5603 | 0.1522 | 0.2203 |

### 10.2 Extended Model: Per-Class IoU

The following values are from the extended model's clean test evaluation.

| Land-cover class | IoU |
|---|---:|
| Urban | 0.4149 |
| Agriculture | 0.6004 |
| Rangeland | 0.0306 |
| Forest | 0.0222 |
| Water | 0.1478 |
| Barren | 0.0033 |
| Unknown | 0.0000 |

### 10.3 Result Interpretation

The extended experiment achieved the highest overall mIoU and mean F1 among the four evaluated configurations on both clean and degraded test patches.

However, its overall accuracy was lower than the baseline.

The extended model also showed weak performance on several minority classes, particularly Rangeland, Forest, Barren, and Unknown.

These results indicate that the model still struggles with class imbalance and reliable segmentation of less frequent land-cover categories.

The results should be interpreted as experimental observations rather than proof of architectural superiority.

---

## 11. Limitations

The current implementation has several limitations:

1. **Synthetic degradation:** Training degradation is generated synthetically and may not represent the full range of real-world satellite image distortions.

2. **Class imbalance:** The model performs substantially better on dominant classes than on several minority classes.

3. **Boundary evaluation:** Boundary F1 or another dedicated boundary metric has not been measured. The effectiveness of the auxiliary boundary head therefore remains unverified.

4. **Image quality evaluation:** PSNR and SSIM have not been reported in the current experiments.

5. **Ablation studies:** Dedicated ablation experiments have not yet isolated the individual contributions of enhancement, segmentation, and boundary components.

6. **Unequal training budgets:** The extended experiment uses a different sample budget and training configuration from the other experiments. Its results cannot be attributed to architecture changes alone.

7. **Generalization:** Evaluation on this dataset does not establish generalization to other satellite datasets or real-world imaging conditions.

8. **Boundary preservation claims:** The architecture includes a boundary prediction head, but improved boundary preservation has not been established quantitatively.

---

## 12. Reproducibility Notes

For reproducibility:

- Use the documented original image-level splits.
- Keep training, validation, and test images mutually exclusive.
- Use the same patch size and stride.
- Calculate class weights using training masks only.
- Preserve the random seeds specified in each experiment.
- Record the installed PyTorch, TorchVision, CUDA, and GPU versions.
- Preserve existing checkpoints and final test evaluation outputs.
- Do not use held-out test results for model tuning.

The current scripts contain environment-specific paths and may require modification before running on another machine.

---

## 13. Git and Data Management

The repository intentionally excludes large and environment-specific files.

The `.gitignore` excludes:

- Python cache files.
- Virtual environments.
- IDE configuration files.
- Model checkpoints and weights.
- Dataset directories and downloaded archives.
- Temporary logs and training artifacts.

Dataset files, model checkpoints, and large experiment outputs should be stored separately from the source repository.

The `outputs/metrics/` directory is not globally ignored, allowing selected evaluation results and metrics to be tracked when intentionally added.

---

## 14. Acknowledgements

This project uses the DeepGlobe 2018 Land Cover Classification dataset and the MobileNetV2 architecture provided through TorchVision.

The implementation is developed using Python and PyTorch.

---

## 15. Disclaimer

DA-BPSNet is an experimental academic research project.

The reported results reflect the specific dataset splits, training configurations, and evaluation procedures used in this implementation. They should not be interpreted as evidence of state-of-the-art performance or guaranteed improvements in real-world satellite image analysis.