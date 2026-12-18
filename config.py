
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(r"D:\DeepGlobe")

# Original dataset manifests
TRAIN_MANIFEST = DATA_ROOT / "verification" / "train_manifest.csv"
VAL_MANIFEST = DATA_ROOT / "verification" / "validation_manifest.csv"
TEST_MANIFEST = DATA_ROOT / "verification" / "test_manifest.csv"

# Patch dataset output
PATCH_ROOT = DATA_ROOT / "patches" / "all_patches"

TRAIN_PATCH_DIR = PATCH_ROOT / "train"
VAL_PATCH_DIR = PATCH_ROOT / "validation"
TEST_PATCH_DIR = PATCH_ROOT / "test"

# Patch extraction
PATCH_SIZE = 256
PATCH_STRIDE = 224

# Dataset
NUM_CLASSES = 7
CLASS_NAMES = [
    "Urban",
    "Agriculture",
    "Rangeland",
    "Forest",
    "Water",
    "Barren",
    "Unknown",
]

# RGB mask colors mapped to class IDs
CLASS_COLORS = {
    (0, 255, 255): 0,       # Urban
    (255, 255, 0): 1,       # Agriculture
    (255, 0, 255): 2,       # Rangeland
    (0, 255, 0): 3,         # Forest
    (0, 0, 255): 4,         # Water
    (255, 255, 255): 5,     # Barren
    (0, 0, 0): 6,           # Unknown
}

# Training configuration
BATCH_SIZE = 2
NUM_WORKERS = 2
LEARNING_RATE = 1e-4
RANDOM_SEED = 42

DEVICE = "cuda"
