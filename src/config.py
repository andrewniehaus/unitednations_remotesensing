"""
Central Configuration Registry for Air-Gapped Geospatial ML Pipeline.
Manages absolute directory paths, local offline model weights,
CUDA runtime settings, and default tiling parameters across all sub-modules.
"""

import os
from pathlib import Path
from typing import Optional
import torch

# -----------------------------------------------------------------------------
# 1. ROOT & DIRECTORY PATHS
# -----------------------------------------------------------------------------
# Absolute path to the top-level repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Base Data Directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

# Base Model Weights Directories (Local Air-Gapped Stores)
MODELS_DIR = PROJECT_ROOT / "models"
FLORENCE2_DIR = MODELS_DIR / "florence2"
GROUNDING_DINO_DIR = MODELS_DIR / "groundingdino"
CLAY_DIR = MODELS_DIR / "clayfoundation"

# Allow UI/pipeline orchestrator to override the active model directory
_env_model_dir = os.getenv("PIPELINE_MODEL_DIR")
ACTIVE_MODEL_DIR: Path = Path(_env_model_dir) if _env_model_dir else FLORENCE2_DIR


def get_active_raw_image(raw_dir: Path) -> Optional[Path]:
  """
    Scans RAW_DIR for GeoTIFF files (.tif, .tiff), ignoring sidecar metadata.
    Returns the most recently modified image if multiple exist, or None if empty.
    """
  valid_extensions = {".tif", ".tiff"}
  tif_files = [
      f
      for f in raw_dir.iterdir()
      if f.is_file() and f.suffix.lower() in valid_extensions
  ]

  if not tif_files:
    return None

  # Sort by modification time descending so the newest drop is always selected
  tif_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
  return tif_files[0]


# Ensure runtime directories exist upon module load
for directory in [
    RAW_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    FLORENCE2_DIR,
    GROUNDING_DINO_DIR,
    CLAY_DIR,
]:
  directory.mkdir(parents=True, exist_ok=True)

# Dynamically resolved active input image (honors UI selection if provided)
_env_image_path = os.getenv("PIPELINE_IMAGE_PATH")
ACTIVE_INPUT_IMAGE: Optional[Path] = (
    Path(_env_image_path) if _env_image_path else get_active_raw_image(RAW_DIR)
)

# -----------------------------------------------------------------------------
# 2. HARDWARE & RUNTIME SETTINGS
# -----------------------------------------------------------------------------
# Dynamic PyTorch execution target
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Floating-point precision selection for inference optimization on local GPU
# Defaulting to bfloat16 for RTX 4090 / A6000 architecture support; fall back to float32 on CPU
TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# -----------------------------------------------------------------------------
# 3. GLOBAL TILING DEFAULTS
# -----------------------------------------------------------------------------
# Pixel height/width for image patches; matches Florence-2's 768 x 768 input (was 512, see docs/performance_baseline.md)
DEFAULT_TILE_SIZE = int(os.getenv("PIPELINE_TILE_SIZE", 384))

# Pixel step size (384 size with 288 stride gives 96px overlap, 25%)
DEFAULT_STRIDE = int(os.getenv("PIPELINE_STRIDE", 288))

DEFAULT_CRS = "EPSG:4326"  # Fallback spatial reference system

# Array Normalization Parameters
DEFAULT_RGB_BANDS = (0, 1, 2)  # Indices for Red, Green, Blue in your MS data (0-indexed)
DEFAULT_CLIP_PERCENTILE = (2.0, 98.0)  # Robust min/max scaling to ignore atmospheric outliers

# [EDIT 2026-09-28 | Claude Code for charliefp03-dg] Added settings referenced by chipper.py,
# batch_runner.py and vector_writer.py that were previously undefined (import-time AttributeError).
DEFAULT_PADDING_MODE = "constant"  # np.pad mode for partial edge tiles ('constant', 'reflect', 'edge')
DEFAULT_FILL_VALUE = 0             # Pad/NoData value for written tiles (constant padding mode)
FLORENCE2_NUM_BEAMS = 3            # Beam search width; 1 is faster (see docs/performance_baseline.md)
FLORENCE2_BATCH_SIZE = 1           # Chips per Florence-2 model call (same target prompt per call)
MAX_BOX_CHIP_FRACTION = 0.9        # run_pipeline drops boxes covering more of their chip than this (whole-chip outlines)
MIN_CHIP_VALID_FRACTION = 0.05     # Chipper skips windows with less valid (non-NoData) area than this; SpatialTileFilter makes the stricter keep/drop decision
MANIFEST_FILENAME = "tile_manifest.json"  # Chipper manifest written to INTERIM_DIR
TILE_NAMING_SCHEMA = "{source_name}_r{row}_c{col}.tif"  # Tile filename template used by chipper

# Force overwrite when triggered from UI with new parameters, otherwise keep False for resumable CLI runs
DEFAULT_OVERWRITE = os.getenv("PIPELINE_OVERWRITE", "false").lower() == "true"

# Confidence threshold override from UI (defaults to 0.35 if unset)
DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("PIPELINE_CONFIDENCE", 0.35))

# -----------------------------------------------------------------------------
# Target Prompt Profiles (Open-Vocabulary Detection)
# -----------------------------------------------------------------------------
TARGET_PROMPTS = {
    "disaster_response": [
        "building",
    ],
}

# Parse comma-separated prompts from UI if provided; otherwise use disaster_response defaults
_env_prompt = os.getenv("PIPELINE_PROMPT")
if _env_prompt:
  DEFAULT_TARGETS = [p.strip() for p in _env_prompt.split(",") if p.strip()]
else:
  DEFAULT_TARGETS = TARGET_PROMPTS["disaster_response"]