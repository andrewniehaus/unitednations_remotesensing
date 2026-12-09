# src/ui/app.py
import json
from pathlib import Path
import sys
import streamlit as st

# Ensure project root is on sys.path so `src.*` imports resolve cleanly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.pipeline import execute_workflow

st.set_page_config(
    page_title="UN Geo-AI Object Detection",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------
# 1. Initialize Session State
# ---------------------------------------------------------
if "last_result" not in st.session_state:
  st.session_state.last_result = None

cancel_flag_path = Path(config.INTERIM_DIR) / ".cancel_run"

st.title("Satellite Object Detection Dashboard")
st.caption(
    f"Hardware Target: `{config.DEVICE}` | Precision: `{config.TORCH_DTYPE}`"
)

# ---------------------------------------------------------
# 2. Gather Available Inputs from src/config.py
# ---------------------------------------------------------
raw_dir = Path(config.RAW_DIR)
models_dir = Path(config.MODELS_DIR)

available_images = (
    sorted(
        [
            f
            for f in raw_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".tif", ".tiff"}
        ],
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    if raw_dir.exists()
    else []
)

available_models = (
    sorted([d.name for d in models_dir.iterdir() if d.is_dir()])
    if models_dir.exists()
    else ["florence2"]
)

# Default selections synchronized with src/config.py
default_image_idx = 0
if config.ACTIVE_INPUT_IMAGE and config.ACTIVE_INPUT_IMAGE in available_images:
  default_image_idx = available_images.index(config.ACTIVE_INPUT_IMAGE)

default_model_idx = (
    available_models.index("florence2")
    if "florence2" in available_models
    else 0
)

chip_options = [128, 256, 384, 512]
default_chip_idx = (
    chip_options.index(config.DEFAULT_TILE_SIZE)
    if config.DEFAULT_TILE_SIZE in chip_options
    else 2  # Defaults to 384
)

default_prompt_str = ", ".join(config.DEFAULT_TARGETS)

# ---------------------------------------------------------
# 3. Input Form & Cancel Control
# ---------------------------------------------------------
with st.form("detection_form"):
  selected_image = st.selectbox(
      "Source GeoTIFF (from data/raw)",
      options=available_images,
      index=default_image_idx if available_images else 0,
      format_func=lambda p: p.name if isinstance(p, Path) else str(p),
  )

  text_prompt = st.text_input(
      "Target Object Prompt(s)",
      value=default_prompt_str,
      help=(
          "Enter comma-separated concrete nouns (e.g., tent, trenchline,"
          " damaged building)."
      ),
  )

  col1, col2, col3 = st.columns(3)
  with col1:
    model_name = st.selectbox(
        "Model Weights (from models/)",
        options=available_models,
        index=default_model_idx,
    )
  with col2:
    tile_size = st.selectbox(
        "Chip Size (px)",
        options=chip_options,
        index=default_chip_idx,
        help="Smaller chips zoom in geographically; 384px matches Florence-2.",
    )
  with col3:
    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(config.DEFAULT_CONFIDENCE_THRESHOLD),
        step=0.05,
    )

  btn_col1, btn_col2 = st.columns([3, 1])
  with btn_col1:
    submitted = st.form_submit_button(
        "Run Detection Pipeline", type="primary", use_container_width=True
    )
  with btn_col2:
    cancelled = st.form_submit_button(
        "Stop / Cancel Run", use_container_width=True
    )

# Handle immediate cancel request
if cancelled:
  Path(config.INTERIM_DIR).mkdir(parents=True, exist_ok=True)
  cancel_flag_path.touch()
  st.warning(
      "Cancellation signal sent. Stopping active subprocess after current"
      " step..."
  )

# ---------------------------------------------------------
# 4. Pipeline Execution & Live Log Streaming
# ---------------------------------------------------------
if submitted:
  if not available_images or not selected_image:
    st.error(
        f"No GeoTIFF imagery found in `{raw_dir}`. Drop a `.tif` file there"
        " and refresh."
    )
  elif not text_prompt.strip():
    st.error("Enter at least one target prompt before running.")
  else:
    st.session_state.last_result = None
    with st.status("Executing offline pipeline...", expanded=True) as status_box:
      result = execute_workflow(
          image_path=selected_image,
          text_prompt=text_prompt.strip(),
          model_name=model_name,
          tile_size=tile_size,
          confidence_threshold=confidence,
          status_callback=st.write,
      )

      st.session_state.last_result = result

      if result.get("status") == "completed":
        status_box.update(
            label=f"Pipeline completed in {result.get('elapsed_sec')}s",
            state="complete",
            expanded=False,
        )
      elif result.get("status") == "cancelled":
        status_box.update(
            label=f"Run cancelled after {result.get('elapsed_sec')}s",
            state="error",
            expanded=True,
        )
      else:
        status_box.update(label="Pipeline failed", state="error", expanded=True)

# ---------------------------------------------------------
# 5. Persistent Results Summary & GeoJSON Download
# ---------------------------------------------------------
result = st.session_state.last_result
if result and result.get("status") == "completed":
  st.divider()
  output_path = result.get("output_path")

  if output_path and Path(output_path).exists():
    geojson_path = Path(output_path)
    geojson_bytes = geojson_path.read_bytes()

    # Count detected features cleanly without heavy GIS dependencies
    try:
      feature_count = len(json.loads(geojson_bytes).get("features", []))
    except Exception:
      feature_count = "N/A"

    m1, m2, m3 = st.columns(3)
    m1.metric("Detections Found", feature_count)
    m2.metric("Runtime", f"{result.get('elapsed_sec')} s")
    m3.metric("Output File", geojson_path.name)

    st.download_button(
        label="Download Detections (.geojson)",
        data=geojson_bytes,
        file_name=geojson_path.name,
        mime="application/geo+json",
        type="primary",
    )
  else:
    st.warning(
        "Pipeline reported completion, but no `.geojson` output was found in"
        f" `{config.PROCESSED_DIR}`."
    )