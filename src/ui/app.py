# src/ui/app.py
from pathlib import Path
import sys
import streamlit as st

# Ensure project root is on sys.path so `src.*` imports resolve cleanly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.pipeline import execute_workflow

st.set_page_config(page_title="Geo-AI Object Detection", layout="wide")
st.title("Satellite Object Detection Pipeline")

# ---------------------------------------------------------
# 1. Gather Available Inputs from src/config.py
# ---------------------------------------------------------
raw_dir = Path(config.RAW_DIR)
models_dir = Path(config.MODELS_DIR)

available_images = (
    sorted([
        f
        for f in raw_dir.iterdir()
        if f.suffix.lower() in {".tif", ".tiff", ".png", ".jpg"}
    ])
    if raw_dir.exists()
    else []
)

available_models = (
    sorted([d.name for d in models_dir.iterdir() if d.is_dir()])
    if models_dir.exists()
    else ["florence2"]
)

# ---------------------------------------------------------
# 2. Input Form (Prevents reruns while adjusting controls)
# ---------------------------------------------------------
with st.form("detection_form"):
  selected_image = st.selectbox(
      "Select Source Imagery",
      options=available_images,
      format_func=lambda p: p.name if isinstance(p, Path) else str(p),
  )

  text_prompt = st.text_input(
      "Target Object Prompt",
      value="tent",
      help="Enter concrete target nouns (e.g., tent, trenchline, armored vehicle).",
  )

  col1, col2, col3 = st.columns(3)
  with col1:
    model_name = st.selectbox("Model", options=available_models)
  with col2:
    tile_size = st.selectbox(
        "Chip Size (px)",
        options=[128, 256, 512],
        index=[128, 256, 512].index(config.DEFAULT_TILE_SIZE)
        if config.DEFAULT_TILE_SIZE in [128, 256, 512]
        else 1,
    )
  with col3:
    confidence = st.slider("Confidence Threshold", 0.05, 0.95, 0.35, 0.05)

  submitted = st.form_submit_button("Run Detection Pipeline", type="primary")

# ---------------------------------------------------------
# 3. Execution & Live Status Output
# ---------------------------------------------------------
if submitted:
  if not selected_image:
    st.error(f"No imagery found in {raw_dir}. Add a GeoTIFF and refresh.")
  elif not text_prompt.strip():
    st.error("Enter a target prompt before running.")
  else:
    with st.status("Running pipeline...", expanded=True) as status_box:
      result = execute_workflow(
          image_path=selected_image,
          text_prompt=text_prompt.strip(),
          model_name=model_name,
          tile_size=tile_size,
          confidence_threshold=confidence,
          status_callback=st.write,
      )

      if result.get("status") == "completed":
        status_box.update(
            label=f"Completed in {result.get('elapsed_sec')}s",
            state="complete",
        )
        st.success(f"Output saved: {result.get('output_path')}")
      else:
        status_box.update(label="Pipeline stopped", state="error")