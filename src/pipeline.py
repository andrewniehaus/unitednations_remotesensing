# src/pipeline.py
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional

from src import config


def _run_module_streamed(
    module_name: str,
    cli_args: Optional[List[str]],
    env_overrides: Dict[str, str],
    cancel_flag: Path,
    log: Callable[[str], None],
) -> str:
  """Executes `python -m <module_name>` as a child process, streaming stdout

    line-by-line to the UI and monitoring for a cancellation flag.
    """
  cmd = [sys.executable, "-u", "-m", module_name]
  if cli_args:
    cmd.extend(cli_args)

  proc_env = os.environ.copy()
  proc_env.update(env_overrides)

  process = subprocess.Popen(
      cmd,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      bufsize=1,
      env=proc_env,
  )

  try:
    assert process.stdout is not None
    for line in iter(process.stdout.readline, ""):
      if cancel_flag.exists():
        process.terminate()
        try:
          process.wait(timeout=5)
        except subprocess.TimeoutExpired:
          process.kill()
        return "cancelled"

      clean_line = line.rstrip()
      if clean_line:
        log(clean_line)

    return_code = process.wait()
    if cancel_flag.exists():
      return "cancelled"
    if return_code != 0:
      raise RuntimeError(
          f"Module '{module_name}' exited with error code {return_code}."
      )

    return "completed"

  finally:
    if process.poll() is None:
      process.kill()


def execute_workflow(
    image_path: Optional[Path | str] = None,
    text_prompt: Optional[str] = None,
    model_name: str = "florence2",
    tile_size: Optional[int] = None,
    stride: Optional[int] = None,
    confidence_threshold: Optional[float] = None,
    chipper_args: Optional[List[str]] = None,
    detection_args: Optional[List[str]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
  """Orchestrates:

      1. python -m src.tiling.chipper
      2. python -m src.detection.run_detection

    Passes UI selections via environment variables (and optional CLI flags) so
    existing scripts work without major refactoring.
    """
  start_time = time.time()

  def log(msg: str) -> None:
    if status_callback:
      status_callback(msg)

  Path(config.INTERIM_DIR).mkdir(parents=True, exist_ok=True)
  Path(config.PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

  cancel_flag = Path(config.INTERIM_DIR) / ".cancel_run"
  if cancel_flag.exists():
    cancel_flag.unlink()

  # Resolve active tiling values against src/config.py defaults
  active_tile_size = tile_size or config.DEFAULT_TILE_SIZE
  if stride is not None:
    active_stride = stride
  elif tile_size is not None:
    ratio = config.DEFAULT_STRIDE / config.DEFAULT_TILE_SIZE
    active_stride = max(1, int(active_tile_size * ratio))
  else:
    active_stride = config.DEFAULT_STRIDE

  # Expose UI overrides to child modules via environment variables
  env_overrides: Dict[str, str] = {
      "PIPELINE_TILE_SIZE": str(active_tile_size),
      "PIPELINE_STRIDE": str(active_stride),
      "PIPELINE_MODEL_DIR": str(Path(config.MODELS_DIR) / model_name),
  }
  if image_path:
    env_overrides["PIPELINE_IMAGE_PATH"] = str(Path(image_path))
  if text_prompt:
    env_overrides["PIPELINE_PROMPT"] = text_prompt
  if confidence_threshold is not None:
    env_overrides["PIPELINE_CONFIDENCE"] = str(confidence_threshold)

  # ---------------------------------------------------------
  # STAGE 1: Tiling (python -m src.tiling.chipper)
  # ---------------------------------------------------------
  log("Starting Stage 1: Chipping imagery (src.tiling.chipper)...")
  tiling_status = _run_module_streamed(
      module_name="src.tiling.chipper",
      cli_args=chipper_args,
      env_overrides=env_overrides,
      cancel_flag=cancel_flag,
      log=log,
  )
  if tiling_status == "cancelled":
    log("Workflow cancelled during tiling.")
    return {
        "status": "cancelled",
        "elapsed_sec": round(time.time() - start_time, 2),
    }

  # ---------------------------------------------------------
  # STAGE 2: Object Detection (python -m src.detection.run_detection)
  # ---------------------------------------------------------
  log("Starting Stage 2: Running detection (src.detection.run_detection)...")
  detection_status = _run_module_streamed(
      module_name="src.detection.run_detection",
      cli_args=detection_args,
      env_overrides=env_overrides,
      cancel_flag=cancel_flag,
      log=log,
  )
  if detection_status == "cancelled":
    log("Workflow cancelled during object detection.")
    return {
        "status": "cancelled",
        "elapsed_sec": round(time.time() - start_time, 2),
    }

  # Locate the most recently modified vector output in PROCESSED_DIR
  outputs = sorted(
      Path(config.PROCESSED_DIR).glob("*.geojson"),
      key=lambda p: p.stat().st_mtime,
      reverse=True,
  )
  latest_output = outputs[0] if outputs else None

  elapsed = round(time.time() - start_time, 2)
  log(f"Pipeline finished in {elapsed}s.")

  return {
      "status": "completed",
      "output_path": latest_output,
      "elapsed_sec": elapsed,
  }