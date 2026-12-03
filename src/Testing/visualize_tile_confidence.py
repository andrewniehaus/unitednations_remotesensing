import argparse
import json
import re
from pathlib import Path

import matplotlib
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from mpl_toolkits.axes_grid1 import make_axes_locatable
from rasterio.enums import Resampling

from src import config


def parse_tile_json(
    json_path: Path,
    tile_size: int,
    stride: int,
    img_w: int,
    img_h: int,
) -> tuple[tuple[float, float, float, float], float]:
    """
    Maps grid indices (_r{row}_c{col}) to center-aligned stride x stride core cells
    so adjacent tiles tessellate cleanly without alpha stacking, and extracts max confidence.
    """
    match = re.search(r"_r(\d+)_c(\d+)$", json_path.stem)
    if not match:
        raise ValueError(f"Expected '_r<row>_c<col>' suffix in filename: '{json_path.name}'")

    row_idx = int(match.group(1))
    col_idx = int(match.group(2))

    # Full tile top-left origin
    x_min = col_idx * stride
    y_min = row_idx * stride

    # Center the stride x stride cell inside the full tile_size x tile_size footprint
    margin = (tile_size - stride) / 2.0
    cx_min = x_min + margin
    cy_min = y_min + margin
    cx_max = min(cx_min + stride, float(img_w))
    cy_max = min(cy_min + stride, float(img_h))

    # Safeguard for narrow right/bottom edge slices where margin exceeds remaining image width/height
    if cx_max <= cx_min:
        cx_min = float(x_min)
        cx_max = float(img_w)
    if cy_max <= cy_min:
        cy_min = float(y_min)
        cy_max = float(img_h)

    with open(json_path, "r", encoding="utf-8") as f:
        detections = json.load(f)

    scores = [
        float(det["confidence"])
        for det in detections
        if isinstance(det, dict) and det.get("confidence") is not None
    ]
    max_conf = max(scores) if scores else 0.0

    return (cx_min, cy_min, cx_max, cy_max), max_conf


def load_downsampled_rgb(image_path: Path, max_dim: int = 2500) -> tuple[np.ndarray, int, int, float, float]:
    """
    Reads a downsampled overview of a large GeoTIFF and applies a 2-98% contrast stretch.
    Returns (rgb_array, orig_w, orig_h, scale_x, scale_y).
    """
    with rasterio.open(image_path) as src:
        orig_h, orig_w = src.height, src.width
        scale = min(1.0, max_dim / max(orig_h, orig_w))
        out_h = max(1, int(orig_h * scale))
        out_w = max(1, int(orig_w * scale))

        band_indices = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        data = src.read(
            band_indices,
            out_shape=(3, out_h, out_w),
            resampling=Resampling.bilinear,
        ).astype(np.float32)

        img = np.transpose(data, (1, 2, 0))

        for c in range(3):
            band = img[:, :, c]
            valid = band[band > 0]
            if valid.size > 0:
                p2, p98 = np.percentile(valid, (2, 98))
                if p98 > p2:
                    img[:, :, c] = np.clip((band - p2) / (p98 - p2), 0.0, 1.0)
                else:
                    img[:, :, c] = 0.0

        return img, orig_w, orig_h, out_w / orig_w, out_h / orig_h


def visualize_tile_confidences(
    image_path: Path,
    results_dir: Path,
    output_path: Path,
    min_shade_conf: float = 0.01,
    alpha: float = 0.38,
    cmap_name: str = "YlOrRd",
) -> None:
    """
    Overlays non-overlapping stride x stride confidence cells onto the source image,
    paired with a height-matched colorbar and confidence distribution histogram on the side.
    """
    json_files = sorted(results_dir.glob(f"{image_path.stem}_r*_c*.json"))
    if not json_files:
        json_files = sorted(results_dir.glob("*_r*_c*.json"))
    if not json_files:
        raise FileNotFoundError(f"No '_r*_c*.json' files found in {results_dir}")

    tile_size = int(config.DEFAULT_TILE_SIZE)
    stride = int(getattr(config, "DEFAULT_STRIDE", tile_size))

    img, orig_w, orig_h, scale_x, scale_y = load_downsampled_rgb(image_path)

    fig, ax_map = plt.subplots(figsize=(16, 12), dpi=300)
    ax_map.imshow(img)

    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    cmap = matplotlib.colormaps[cmap_name]

    all_confs: list[float] = []
    shaded_count = 0

    for jf in json_files:
        (cx_min, cy_min, cx_max, cy_max), conf = parse_tile_json(jf, tile_size, stride, orig_w, orig_h)
        all_confs.append(conf)

        sx = cx_min * scale_x
        sy = cy_min * scale_y
        sw = (cx_max - cx_min) * scale_x
        sh = (cy_max - cy_min) * scale_y

        if conf >= min_shade_conf:
            rgba = list(cmap(norm(conf)))
            rgba[3] = alpha
            rect = patches.Rectangle(
                (sx, sy),
                sw,
                sh,
                linewidth=0.4,
                edgecolor=(1.0, 1.0, 1.0, 0.45),
                facecolor=tuple(rgba),
            )
            shaded_count += 1
        else:
            rect = patches.Rectangle(
                (sx, sy),
                sw,
                sh,
                linewidth=0.3,
                edgecolor=(1.0, 1.0, 1.0, 0.25),
                facecolor="none",
            )
        ax_map.add_patch(rect)

    # Reference outline at (0, 0) showing the true full tile_size x tile_size receptive field
    ref_w = min(tile_size, orig_w) * scale_x
    ref_h = min(tile_size, orig_h) * scale_y
    ref_rect = patches.Rectangle(
        (0, 0),
        ref_w,
        ref_h,
        linewidth=1.5,
        linestyle="--",
        edgecolor="#00FFFF",
        facecolor="none",
        zorder=10,
    )
    ax_map.add_patch(ref_rect)

    legend_handles = [
        mlines.Line2D(
            [], [], color="#00FFFF", linestyle="--", linewidth=1.5,
            label=f"Full Tile Footprint ({tile_size}×{tile_size} px)"
        ),
        mlines.Line2D(
            [], [], color="white", linestyle="-", linewidth=1.0,
            label=f"Tile Core Grid ({stride}×{stride} px)"
        ),
    ]
    ax_map.legend(
        handles=legend_handles,
        loc="upper right",
        facecolor="black",
        edgecolor="white",
        labelcolor="white",
        fontsize=9,
    )
    ax_map.set_title(
        f"{image_path.name} | Tiles: {len(json_files)} | Shaded (≥{min_shade_conf}): {shaded_count} | "
        f"Tile: {tile_size}px, Stride: {stride}px",
        fontsize=11,
        pad=10,
    )
    ax_map.axis("off")

    # Lock height of colorbar and side histogram to match the exact rendered map height
    divider = make_axes_locatable(ax_map)
    cax = divider.append_axes("right", size="2.5%", pad=0.12)
    ax_hist = divider.append_axes("right", size="26%", pad=0.52)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Max Tile Detection Confidence", fontsize=10)

    # Plot horizontal histogram aligned 1:1 with the 0.0-1.0 confidence colorbar
    active_confs = [c for c in all_confs if c > 0.0]
    empty_count = len(all_confs) - len(active_confs)

    counts, bin_edges = np.histogram(active_confs, bins=20, range=(0.0, 1.0))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_height = (bin_edges[1] - bin_edges[0]) * 0.88
    bar_colors = [cmap(norm(bc)) for bc in bin_centers]

    ax_hist.barh(
        bin_centers,
        counts,
        height=bin_height,
        color=bar_colors,
        edgecolor="#222222",
        linewidth=0.5,
        alpha=0.88,
    )
    ax_hist.axhline(
        min_shade_conf,
        color="#007799",
        linestyle="--",
        linewidth=1.2,
        label=f"Shade Cutoff ({min_shade_conf})",
    )

    ax_hist.set_ylim(0.0, 1.0)
    ax_hist.tick_params(labelleft=False)  # Shares y-axis ticks directly with adjacent colorbar
    ax_hist.set_xlabel("Active Tile Count", fontsize=10)
    ax_hist.set_title("Confidence Dist.", fontsize=10, pad=10)
    ax_hist.grid(axis="x", linestyle=":", alpha=0.5)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)

    # Summary statistics box inside histogram panel
    mean_conf = float(np.mean(active_confs)) if active_confs else 0.0
    max_conf = float(np.max(active_confs)) if active_confs else 0.0
    stats_text = (
        f"Total Tiles: {len(all_confs)}\n"
        f"Active (>0): {len(active_confs)}\n"
        f"Empty (0.0): {empty_count}\n"
        f"Active Mean: {mean_conf:.2f}\n"
        f"Active Max:  {max_conf:.2f}"
    )
    ax_hist.text(
        0.95,
        0.97,
        stats_text,
        transform=ax_hist.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
    )
    ax_hist.legend(loc="lower right", fontsize=8, frameon=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved tile confidence overlay to: {output_path}")


def main() -> None:
    raw_dir = Path(config.RAW_DIR)
    interim_dir = Path(config.INTERIM_DIR)
    processed_dir = Path(config.PROCESSED_DIR)

    parser = argparse.ArgumentParser(description="Visualize VLM tile confidence overlay on input imagery.")
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help=f"Input GeoTIFF path (or filename inside {raw_dir}).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=interim_dir / "vlm_results",
        help="Directory containing VLM tile JSON outputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output PNG path (defaults to {processed_dir}/<image_stem>_tile_confidence.png).",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.01,
        help="Minimum confidence score required to shade a tile interior.",
    )
    args = parser.parse_args()

    image_path = args.image if args.image.exists() else raw_dir / args.image
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found at {image_path}")

    output_path = args.output or (processed_dir / f"{image_path.stem}_tile_confidence.png")

    visualize_tile_confidences(
        image_path=image_path,
        results_dir=args.results_dir,
        output_path=output_path,
        min_shade_conf=args.min_conf,
    )


if __name__ == "__main__":
    main()