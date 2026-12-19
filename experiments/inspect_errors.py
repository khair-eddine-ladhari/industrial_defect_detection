"""Inspect the development-set mistakes of V1 + mask growth.

Run after tune_refinement.py. This is diagnostic only: the ground truth
is never used to generate predictions or change detector parameters.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from skimage import io, measure

from df_det import DATASET_PATH, split_dataset, load_ground_truth, preprocess
from tune_shape import measure_candidates, filter_candidates
from tune_refinement import HIGH_THRESHOLD, LOW_THRESHOLD, SHAPE_CONFIG, blackhat_response, grow_mask


ERRORS_FILE = Path("refinement_errors.csv")
OUTPUT_DIR = Path("results/error_analysis")
CONFIGURATION = "V1 + mask growth"


def diagnostic_crop(mask, margin=80):
    """Crop around the annotated defect (FN) or prediction (FP) for display."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return 0, 0, mask.shape[0], mask.shape[1]
    return (
        max(0, rows.min() - margin), max(0, cols.min() - margin),
        min(mask.shape[0], rows.max() + margin + 1),
        min(mask.shape[1], cols.max() + margin + 1),
    )


def inspect_error(image_path, error, gray, response, actual, output_dir):
    # Reproduce exactly the selected algorithm before looking at ground truth.
    strong = response > HIGH_THRESHOLD
    features = measure_candidates(strong)
    seed = filter_candidates(features, SHAPE_CONFIG)
    predicted = grow_mask(seed, response)

    observed = "FN" if actual.any() and not predicted.any() else (
        "FP" if not actual.any() and predicted.any() else "CORRECT"
    )
    if error != observed:
        raise ValueError(f"Saved error {error} no longer matches {observed}: {image_path}. Rerun tuning.")

    # Diagnose whether the high threshold misses the defect, or the shape rule rejects it.
    row = {"image": str(image_path), "error": error,
           "strong_coverage_pct": "", "low_coverage_pct": "",
           "max_defect_response": "", "candidate_area": "",
           "candidate_eccentricity": "", "candidate_major_axis": "", "observation": ""}
    if error == "FN":
        row["strong_coverage_pct"] = round(100 * float(strong[actual].mean()), 2)
        row["low_coverage_pct"] = round(100 * float((response[actual] > LOW_THRESHOLD).mean()), 2)
        row["max_defect_response"] = round(float(response[actual].max()), 4)
        labels = features[0]
        counts = np.bincount(labels[actual], minlength=len(features[1]))
        counts[0] = 0
        if counts.max() == 0:
            row["observation"] = "No strong-threshold pixels overlap annotated defect"
        else:
            # Measure the component with the largest overlap, including tiny regions
            # not measured by the optimized shape-filtering routine.
            region_id = int(counts.argmax())
            region = measure.regionprops((labels == region_id).astype(np.uint8))[0]
            row["observation"] = "Strong response exists; no candidate passed the final filter"
            row["candidate_area"] = int(region.area)
            row["candidate_eccentricity"] = round(float(region.eccentricity), 4)
            row["candidate_major_axis"] = round(float(region.axis_major_length), 2)
    else:
        # Report the largest accepted region before growth (after final closing).
        region = max(measure.regionprops(measure.label(seed, connectivity=2)), key=lambda r: r.area)
        row["candidate_area"] = int(region.area)
        row["candidate_eccentricity"] = round(float(region.eccentricity), 4)
        row["candidate_major_axis"] = round(float(region.axis_major_length), 2)
        row["observation"] = "A normal-surface region passed the size/shape rule"

    # Crop ONLY the visualization. All predictions above used the full image.
    r0, c0, r1, c1 = diagnostic_crop(actual if error == "FN" else predicted)
    crop = np.s_[r0:r1, c0:c1]
    fig, axes = plt.subplots(2, 3, figsize=(12, 9))
    axes[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].add_patch(Rectangle((c0-.5, r0-.5), c1-c0, r1-r0,
                                  edgecolor="red", facecolor="none", linewidth=1.5))
    axes[0, 0].set_title("Full input — crop in red")
    panels = [(gray, "Original (crop)", 1), (actual, "Ground truth", 1),
              (response, "Black top-hat response", 1),
              (strong, f"Strong mask > {HIGH_THRESHOLD}", 1),
              (predicted, "Final refined mask", 1)]
    for ax, (arr, title, vmax) in zip(axes.ravel()[1:], panels):
        ax.imshow(arr[crop], cmap="gray", vmin=0, vmax=vmax if arr is not response else max(HIGH_THRESHOLD, float(response[crop].max())))
        ax.set_title(title)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"{error} | {image_path.parent.name}/{image_path.name}", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / f"{error}_{image_path.parent.name}_{image_path.stem}.png", dpi=150)
    plt.close(fig)
    return row


def main():
    # Use only development images and reject stale or out-of-split CSV paths.
    development, _ = split_dataset(sorted(DATASET_PATH.rglob("*.jpg")))
    allowed = {p.resolve() for p in development}
    with ERRORS_FILE.open(newline="", encoding="utf-8") as f:
        errors = [row for row in csv.DictReader(f) if row["configuration"] == CONFIGURATION]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Inspecting {len(errors)} development errors.", flush=True)
    results = []
    for item in errors:
        path = Path(item["image"])
        if path.resolve() not in allowed:
            raise ValueError(f"Not a development image: {path}")
        image = io.imread(path)
        gray = preprocess(image)
        response = blackhat_response(image)
        actual = load_ground_truth(path)
        if actual.shape != response.shape:
            raise ValueError(f"Image/mask shape mismatch: {path}")
        result = inspect_error(path, item["error"], gray, response, actual, OUTPUT_DIR)
        results.append(result)
        print(f"{item['error']} | {path} | {result['observation']}", flush=True)
    if results:
        with (OUTPUT_DIR / "diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print(f"Saved visualizations and diagnostics (when errors exist) to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
