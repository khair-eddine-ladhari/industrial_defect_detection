"""Development experiment: calibrate radius 10 and test segmentation-only growth.

Run beside df_det.py, tune_shape.py and tune_refinement.py:
    python tune_scale_threshold.py --quick
    python tune_scale_threshold.py

Quick mode screens previous errors and sampled correct development images.
Full mode evaluates all development images. Neither mode evaluates test images.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from skimage import io, morphology

from df_det import (
    DATASET_PATH, split_dataset, load_ground_truth, preprocess,
    bilateral_filter, evaluate_mask,
)
from tune_shape import measure_candidates, filter_candidates
from tune_refinement import (
    HIGH_THRESHOLD, LOW_THRESHOLD, GROWTH_STEPS, SHAPE_CONFIG,
    grow_mask, summarize,
)


# ==============================
# EXPERIMENT SETTINGS
# ==============================

RADII = (7, 10)
COARSE_THRESHOLDS = (0.18, 0.20, 0.22, 0.24, 0.28)
NAMES = (
    "Baseline radius 7",
    "Radius 7 seeds + radius 10 growth",
    *(f"Radius 10 high={t:.2f}, low={0.75*t:.3f}" for t in COARSE_THRESHOLDS),
)
ERRORS_FILE = Path("refinement_errors.csv")
BASELINE_NAME = "V1 + mask growth"


# ==============================
# FEATURE EXTRACTION AND DETECTION
# ==============================


def multiscale_responses(image):
    """Denoise once, then compute a grayscale black top-hat at each radius."""
    filtered = bilateral_filter(preprocess(image))
    return {
        radius: morphology.black_tophat(filtered, footprint=morphology.disk(radius))
        for radius in RADII
    }


def detect_from_response(response, high_threshold, low_threshold):
    """Extract candidates at a calibrated threshold and refine their masks."""
    features = measure_candidates(response > high_threshold)
    seed = filter_candidates(features, SHAPE_CONFIG)
    return grow_mask(seed, response, low_threshold=low_threshold, steps=GROWTH_STEPS)


def predict_variants(responses):
    middle = responses[7]
    coarse = responses[10]

    # Baseline: same seeds and growth as the best previous development variant.
    seed = filter_candidates(measure_candidates(middle > HIGH_THRESHOLD), SHAPE_CONFIG)
    baseline = grow_mask(seed, middle, low_threshold=LOW_THRESHOLD, steps=GROWTH_STEPS)
    yield baseline

    # Hybrid: keep the original seeds and growth distance. The larger scale can
    # recover extra neighboring pixels but cannot make an empty seed nonempty.
    # Use radius 7 low-threshold support OR radius 10 support at a stricter 0.16.
    support = (middle > LOW_THRESHOLD) | (coarse > 0.16)
    yield grow_mask(seed, support, low_threshold=0.5, steps=GROWTH_STEPS)

    # Calibrate the larger-scale response. Keep the size/shape rules fixed.
    # A 0.75 ratio preserves the original relative gap between high and low.
    for threshold in COARSE_THRESHOLDS:
        yield detect_from_response(coarse, threshold, 0.75 * threshold)


# ==============================
# QUICK SCREENING SUBSET
# ==============================


def quick_subset(development):
    """All previous baseline errors + up to 8 TP and 16 TN controls.

    This deliberately error-enriched sample is for screening, not for reporting
    dataset-level performance. Ground truth is used only to select controls.
    """
    if not ERRORS_FILE.exists():
        raise FileNotFoundError("Quick mode needs refinement_errors.csv. Run full mode otherwise.")
    allowed = {p.resolve(): p for p in development}
    errors = set()
    with ERRORS_FILE.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["configuration"] != BASELINE_NAME:
                continue
            path = Path(row["image"]).resolve()
            if path not in allowed:
                raise ValueError(f"Previous error is not a development image: {path}")
            errors.add(allowed[path])

    if not errors:
        raise ValueError("No previous baseline errors found. Use full mode.")

    positive_controls, negative_controls = [], []
    for path in development:
        if path in errors:
            continue
        if load_ground_truth(path).any():
            positive_controls.append(path)
        else:
            negative_controls.append(path)

    rng = np.random.default_rng(42)
    rng.shuffle(positive_controls)
    rng.shuffle(negative_controls)
    chosen = errors | set(positive_controls[:8]) | set(negative_controls[:16])
    print(f"Quick screening: {len(errors)} previous errors + "
          f"{len(positive_controls[:8])} positive controls + "
          f"{len(negative_controls[:16])} negative controls", flush=True)
    return [path for path in development if path in chosen]


# ==============================
# EVALUATION AND CHECKPOINTS
# ==============================


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(path)


def export_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Screen on prior errors and controls.")
    args = parser.parse_args()

    paths = sorted(DATASET_PATH.rglob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No JPG images in {DATASET_PATH}")
    development, test = split_dataset(paths)
    selected = quick_subset(development) if args.quick else development
    if not selected:
        raise ValueError("No images selected for evaluation.")

    prefix = "scale_threshold_quick" if args.quick else "scale_threshold"
    checkpoint = Path(f"{prefix}_checkpoint.json")
    results_file = Path(f"{prefix}_results.csv")
    errors_file = Path(f"{prefix}_errors.csv")

    # Check that code and data selection have not changed before resuming.
    source_dir = Path(__file__).resolve().parent
    source_files = ("df_det.py", "tune_shape.py", "tune_refinement.py", Path(__file__).name)
    signature = dict(
        mode="quick" if args.quick else "full",
        paths=[str(path) for path in selected],
        names=list(NAMES),
        source_hashes={name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
                       for name in source_files},
    )
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError(f"Experiment changed. Rename/delete {checkpoint} to restart.")
    else:
        state = dict(signature=signature, next_index=0, errors=[],
                     stats=[dict(tp=0, tn=0, fp=0, fn=0, iou_sum=0.0, iou_count=0)
                            for _ in NAMES])

    first = state["next_index"]
    total = len(selected)
    print(f"Selected: {total} development images | Test (unused): {len(test)}", flush=True)
    print(f"Configurations: {len(NAMES)} | Resuming after {first} images", flush=True)
    start = perf_counter()

    for index in range(first, total):
        path = selected[index]
        responses = multiscale_responses(io.imread(path))
        actual = load_ground_truth(path)
        if actual.shape != responses[7].shape:
            raise ValueError(f"Image/mask shape mismatch: {path}")
        actual_defective = bool(actual.any())

        # Ground-truth masks enter only this evaluation step, never prediction.
        for name, predicted, stats in zip(NAMES, predict_variants(responses), state["stats"]):
            predicted_defective = bool(predicted.any())
            if actual_defective:
                key = "tp" if predicted_defective else "fn"
                iou, _, _ = evaluate_mask(predicted, actual)
                stats["iou_sum"] += float(iou)
                stats["iou_count"] += 1
            else:
                key = "fp" if predicted_defective else "tn"
            stats[key] += 1
            if key in ("fp", "fn"):
                state["errors"].append(dict(configuration=name, image=str(path), error=key.upper()))

        state["next_index"] = index + 1
        save_checkpoint(checkpoint, state)
        seconds = (perf_counter() - start) / (index + 1 - first)
        remaining = seconds * (total - index - 1) / 60
        print(f"Processed: {index + 1}/{total} | {seconds:.2f} s/image | "
              f"Estimated remaining: {remaining:.1f} min", flush=True)

    rows = [summarize(name, stats) for name, stats in zip(NAMES, state["stats"])]
    for row in rows:
        print(f"\n{row['name']}")
        for key, label in (("accuracy", "Accuracy"), ("precision", "Precision"),
                           ("recall", "Recall"), ("f1", "F1-score"), ("mean_iou", "Mean IoU")):
            print(f"{label:15s} {row[key]:.2%}")
        print("False positives:", row["fp"])
        print("False negatives:", row["fn"])
        print("-" * 35)

    export_csv(results_file, rows, list(rows[0]))
    export_csv(errors_file, state["errors"], ["configuration", "image", "error"])
    print(f"\nSaved {results_file} and {errors_file}. No test images evaluated.")
    if args.quick:
        print("Quick results are screening scores only. Run full mode before selecting a configuration.")


if __name__ == "__main__":
    main()
