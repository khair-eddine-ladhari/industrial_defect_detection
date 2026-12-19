"""Directional crack recovery on the original development split only.

Run beside df_det.py, tune_shape.py, tune_refinement.py and
 tune_selective_fusion.py:
    python tune_directional.py --quick
    python tune_directional.py

Quick mode uses selective_fusion_errors.csv to screen previous errors and
24 correctly classified controls. Full mode evaluates all development images.
The held-out test images are never processed by this script.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from skimage import io, measure, morphology

from df_det import (DATASET_PATH, split_dataset, load_ground_truth,
                    preprocess, bilateral_filter, evaluate_mask)
from tune_shape import measure_candidates, filter_candidates, FOOTPRINT
from tune_refinement import (HIGH_THRESHOLD, LOW_THRESHOLD, GROWTH_STEPS,
                             SHAPE_CONFIG, grow_mask, summarize)
from tune_selective_fusion import selective_seed


# ==============================
# EXPERIMENT SETTINGS
# ==============================

NAMES = (
    "Selective spatial AND 0.18",
    "Selective image AND 0.22",
    "Spatial 0.18 + directional strict",
    "Spatial 0.18 + directional balanced",
)
# These are initial experimental values, NOT learned or validated thresholds.
STRICT = dict(threshold=0.16, min_area=90, min_eccentricity=0.95, min_length=25)
BALANCED = dict(threshold=0.12, min_area=60, min_eccentricity=0.90, min_length=20)
ERROR_FILE = Path("selective_fusion_errors.csv")


# ==============================
# DIRECTIONAL FEATURE EXTRACTION
# ==============================


def directional_response(image):
    """Highlight elongated dark structures using orthogonal line closings.

    Closing ACROSS a dark crack tends to fill it more than closing ALONG it.
    Compare the top-hat responses of perpendicular directions, then keep the
    greatest difference. A roughly round dark spot may have a smaller
    directional difference, but oriented normal texture can still respond.
    """
    # Cardinal and diagonal footprints span approximately 20 pixels.
    horizontal = np.ones((1, 21), dtype=bool)
    vertical = horizontal.T.copy()
    diagonal = np.eye(15, dtype=bool)
    anti_diagonal = np.fliplr(diagonal).copy()

    def response(footprint):
        return morphology.black_tophat(image, footprint=footprint)

    cardinal_score = np.abs(response(horizontal) - response(vertical))
    diagonal_score = np.abs(response(diagonal) - response(anti_diagonal))
    return np.maximum(cardinal_score, diagonal_score)


def recover_directional(score, config):
    """Find crack-like components without the circular detector's seeds."""
    labels = measure.label(score > config["threshold"], connectivity=2)
    areas = np.bincount(labels.ravel())
    eligible = areas >= config["min_area"]
    eligible[0] = False
    # Measure ALL eligible components, including ones smaller than 100 px.
    # tune_shape.measure_candidates intentionally excludes those small regions.
    candidate_labels = np.where(eligible[labels], labels, 0)
    keep = np.zeros(len(areas), dtype=bool)
    for region in measure.regionprops(candidate_labels):
        if (region.eccentricity >= config["min_eccentricity"]
                and region.axis_major_length >= config["min_length"]):
            keep[region.label] = True
    seed = keep[labels]
    if seed.any():
        seed = morphology.binary_closing(seed, footprint=FOOTPRINT)
    # Limited growth using the new directional response, rather than a global
    # low threshold that could accept unrelated background pixels.
    return grow_mask(seed, score, low_threshold=0.75 * config["threshold"],
                     steps=GROWTH_STEPS)


# ==============================
# PREDICTION VARIANTS
# ==============================


def predict_variants(image):
    """Compare two existing rules and two directional rescue variants.

    Preprocessing is computed once. The rescue variants preserve all positive
    predictions of the spatial baseline and only try directional recovery when
    that baseline returns an empty mask. No ground truth is used here.
    """
    filtered = bilateral_filter(preprocess(image))
    middle = morphology.black_tophat(filtered, footprint=morphology.disk(7))
    features = measure_candidates(middle > HIGH_THRESHOLD)
    original_seed = filter_candidates(features, SHAPE_CONFIG)
    empty = np.zeros_like(original_seed)
    spatial = image_level = empty

    if original_seed.any():
        coarse = morphology.black_tophat(filtered, footprint=morphology.disk(10))
        support = (middle > LOW_THRESHOLD) | (coarse > 0.16)

        def confirm(threshold):
            seed = filter_candidates(measure_candidates(coarse > threshold), SHAPE_CONFIG)
            return grow_mask(seed, coarse, low_threshold=0.75 * threshold,
                             steps=GROWTH_STEPS)

        def refine(seed):
            return grow_mask(seed, support, low_threshold=0.5, steps=GROWTH_STEPS)

        # Reproduce the two variants from tune_selective_fusion.py exactly.
        spatial = refine(selective_seed(features, confirm(0.18), spatial=True))
        image_level = refine(selective_seed(features, confirm(0.22), spatial=False))

    yield spatial
    yield image_level

    if spatial.any():
        # No additional regions are introduced on existing positive images.
        yield spatial
        yield spatial
    else:
        # Only now compute the new directional features. Reuse them for both
        # recovery rules; this is faster than running a separate pipeline.
        score = directional_response(filtered)
        yield recover_directional(score, STRICT)
        yield recover_directional(score, BALANCED)


# ==============================
# QUICK SCREENING (OPTIONAL)
# ==============================


def quick_subset(development):
    """Select previous spatial-baseline errors and 8 TP + 16 TN controls."""
    if not ERROR_FILE.exists():
        raise FileNotFoundError(f"Quick mode needs {ERROR_FILE}; run full mode instead.")
    allowed = {p.resolve(): p for p in development}
    errors = set()
    with ERROR_FILE.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["configuration"] != NAMES[0]:
                continue
            path = Path(row["image"]).resolve()
            if path not in allowed:
                raise ValueError(f"Previous error is not in the development split: {path}")
            errors.add(allowed[path])
    if not errors:
        raise ValueError("No matching errors found; run full mode instead.")
    positives, negatives = [], []
    for path in development:
        if path not in errors:
            (positives if load_ground_truth(path).any() else negatives).append(path)
    rng = np.random.default_rng(42)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    chosen = errors | set(positives[:8]) | set(negatives[:16])
    print(f"Quick screening: {len(errors)} previous errors + "
          f"{len(positives[:8])} TP controls + {len(negatives[:16])} TN controls", flush=True)
    return [p for p in development if p in chosen]


# ==============================
# EVALUATION AND CHECKPOINTS
# ==============================


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state), encoding="utf-8")
    temp.replace(path)


def export_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    paths = sorted(DATASET_PATH.rglob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No JPG images in {DATASET_PATH}")
    development, test = split_dataset(paths)
    selected = quick_subset(development) if args.quick else development
    if not selected:
        raise ValueError("No development images selected.")
    prefix = "directional_quick" if args.quick else "directional"
    checkpoint = Path(prefix + "_checkpoint.json")
    results_file = Path(prefix + "_results.csv")
    errors_file = Path(prefix + "_errors.csv")

    root = Path(__file__).resolve().parent
    sources = ("df_det.py", "tune_shape.py", "tune_refinement.py",
               "tune_selective_fusion.py", Path(__file__).name)
    signature = dict(names=list(NAMES), paths=[str(p) for p in selected],
                     source_hashes={s: hashlib.sha256((root / s).read_bytes()).hexdigest()
                                    for s in sources})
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
    print(f"Development selected: {total} | Test (unused): {len(test)} | Resume: {first}",
          flush=True)
    start = perf_counter()
    for index in range(first, total):
        path = selected[index]
        actual = load_ground_truth(path)
        actual_defective = bool(actual.any())
        # Ground truth is only used for scoring, not to choose the detector.
        for name, predicted, stats in zip(NAMES, predict_variants(io.imread(path)), state["stats"]):
            if predicted.shape != actual.shape:
                raise ValueError(f"Image/mask shape mismatch: {path}")
            positive = bool(predicted.any())
            if actual_defective:
                key = "tp" if positive else "fn"
                iou, _, _ = evaluate_mask(predicted, actual)
                stats["iou_sum"] += float(iou)
                stats["iou_count"] += 1
            else:
                key = "fp" if positive else "tn"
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
        print("Quick results are screening scores only; use full mode before selecting a rule.")


if __name__ == "__main__":
    main()
