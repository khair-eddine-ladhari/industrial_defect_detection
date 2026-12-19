"""Compare global AND and selective, spatial confirmation on development data.

Run beside df_det.py, tune_shape.py, and tune_refinement.py:
    python tune_selective_fusion.py

All variants start from the existing radius-7 detector. No test images are read.
The classifier uses only image responses; annotations are used for evaluation.
"""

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
from tune_shape import measure_candidates, filter_candidates, FOOTPRINT
from tune_refinement import (
    HIGH_THRESHOLD, LOW_THRESHOLD, GROWTH_STEPS, SHAPE_CONFIG,
    grow_mask, summarize,
)


# ==============================
# EXPERIMENT SETTINGS
# ==============================

NAMES = (
    "Hybrid growth baseline",
    "Global AND 0.18",
    "Global AND 0.22",
    "Selective image AND 0.22",
    "Selective spatial AND 0.18",
    "Selective spatial AND 0.22",
)
CHECKPOINT = Path("selective_fusion_checkpoint.json")
RESULTS = Path("selective_fusion_results.csv")
ERRORS = Path("selective_fusion_errors.csv")


# ==============================
# FEATURE EXTRACTION AND FUSION
# ==============================


def accepted_regions(features):
    """Return the large and thin-crack rules used in Shape strict."""
    labels, areas, eccentricities, lengths = features
    large = areas >= SHAPE_CONFIG["large_area"]
    thin = (
        (areas >= SHAPE_CONFIG["small_area"])
        & (eccentricities >= SHAPE_CONFIG["eccentricity"])
        & (lengths >= SHAPE_CONFIG["length"])
    )
    large[0] = thin[0] = False
    return large, thin


def selective_seed(features, coarse_mask, spatial=True):
    """Keep large R7 candidates; confirm smaller R7 candidates using R10.

    Spatial confirmation requires an overlap with an accepted R10 mask.
    Image-level confirmation only requires a nonempty R10 mask anywhere.
    All candidate decisions are independent of the ground-truth annotation.
    """
    labels = features[0]
    large, thin = accepted_regions(features)

    if spatial:
        # Which original radius-7 components overlap the radius-10 mask?
        supported = np.bincount(labels[coarse_mask], minlength=len(large)) > 0
    else:
        supported = bool(coarse_mask.any())

    keep = large | (thin & supported)
    keep[0] = False
    seed = keep[labels]
    if seed.any():
        seed = morphology.binary_closing(seed, footprint=FOOTPRINT)
    return seed


def predict_variants(image):
    """Yield predicted masks in the same order as NAMES."""
    filtered = bilateral_filter(preprocess(image))
    middle = morphology.black_tophat(filtered, footprint=morphology.disk(7))
    features = measure_candidates(middle > HIGH_THRESHOLD)
    seed = filter_candidates(features, SHAPE_CONFIG)

    # Every new rule requires an existing radius-7 candidate. If none exists,
    # all six predictions are empty, so there is no need to compute radius 10.
    if not seed.any():
        for _ in NAMES:
            yield seed
        return

    coarse = morphology.black_tophat(filtered, footprint=morphology.disk(10))
    support = (middle > LOW_THRESHOLD) | (coarse > 0.16)

    def refine(s):
        # Same growth rule as the best previous segmentation configuration.
        return grow_mask(s, support, low_threshold=0.5, steps=GROWTH_STEPS)

    def coarse_detection(threshold):
        # Exactly the same radius-10 rules and low/high ratio as the last test.
        s = filter_candidates(measure_candidates(coarse > threshold), SHAPE_CONFIG)
        return grow_mask(s, coarse, low_threshold=0.75 * threshold, steps=GROWTH_STEPS)

    base = refine(seed)
    c18 = coarse_detection(0.18)
    c22 = coarse_detection(0.22)
    empty = np.zeros_like(base)

    # Global AND is an image-level decision, not a pixelwise intersection.
    # For accepted images retain the radius-7 + radius-10 hybrid growth mask.
    yield base
    yield base if c18.any() else empty
    yield base if c22.any() else empty

    # Keep every large candidate; only require confirmation for small ones.
    yield refine(selective_seed(features, c22, spatial=False))
    yield refine(selective_seed(features, c18, spatial=True))
    yield refine(selective_seed(features, c22, spatial=True))


# ==============================
# DEVELOPMENT EVALUATION
# ==============================


def save_checkpoint(state):
    temporary = CHECKPOINT.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(CHECKPOINT)


def export_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    paths = sorted(DATASET_PATH.rglob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No JPG images in {DATASET_PATH}")
    development, test = split_dataset(paths)
    if not development:
        raise ValueError("The development set is empty.")

    # Reject stale checkpoints if the code, variants, or selected paths change.
    root = Path(__file__).resolve().parent
    sources = ("df_det.py", "tune_shape.py", "tune_refinement.py", Path(__file__).name)
    signature = dict(
        names=list(NAMES), paths=[str(p) for p in development],
        source_hashes={s: hashlib.sha256((root / s).read_bytes()).hexdigest() for s in sources},
    )
    if CHECKPOINT.exists():
        state = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError(f"Experiment changed. Rename/delete {CHECKPOINT} to restart.")
    else:
        state = dict(signature=signature, next_index=0, errors=[],
                     stats=[dict(tp=0, tn=0, fp=0, fn=0, iou_sum=0.0, iou_count=0)
                            for _ in NAMES])

    first = state["next_index"]
    total = len(development)
    print(f"Development: {total} | Test (unused): {len(test)} | Resume: {first}", flush=True)
    start = perf_counter()
    for index in range(first, total):
        path = development[index]
        image = io.imread(path)
        actual = load_ground_truth(path)
        actual_defective = bool(actual.any())

        for name, predicted, stats in zip(NAMES, predict_variants(image), state["stats"]):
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
        save_checkpoint(state)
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

    export_csv(RESULTS, rows, list(rows[0]))
    export_csv(ERRORS, state["errors"], ["configuration", "image", "error"])
    print(f"\nSaved {RESULTS} and {ERRORS}. No test images evaluated.")


if __name__ == "__main__":
    main()
