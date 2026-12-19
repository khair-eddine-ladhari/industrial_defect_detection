"""V1.1 development experiment: bridge fragmented cracks and refine masks.

Place next to df_det.py and tune_shape.py. Run python tune_refinement.py.
Only the original development split is used. V1 and its test results are kept.
"""

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage
from skimage import io, morphology

from df_det import (
    DATASET_PATH, split_dataset, load_ground_truth, preprocess,
    bilateral_filter, evaluate_mask,
)
from tune_shape import measure_candidates, filter_candidates, FOOTPRINT


# ==============================
# EXPERIMENT PARAMETERS
# ==============================

HIGH_THRESHOLD = 0.16
LOW_THRESHOLD = 0.12
GROWTH_STEPS = 3
SHAPE_CONFIG = dict(large_area=300, small_area=150, eccentricity=0.98, length=40)
NAMES = ["V1 Shape strict", "Bridge first", "V1 + mask growth", "Bridge first + mask growth"]
CHECKPOINT = Path("refinement_checkpoint.json")
RESULTS = Path("refinement_results.csv")
DIAGNOSTICS = Path("refinement_errors.csv")


# ==============================
# DETECTION AND MASK REFINEMENT
# ==============================


def blackhat_response(image):
    """Use exactly the same preprocessing and disk as V1."""
    filtered = bilateral_filter(preprocess(image))
    return morphology.black_tophat(filtered, footprint=morphology.disk(7))


def grow_mask(seed, response, low_threshold=LOW_THRESHOLD, steps=GROWTH_STEPS):
    """Recover nearby low-contrast pixels, but never create a new defect.

    At each step, grow into an 8-connected neighboring pixel only if its
    black top-hat response exceeds the lower threshold. Limit the growth
    distance so a seed cannot spread freely through the background.
    """
    seed = np.asarray(seed, dtype=bool)
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if not seed.any() or steps == 0:
        return seed.copy()
    allowed = (response > low_threshold) | seed
    return ndimage.binary_dilation(
        seed, structure=np.ones((3, 3), dtype=bool),
        iterations=steps, mask=allowed,
    )


def predict_variants(response):
    # V1: reject unsuitable regions before the final 3 x 5 closing.
    strong = response > HIGH_THRESHOLD
    baseline = filter_candidates(measure_candidates(strong), SHAPE_CONFIG)

    # V1.1: connect nearby fragments BEFORE measuring and filtering regions.
    # The existing filter still performs the original final closing.
    bridged = morphology.binary_closing(strong, footprint=FOOTPRINT)
    bridge_mask = filter_candidates(measure_candidates(bridged), SHAPE_CONFIG)

    # Mask growth is only a segmentation refinement. It preserves the
    # classification decision because an empty seed remains empty.
    return (
        baseline,
        bridge_mask,
        grow_mask(baseline, response),
        grow_mask(bridge_mask, response),
    )


# ==============================
# DEVELOPMENT EVALUATION
# ==============================


def safe_div(a, b):
    return a / b if b else 0.0


def summarize(name, stats):
    tp, tn, fp, fn = (stats[k] for k in ("tp", "tn", "fp", "fn"))
    return dict(
        name=name, tp=tp, tn=tn, fp=fp, fn=fn,
        accuracy=safe_div(tp + tn, tp + tn + fp + fn),
        precision=safe_div(tp, tp + fp),
        recall=safe_div(tp, tp + fn),
        f1=safe_div(2 * tp, 2 * tp + fp + fn),
        mean_iou=safe_div(stats["iou_sum"], stats["iou_count"]),
    )


def save_checkpoint(state):
    # Atomic replacement prevents a partially written checkpoint on interruption.
    temporary = CHECKPOINT.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(CHECKPOINT)


def export_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    paths = sorted(DATASET_PATH.rglob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No JPG images found in {DATASET_PATH}")
    development_images, test_images = split_dataset(paths)
    if not development_images:
        raise ValueError("The development split is empty.")

    # Detect changes to the experiment or its dependency files before resuming.
    source_dir = Path(__file__).resolve().parent
    signature = dict(
        source_hashes={name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
                       for name in ("df_det.py", "tune_shape.py", Path(__file__).name)},
        paths=[str(p) for p in development_images],
        names=NAMES,
    )
    if CHECKPOINT.exists():
        state = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError("Experiment changed; rename/delete refinement_checkpoint.json to restart.")
    else:
        state = dict(signature=signature, next_index=0,
                     stats=[dict(tp=0, tn=0, fp=0, fn=0, iou_sum=0.0, iou_count=0)
                            for _ in NAMES], errors=[])

    first = state["next_index"]
    total = len(development_images)
    print(f"Development: {total} | Test (unused): {len(test_images)}", flush=True)
    print(f"Configurations: {len(NAMES)} | Resuming after {first} images", flush=True)
    start = perf_counter()

    for index in range(first, total):
        path = development_images[index]
        response = blackhat_response(io.imread(path))
        actual = load_ground_truth(path)
        if actual.shape != response.shape:
            raise ValueError(f"Image/mask shape mismatch: {path}")
        actual_defective = bool(actual.any())

        # The expensive bilateral and black top-hat operations run only once.
        # Ground truth is used for evaluation only, not candidate selection.
        for name, predicted, stats in zip(NAMES, predict_variants(response), state["stats"]):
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
        save_checkpoint(state)
        elapsed_per_image = (perf_counter() - start) / (index + 1 - first)
        remaining = elapsed_per_image * (total - index - 1) / 60
        print(f"Processed: {index + 1}/{total} | {elapsed_per_image:.2f} s/image | "
              f"Estimated remaining: {remaining:.1f} min", flush=True)

    # Keep the baseline first for a direct, reproducible comparison.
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
    export_csv(DIAGNOSTICS, state["errors"], ["configuration", "image", "error"])
    print(f"\nSaved {RESULTS} and {DIAGNOSTICS}. No test images evaluated.")


if __name__ == "__main__":
    main()
