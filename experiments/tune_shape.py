"""Compare area-only and shape-aware defect detection on development images.

Place this file beside df_det.py. Run: python tune_shape.py
The test set is never evaluated. Checkpoints allow interrupted runs to resume.
"""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from skimage import io, measure, morphology

from df_det import (
    DATASET_PATH,
    split_dataset,
    load_ground_truth,
    preprocess,
    bilateral_filter,
    blackhat_segmentation,
    evaluate_mask,
)


# ==============================
# EXPERIMENT SETTINGS
# ==============================

THRESHOLD = 0.16
FOOTPRINT = np.ones((3, 5), dtype=bool)
CHECKPOINT = Path("shape_checkpoint.json")
RESULTS_FILE = Path("shape_results.csv")

# Each configuration is applied to every image, regardless of its true label.
# A region is kept if it passes the area rule OR the optional thin-crack rule.
CONFIGS = [
    dict(name="Baseline", large_area=300, small_area=None, eccentricity=None, length=None),
    dict(name="Area only 250", large_area=250, small_area=None, eccentricity=None, length=None),
    dict(name="Shape strict", large_area=300, small_area=150, eccentricity=0.98, length=40),
    dict(name="Shape balanced", large_area=300, small_area=100, eccentricity=0.95, length=30),
]


# ==============================
# REGION MEASUREMENTS
# ==============================


def measure_candidates(mask):
    # Label connected pixels just once per image (8-neighbor connectivity).
    labels = measure.label(mask, connectivity=2)
    areas = np.bincount(labels.ravel())
    areas[0] = 0  # Label zero is the background, never a defect.

    eccentricities = np.zeros(len(areas))
    lengths = np.zeros(len(areas))

    # Measure shape only for regions that could pass the small-crack rules.
    # Larger regions already pass the baseline area rule.
    eligible = (areas >= 100) & (areas < 300)
    candidate_labels = np.where(eligible[labels], labels, 0)

    for region in measure.regionprops(candidate_labels):
        eccentricities[region.label] = region.eccentricity
        lengths[region.label] = region.axis_major_length

    return labels, areas, eccentricities, lengths


def filter_candidates(features, config):
    labels, areas, eccentricities, lengths = features

    # Rule 1: retain sufficiently large regions, as in the original detector.
    keep = areas >= config["large_area"]

    # Rule 2: optionally retain smaller, sufficiently long and thin regions.
    if config["small_area"] is not None:
        thin_crack = (
            (areas >= config["small_area"])
            & (eccentricities >= config["eccentricity"])
            & (lengths >= config["length"])
        )
        keep |= thin_crack

    keep[0] = False
    cleaned = keep[labels]

    # Keep the original closing operation so the comparison is fair.
    if cleaned.any():
        cleaned = morphology.binary_closing(cleaned, footprint=FOOTPRINT)

    return cleaned


# ==============================
# EVALUATION AND CHECKPOINTING
# ==============================


def save_checkpoint(state):
    # Replace the old checkpoint only after the new one is fully written.
    temporary = CHECKPOINT.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(CHECKPOINT)


def main():
    image_paths = sorted(DATASET_PATH.rglob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPG images found in {DATASET_PATH}")

    development_images, test_images = split_dataset(image_paths)
    if not development_images:
        raise ValueError("The development set is empty.")

    # Resume only if the experiment and development paths are unchanged.
    # Delete the checkpoint if preprocessing or dataset contents change.
    signature = {
        "version": 1,
        "threshold": THRESHOLD,
        "configurations": CONFIGS,
        "development_paths": [str(p) for p in development_images],
    }

    if CHECKPOINT.exists():
        state = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        if state["signature"] != signature:
            raise ValueError("Experiment changed. Rename or delete shape_checkpoint.json.")
    else:
        state = {
            "signature": signature,
            "next_index": 0,
            "stats": [dict(tp=0, tn=0, fp=0, fn=0, iou_sum=0.0, iou_count=0)
                      for _ in CONFIGS],
        }

    first = state["next_index"]
    total = len(development_images)
    print(f"Development: {total} | Test (unused): {len(test_images)}", flush=True)
    print(f"Configurations: {len(CONFIGS)} | Resuming after {first} images", flush=True)
    start = perf_counter()

    for index in range(first, total):
        image_path = development_images[index]
        image = io.imread(image_path)
        ground_truth = load_ground_truth(image_path)
        actual_defective = bool(ground_truth.any())

        # Expensive preprocessing, segmentation and labeling run only once.
        filtered = bilateral_filter(preprocess(image))
        binary_mask = blackhat_segmentation(filtered, threshold=THRESHOLD)
        if binary_mask.shape != ground_truth.shape:
            raise ValueError(f"Image/mask shape mismatch: {image_path}")
        features = measure_candidates(binary_mask)

        for config, stats in zip(CONFIGS, state["stats"]):
            # The detector sees only image-derived features, never the annotation.
            predicted_mask = filter_candidates(features, config)
            predicted_defective = bool(predicted_mask.any())

            if actual_defective and predicted_defective:
                stats["tp"] += 1
            elif not actual_defective and not predicted_defective:
                stats["tn"] += 1
            elif not actual_defective and predicted_defective:
                stats["fp"] += 1
            else:
                stats["fn"] += 1

            # Mean IoU includes all actually defective images, even missed ones.
            if actual_defective:
                iou, _, _ = evaluate_mask(predicted_mask, ground_truth)
                stats["iou_sum"] += float(iou)
                stats["iou_count"] += 1

        # Save only after all configurations for this image have finished.
        state["next_index"] = index + 1
        save_checkpoint(state)
        seconds = (perf_counter() - start) / (index + 1 - first)
        minutes_left = seconds * (total - index - 1) / 60
        print(f"Processed: {index + 1}/{total} | {seconds:.2f} s/image | "
              f"Estimated remaining: {minutes_left:.1f} min", flush=True)

    # ==============================
    # CALCULATE AND COMPARE RESULTS
    # ==============================
    ranking = []
    for config, stats in zip(CONFIGS, state["stats"]):
        tp, tn, fp, fn = (stats[key] for key in ("tp", "tn", "fp", "fn"))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        ranking.append(dict(
            **config, threshold=THRESHOLD, tp=tp, tn=tn, fp=fp, fn=fn,
            accuracy=(tp + tn) / (tp + tn + fp + fn),
            precision=precision, recall=recall, f1=f1,
            mean_iou=stats["iou_sum"] / stats["iou_count"] if stats["iou_count"] else 0.0,
        ))

    ranking.sort(key=lambda r: (r["f1"], r["recall"]), reverse=True)
    for r in ranking:
        print(f"\n{r['name']}")
        print(f"Accuracy:       {r['accuracy']:.2%}")
        print(f"Precision:      {r['precision']:.2%}")
        print(f"Recall:         {r['recall']:.2%}")
        print(f"F1-score:       {r['f1']:.2%}")
        print(f"Mean IoU:       {r['mean_iou']:.2%}")
        print(f"False positives: {r['fp']}")
        print(f"False negatives: {r['fn']}")
        print("-" * 35)

    # CSV stores metric fractions (0–1), rather than formatted percentages.
    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)
    print(f"\nResults saved to {RESULTS_FILE}. Test images remain untouched.")


if __name__ == "__main__":
    main()
