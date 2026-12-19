"""Short, resumable grid search for the classical defect detector (V1).

Place this file beside df_det.py. Only development images are evaluated.
The baseline configuration is included to verify that the pipeline is unchanged.
"""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from skimage import io, measure, morphology

from df_det import (
    DATASET_PATH, split_dataset, load_ground_truth, preprocess,
    bilateral_filter, evaluate_mask,
)

# Six fine-search combinations plus the original baseline as a control.
CONFIGS = sorted({(t, a) for t in (0.15, 0.16, 0.17) for a in (250, 300)}
                 | {(0.16, 200)})
CHECKPOINT = Path("tune_fast_checkpoint.json")
RESULTS = Path("tune_fast_results.csv")
FOOTPRINT = np.ones((3, 5), dtype=bool)


def component_sizes(mask):
    """Label once per threshold and count pixels in each connected region."""
    labels = measure.label(mask, connectivity=2)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # Background must never be kept.
    return labels, sizes


def clean_from_labels(labels, sizes, min_size):
    """Same area filter and closing as df_det.clean_mask, reusing labels."""
    keep = sizes >= min_size
    keep[0] = False
    cleaned = keep[labels]
    if cleaned.any():
        cleaned = morphology.binary_closing(cleaned, footprint=FOOTPRINT)
    return cleaned


def save_checkpoint(state):
    # Write atomically so an interruption does not corrupt the last checkpoint.
    temporary = CHECKPOINT.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(CHECKPOINT)


def main():
    image_paths = sorted(DATASET_PATH.rglob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPG images in {DATASET_PATH}")
    development, test = split_dataset(image_paths)
    if not development:
        raise ValueError("Development set is empty.")

    # Save the configuration and paths to prevent resuming a different grid/split.
    # Delete the checkpoint if you change preprocessing or the dataset contents.
    signature = {
        "version": 1,
        "configurations": [list(c) for c in CONFIGS],
        "development_paths": [str(p) for p in development],
    }
    if CHECKPOINT.exists():
        state = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        if state.get("signature") != signature:
            raise ValueError("Grid or split changed. Rename/delete the old checkpoint before restarting.")
    else:
        state = {
            "signature": signature,
            "next_index": 0,
            "stats": [dict(tp=0, tn=0, fp=0, fn=0, iou_sum=0.0, iou_count=0)
                      for _ in CONFIGS],
        }

    first = state["next_index"]
    print(f"Development: {len(development)} | Test (unused): {len(test)}", flush=True)
    print(f"Configurations: {len(CONFIGS)} | Resuming after {first} images", flush=True)
    start = perf_counter()

    for index in range(first, len(development)):
        path = development[index]
        image = io.imread(path)
        actual = load_ground_truth(path)
        positive = bool(actual.any())

        # Expensive preprocessing and black top-hat run only once per image.
        filtered = bilateral_filter(preprocess(image))
        response = morphology.black_tophat(filtered, footprint=morphology.disk(7))
        if response.shape != actual.shape:
            raise ValueError(f"Image and mask dimensions differ: {path}")

        previous_threshold = None
        for (threshold, area), stats in zip(CONFIGS, state["stats"]):
            if threshold != previous_threshold:
                labels, sizes = component_sizes(response > threshold)
                previous_threshold = threshold

            predicted = clean_from_labels(labels, sizes, area)
            detected = bool(predicted.any())
            key = "tp" if positive and detected else "fn" if positive else "fp" if detected else "tn"
            stats[key] += 1
            if positive:
                iou, _, _ = evaluate_mask(predicted, actual)
                stats["iou_sum"] += float(iou)
                stats["iou_count"] += 1

        # Checkpoint only after ALL configurations for this image are complete.
        state["next_index"] = index + 1
        save_checkpoint(state)
        seconds = (perf_counter() - start) / (index + 1 - first)
        remaining = seconds * (len(development) - index - 1) / 60
        print(f"Processed: {index + 1}/{len(development)} | "
              f"{seconds:.2f} s/image | estimated remaining: {remaining:.1f} min",
              flush=True)

    ranking = []
    for (threshold, area), stats in zip(CONFIGS, state["stats"]):
        tp, tn, fp, fn = (stats[k] for k in ("tp", "tn", "fp", "fn"))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        ranking.append(dict(threshold=threshold, min_size=area, tp=tp, tn=tn,
                            fp=fp, fn=fn, accuracy=(tp + tn) / (tp + tn + fp + fn),
                            precision=precision, recall=recall, f1=f1,
                            mean_iou=stats["iou_sum"] / stats["iou_count"]
                            if stats["iou_count"] else 0.0))
    ranking.sort(key=lambda r: (r["f1"], r["recall"]), reverse=True)

    print("\nThreshold | Area | Precision | Recall | F1 | Mean IoU | FP | FN")
    for r in ranking:
        print(f"{r['threshold']:.2f} | {r['min_size']} | {r['precision']:.2%} | "
              f"{r['recall']:.2%} | {r['f1']:.2%} | {r['mean_iou']:.2%} | "
              f"{r['fp']} | {r['fn']}")
    eligible = [r for r in ranking if r["recall"] >= 0.80]
    if eligible:
        r = eligible[0]
        print(f"\nBest F1 with recall >= 80%: threshold={r['threshold']}, area={r['min_size']}")
    else:
        print("\nNo configuration reached 80% recall.")

    # CSV stores fractional metrics (0 to 1), not formatted percentages.
    with RESULTS.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)
    print(f"\nResults saved to {RESULTS}. No test images evaluated.")


if __name__ == "__main__":
    main()
