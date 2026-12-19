"""Evaluate the frozen V1.1 detector on the original component-level split.

Usage:
    python evaluate_final.py
    python evaluate_final.py --split development

The default test split was previously used to evaluate V1.0, so its V1.1
results are a repeat evaluation, not a fresh independent validation.
Do not change the frozen configuration based on these test results.
"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from skimage import io

from predict_final import CONFIGURATION, detect_defects


# ==============================
# DATASET AND ORIGINAL SPLIT
# ==============================


def split_dataset(image_paths):
    # Exactly the same group-based split used in df_det.py (seed 42, 70/30).
    groups = sorted(set(path.parent for path in image_paths))
    rng = np.random.default_rng(42)
    rng.shuffle(groups)
    split = int(len(groups) * 0.7)
    development_groups = set(groups[:split])
    test_groups = set(groups[split:])
    development = [p for p in image_paths if p.parent in development_groups]
    test = [p for p in image_paths if p.parent in test_groups]
    return development, test


def load_ground_truth(image_path):
    # Annotations are used only after the detector makes its prediction.
    mask_path = image_path.with_name(image_path.stem + "_label.bmp")
    return io.imread(mask_path, as_gray=True) > 0


def safe_div(a, b):
    return a / b if b else 0.0


# ==============================
# EVALUATION
# ==============================


def evaluate_dataset(image_paths):
    if not image_paths:
        raise ValueError("The selected split contains no images.")

    counts = dict(tp=0, tn=0, fp=0, fn=0)
    rows = []
    iou_scores = []
    processing_times = []
    start = perf_counter()

    for index, path in enumerate(image_paths, start=1):
        image = io.imread(path)

        # Measure detector time only; file I/O and evaluation are excluded.
        t0 = perf_counter()
        classification, predicted, regions = detect_defects(image)
        seconds = perf_counter() - t0
        processing_times.append(seconds)

        actual = load_ground_truth(path)
        if predicted.shape != actual.shape:
            raise ValueError(f"Image/mask shape mismatch: {path}")
        actual_positive = bool(actual.any())
        predicted_positive = classification == "Defective"

        if actual_positive:
            outcome = "tp" if predicted_positive else "fn"
            # Include missed defects as zero IoU. Exclude normal images.
            intersection = np.count_nonzero(predicted & actual)
            union = np.count_nonzero(predicted | actual)
            iou = intersection / (union + 1e-8)
            iou_scores.append(float(iou))
        else:
            outcome = "fp" if predicted_positive else "tn"
            iou = None

        counts[outcome] += 1
        rows.append(dict(
            image=str(path), actual="Defective" if actual_positive else "Non-defective",
            predicted=classification, outcome=outcome.upper(),
            regions=len(regions), iou=iou, seconds=seconds,
        ))

        if index % 10 == 0 or index == len(image_paths):
            elapsed = perf_counter() - start
            remaining = elapsed / index * (len(image_paths) - index) / 60
            print(f"Processed: {index}/{len(image_paths)} | "
                  f"{np.mean(processing_times):.3f} s/image | "
                  f"Estimated remaining: {remaining:.1f} min", flush=True)

    tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
    total = len(rows)
    metrics = dict(
        configuration=CONFIGURATION, total=total, **counts,
        accuracy=safe_div(tp + tn, total),
        precision=safe_div(tp, tp + fp),
        recall=safe_div(tp, tp + fn),
        f1=safe_div(2 * tp, 2 * tp + fp + fn),
        mean_iou=float(np.mean(iou_scores)) if iou_scores else None,
        time_per_image=float(np.mean(processing_times)),
    )
    return metrics, rows


def print_results(metrics):
    print("\n========== FINAL EVALUATION RESULTS ==========")
    print("Configuration:", metrics["configuration"])
    print("Total images:", metrics["total"])
    for key, title in (("tp", "True positives"), ("tn", "True negatives"),
                       ("fp", "False positives"), ("fn", "False negatives")):
        print(f"{title}: {metrics[key]}")
    print("-" * 44)
    for key, title in (("accuracy", "Accuracy"), ("precision", "Precision"),
                       ("recall", "Recall"), ("f1", "F1-score"),
                       ("mean_iou", "Mean IoU")):
        value = metrics[key]
        text = f"{value:.2%}" if value is not None else "N/A"
        print(f"{title:16s}{text}")
    print(f"Time per image: {metrics['time_per_image']:.3f} seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--split", choices=("development", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    paths = sorted(args.dataset.rglob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No JPG images in {args.dataset}")
    development, test = split_dataset(paths)
    selected = development if args.split == "development" else test
    print(f"Development: {len(development)} | Test: {len(test)}")
    print(f"Evaluating {args.split}: {len(selected)} images")
    if args.split == "test":
        print("Note: this test split was already used for V1.0 evaluation.")

    metrics, rows = evaluate_dataset(selected)
    print_results(metrics)
    metrics["split"] = args.split
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / f"v1_1_{args.split}"
    json_path = prefix.with_name(prefix.name + "_metrics.json")
    csv_path = prefix.with_name(prefix.name + "_predictions.csv")
    json_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", json_path, "and", csv_path)


if __name__ == "__main__":
    main()
