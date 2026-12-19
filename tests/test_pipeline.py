"""Synthetic regression tests. No real dataset or GUI is required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from skimage import io

import evaluate_final as evaluator
import predict_final as detector


class DetectorTests(unittest.TestCase):
    def test_flat_image_is_normal(self):
        # A uniform image has no dark structures to segment.
        image = np.full((64, 64), 128, dtype=np.uint8)
        classification, mask, regions = detector.detect_defects(image)
        self.assertEqual(classification, "Non-defective")
        self.assertEqual(mask.shape, image.shape)
        self.assertEqual(mask.dtype, np.bool_)
        self.assertFalse(mask.any())
        self.assertEqual(len(regions), 0)

    def test_growth_preserves_seed_and_respects_support(self):
        seed = np.zeros((15, 15), dtype=bool)
        seed[7, 7] = True
        allowed = np.zeros_like(seed)
        allowed[7, 7:14] = True
        grown = detector.grow_mask(seed, allowed)
        self.assertTrue(np.all(grown[seed]))
        self.assertFalse(np.any(grown & ~(seed | allowed)))
        self.assertTrue(grown[7, 10])
        self.assertFalse(grown[7, 11])
        self.assertFalse(detector.grow_mask(np.zeros_like(seed), allowed).any())

    def test_candidate_rules(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[10:30, 10:30] = True  # Large object (400 px).
        mask[50:54, 10:60] = True  # Thin object (200 px).
        mask[70:74, 70:74] = True  # Small noise (16 px).
        labels, areas, eccentricities, lengths = detector.measure_candidates(mask)
        large, thin = detector.accepted_regions((labels, areas, eccentricities, lengths))
        self.assertTrue(large[labels[15, 15]])
        self.assertTrue(thin[labels[51, 20]])
        self.assertFalse((large | thin)[labels[71, 71]])
        self.assertFalse((large | thin)[0])

    def test_split_is_reproducible_and_group_disjoint(self):
        paths = [Path(f"dataset/kos{i:02}/Part{j}.jpg")
                 for i in range(10) for j in range(3)]
        development, test = evaluator.split_dataset(paths)
        self.assertEqual((development, test), evaluator.split_dataset(paths))
        self.assertEqual(set(development + test), set(paths))
        self.assertTrue({p.parent for p in development}.isdisjoint(
            {p.parent for p in test}))

    def test_evaluation_metrics(self):
        # Build four synthetic cases with one TP, TN, FP and FN each.
        with TemporaryDirectory() as directory:
            paths = []
            masks = []
            for i, (actual, predicted) in enumerate(
                    [(True, True), (False, False), (False, True), (True, False)]):
                path = Path(directory) / f"Part{i}.jpg"
                io.imsave(path, np.full((16, 16), 128, dtype=np.uint8), check_contrast=False)
                gt = np.zeros((16, 16), dtype=bool)
                pm = np.zeros_like(gt)
                if actual:
                    gt[5:9, 5:9] = True
                if predicted:
                    pm[5:9, 5:9] = True
                io.imsave(path.with_name(path.stem + "_label.bmp"),
                          gt.astype(np.uint8) * 255, check_contrast=False)
                paths.append(path)
                masks.append(("Defective" if predicted else "Non-defective", pm, []))
            with patch.object(evaluator, "detect_defects", side_effect=masks):
                metrics, rows = evaluator.evaluate_dataset(paths)
            for key in ("tp", "tn", "fp", "fn"):
                self.assertEqual(metrics[key], 1)
            for key in ("accuracy", "precision", "recall", "f1", "mean_iou"):
                self.assertAlmostEqual(metrics[key], 0.5)
            self.assertEqual(len(rows), 4)


if __name__ == "__main__":
    unittest.main()
