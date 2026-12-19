"""Industrial surface defect detection — classical computer vision (V1).

This script explores the Kolektor dataset, compares preprocessing and
segmentation methods, cleans the predicted masks and localizes defects.
Ground-truth BMP masks are used for development and evaluation only.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from skimage import color, io, measure, morphology, util
from skimage.filters import gaussian, threshold_local
from skimage.restoration import denoise_bilateral


# ==============================
# EXPERIMENT SETTINGS
# ==============================

DATASET_PATH = Path("dataset")
RANDOM_SEED = 42
DEVELOPMENT_RATIO = 0.7
LOCAL_OFFSETS = [0.03, 0.06, 0.09, 0.12]
BLACKHAT_THRESHOLDS = [0.04, 0.08, 0.12, 0.16]
BEST_THRESHOLD = 0.16  # Current candidate, not validated on the full dataset.
MIN_DEFECT_AREA = 200


# ==============================
# DATASET AND GROUND TRUTH
# ==============================

# Each physical component folder (e.g. kos01) contains JPG images and BMP masks.
# Example: Part0.jpg corresponds to Part0_label.bmp in the same folder.
# Image paths are sorted by name. Masks are annotations, not detector inputs.


def load_ground_truth(image_path):
    # Find the corresponding mask and load it as a Boolean array.
    mask_path = image_path.with_name(image_path.stem + "_label.bmp")
    return io.imread(mask_path, as_gray=True) > 0


def group_by_label(image_paths):
    # Separate defective and normal image paths into two lists (not folders).
    defective_images = []
    normal_images = []

    for image_path in image_paths:
        # Load the mask and check whether it contains a defect.
        mask = load_ground_truth(image_path)
        if np.any(mask):
            defective_images.append(image_path)
        else:
            normal_images.append(image_path)

    return defective_images, normal_images


def split_dataset(image_paths):
    # Identify the physical component folders.
    groups = sorted(set(path.parent for path in image_paths))

    # Shuffle the groups reproducibly.
    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(groups)

    # Split: 70% development, 30% testing, by physical component.
    # Images of the same component must not appear in both sets.
    split = int(len(groups) * DEVELOPMENT_RATIO)
    development_groups = set(groups[:split])
    test_groups = set(groups[split:])

    # Separate image paths without moving any files.
    development_images = [p for p in image_paths if p.parent in development_groups]
    test_images = [p for p in image_paths if p.parent in test_groups]

    return development_images, test_images


# ==============================
# IMAGE PREPROCESSING
# ==============================


def preprocess(image):
    # Convert RGB images to grayscale; leave grayscale images unchanged.
    if image.ndim == 3:
        image = color.rgb2gray(image)

    # Convert integer pixel intensities to floating-point values in [0, 1].
    return util.img_as_float(image)


def bilateral_filter(image):
    # Reduce surface texture while attempting to preserve the crack edges.
    return denoise_bilateral(image, sigma_color=0.05, sigma_spatial=2)


# ==============================
# DEFECT SEGMENTATION
# ==============================


def local_segmentation(image, offset=0.03):
    # Compare pixels against a threshold calculated from nearby intensities.
    threshold = threshold_local(image, block_size=35, offset=offset)
    return image < threshold


def blackhat_segmentation(image, threshold=0.04):
    # Black top-hat = grayscale morphological closing minus the original image.
    # Small dark structures produce brighter responses, so use > threshold.
    footprint = morphology.disk(7)
    blackhat = morphology.black_tophat(image, footprint=footprint)
    return blackhat > threshold


# ==============================
# EVALUATION FUNCTIONS
# ==============================


def evaluate_mask(predicted, actual):
    # Both masks must contain Boolean pixels at matching coordinates.
    if predicted.shape != actual.shape:
        raise ValueError("Predicted and ground-truth masks must have the same shape.")

    predicted = np.asarray(predicted, dtype=bool)
    actual = np.asarray(actual, dtype=bool)

    # TP: correctly detected defect pixels.
    # FP: normal pixels incorrectly detected as defects.
    # FN: actual defect pixels missed by the algorithm.
    tp = np.sum(predicted & actual)
    fp = np.sum(predicted & ~actual)
    fn = np.sum(~predicted & actual)

    # The small epsilon prevents division by zero (same convention as before).
    iou = tp / (tp + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    return iou, precision, recall


def print_metrics(name, predicted, actual):
    iou, precision, recall = evaluate_mask(predicted, actual)

    print(f"\n{name}")
    print(f"IoU:       {iou:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print("-" * 30)


# ==============================
# MORPHOLOGICAL CLEANING
# ==============================


def clean_mask(mask, min_size=MIN_DEFECT_AREA):
    # Remove connected regions containing fewer than min_size pixels.
    # Connectivity=2 includes horizontal, vertical and diagonal neighbors.
    cleaned = morphology.remove_small_objects(
        mask, min_size=min_size, connectivity=2
    )

    # Closing (dilation followed by erosion) connects small gaps in cracks.
    # A 3 x 5 footprint favors the approximately horizontal crack in our sample.
    footprint = np.ones((3, 5), dtype=bool)
    return morphology.binary_closing(cleaned, footprint=footprint)


# ==============================
# DEFECT LOCALIZATION
# ==============================


def locate_defects(mask):
    # Label every connected white region with a unique integer.
    labeled_image = measure.label(mask, connectivity=2)

    # Return the measurements of all detected regions.
    return measure.regionprops(labeled_image)


# ==============================
# DEFECT MEASUREMENTS
# ==============================


def print_defects(regions):
    # Area is measured in pixels; coordinates and axis lengths in pixel units.
    for region in regions:
        print("Defect ID:", region.label)
        print("Area:", region.area)
        print("Bounding box:", region.bbox)
        print("Centroid:", region.centroid)
        print("Major axis:", region.axis_major_length)
        print("Minor axis:", region.axis_minor_length)
        print("-" * 30)


# ==============================
# VISUALIZATION
# ==============================


def show_comparison(images, titles, rows, cols, figsize):
    # Use one reusable plotting function for all comparison experiments.
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)

    for ax, image, title in zip(axes.ravel(), images, titles):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()


def show_defects(image, regions, title):
    # Draw a red bounding box around every detected region.
    fig, ax = plt.subplots(figsize=(5, 10))
    ax.imshow(image, cmap="gray")

    for region in regions:
        # Bounding boxes are returned as (min_row, min_col, max_row, max_col).
        # Matplotlib expects (x, y), i.e. (column, row).
        min_row, min_col, max_row, max_col = region.bbox
        width = max_col - min_col
        height = max_row - min_row

        rectangle = Rectangle(
            (min_col - 0.5, min_row - 0.5),
            width,
            height,
            edgecolor="red",
            facecolor="none",
            linewidth=2,
        )
        ax.add_patch(rectangle)

    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()


# ==============================
# EXECUTION
# ==============================


def main():
    # 1. Collect dataset paths.
    image_paths = sorted(DATASET_PATH.rglob("*.jpg"))
    mask_paths = sorted(DATASET_PATH.rglob("*.bmp"))

    print("Number of images:", len(image_paths))
    print("Number of masks:", len(mask_paths))

    if not image_paths or not mask_paths:
        raise FileNotFoundError("No JPG images or BMP masks found in the dataset folder.")

    print("First image:", image_paths[0])
    print("First mask:", mask_paths[0])

    # 2. Identify the defective and normal images using their ground truth.
    defective_images, normal_images = group_by_label(image_paths)
    print("Defective images:", len(defective_images))
    print("Normal images:", len(normal_images))

    # Split the dataset before developing or tuning the detector.
    development_images, test_images = split_dataset(image_paths)
    print("Development images:", len(development_images))
    print("Test images:", len(test_images))

    # Select one defective and one normal image from the development set only.
    development_set = set(development_images)
    defective_path = next((p for p in defective_images if p in development_set), None)
    normal_path = next((p for p in normal_images if p in development_set), None)

    if defective_path is None or normal_path is None:
        raise ValueError("The development set must contain both defective and normal images.")

    # Load the selected images as NumPy arrays.
    defective_image = io.imread(defective_path)
    normal_image = io.imread(normal_path)

    print("Selected defective image:", defective_path)
    print("Selected normal image:", normal_path)
    print("Defective image shape:", defective_image.shape)
    print("Normal image shape:", normal_image.shape)

    # 3. Convert to grayscale and compare Gaussian and bilateral filtering.
    gray_defective = preprocess(defective_image)
    gray_normal = preprocess(normal_image)

    # Gaussian filtering.
    gaussian_defective = gaussian(gray_defective, sigma=1)
    gaussian_normal = gaussian(gray_normal, sigma=1)

    # Bilateral filtering.
    bilateral_defective = bilateral_filter(gray_defective)
    bilateral_normal = bilateral_filter(gray_normal)

    show_comparison(
        [gray_defective, gaussian_defective, bilateral_defective,
         gray_normal, gaussian_normal, bilateral_normal],
        ["Defective - Original", "Defective - Gaussian", "Defective - Bilateral",
         "Normal - Original", "Normal - Gaussian", "Normal - Bilateral"],
        rows=2, cols=3, figsize=(12, 12),
    )

    # 4. Segmentation experiment: compare local thresholding and black top-hat.
    # Compute each candidate once and reuse it in plots and evaluation.
    local_masks = {
        offset: local_segmentation(bilateral_defective, offset=offset)
        for offset in LOCAL_OFFSETS
    }
    blackhat_masks = {
        threshold: blackhat_segmentation(bilateral_defective, threshold=threshold)
        for threshold in BLACKHAT_THRESHOLDS
    }

    local_defective = local_masks[0.03]
    local_normal = local_segmentation(bilateral_normal)
    blackhat_defective = blackhat_masks[0.04]
    blackhat_normal = blackhat_segmentation(bilateral_normal)

    show_comparison(
        [bilateral_defective, local_defective, blackhat_defective,
         bilateral_normal, local_normal, blackhat_normal],
        ["Defective - Bilateral", "Local Thresholding", "Black Top-Hat",
         "Normal - Bilateral", "Local Thresholding", "Black Top-Hat"],
        rows=2, cols=3, figsize=(12, 10),
    )

    # Compare four local offsets and four black top-hat thresholds.
    show_comparison(
        list(local_masks.values()) + list(blackhat_masks.values()),
        [f"Local: {offset}" for offset in LOCAL_OFFSETS]
        + [f"Blackhat: {threshold}" for threshold in BLACKHAT_THRESHOLDS],
        rows=2, cols=4, figsize=(16, 10),
    )

    # Use the BMP annotation only to evaluate the predicted masks.
    ground_truth = load_ground_truth(defective_path)
    predictions = {
        "Local 0.09": local_masks[0.09],
        "Local 0.12": local_masks[0.12],
        "Blackhat 0.12": blackhat_masks[0.12],
        "Blackhat 0.16": blackhat_masks[0.16],
    }

    for name, predicted in predictions.items():
        print_metrics(name, predicted, ground_truth)

    # 5. Select the current best candidate and clean both predicted masks.
    # Defective image.
    best_mask_defective = blackhat_masks[BEST_THRESHOLD]
    cleaned_defective = clean_mask(best_mask_defective)

    # Normal image (same parameters, without using its ground truth).
    best_mask_normal = blackhat_segmentation(bilateral_normal, threshold=BEST_THRESHOLD)
    cleaned_normal = clean_mask(best_mask_normal)

    show_comparison(
        [gray_defective, best_mask_defective, cleaned_defective,
         gray_normal, best_mask_normal, cleaned_normal],
        ["Defective - Original", "Before Cleaning", "After Cleaning",
         "Normal - Original", "Before Cleaning", "After Cleaning"],
        rows=2, cols=3, figsize=(12, 10),
    )

    print_metrics("After morphological cleaning", cleaned_defective, ground_truth)
    print("Remaining detected pixels in normal image:", np.count_nonzero(cleaned_normal))

    # 6. Localize the detected defects using connected component analysis.
    defective_regions = locate_defects(cleaned_defective)
    normal_regions = locate_defects(cleaned_normal)

    print("Detected defects:", len(defective_regions))
    print("Detected defects in normal image:", len(normal_regions))

    # Print defect properties once.
    print_defects(defective_regions)

    # Display the original images with the detected bounding boxes.
    show_defects(gray_defective, defective_regions, "Defective Image")
    show_defects(gray_normal, normal_regions, "Normal Image")

    # Open all comparison windows after the calculations finish.
    plt.show()


# Run the experiments only when executing this file directly.
if __name__ == "__main__":
    main()
