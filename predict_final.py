"""Industrial surface defect detection V1.1: selective image fusion.

Frozen configuration: Selective image AND 0.22, chosen on the development set.
No training, annotations, or experiment scripts are needed for prediction.

Usage:
    python predict_final.py dataset/kos04/Part3.jpg
    python predict_final.py image.jpg --no-show --save-dir results/predictions
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage import color, io, measure, morphology, util
from skimage.restoration import denoise_bilateral


# ==============================
# FINAL PARAMETERS (FROZEN)
# ==============================

MIDDLE_RADIUS = 7
COARSE_RADIUS = 10
MIDDLE_THRESHOLD = 0.16
COARSE_THRESHOLD = 0.22
LARGE_AREA = 300
SMALL_AREA = 150
MIN_ECCENTRICITY = 0.98
MIN_LENGTH = 40
CLOSING_FOOTPRINT = np.ones((3, 5), dtype=bool)
GROWTH_FOOTPRINT = np.ones((3, 3), dtype=bool)
MIDDLE_GROWTH_THRESHOLD = 0.12
COARSE_GROWTH_THRESHOLD = 0.16
GROWTH_STEPS = 3
CONFIGURATION = "Selective image AND 0.22"


# ==============================
# PREPROCESSING
# ==============================


def preprocess(image):
    """Convert RGB to grayscale and normalize integer pixel values."""
    if image.ndim == 3:
        image = color.rgb2gray(image)
    return util.img_as_float(image)


def bilateral_filter(image):
    """Reduce natural surface texture while preserving crack boundaries."""
    return denoise_bilateral(image, sigma_color=0.05, sigma_spatial=2)


# ==============================
# SEGMENTATION AND SHAPE FILTERING
# ==============================


def blackhat_response(image, radius):
    # Grayscale closing minus the input highlights small dark structures.
    return morphology.black_tophat(image, footprint=morphology.disk(radius))


def measure_candidates(mask):
    # Label connected components using 8-neighbor connectivity.
    labels = measure.label(mask, connectivity=2)
    areas = np.bincount(labels.ravel())
    areas[0] = 0  # Background is never accepted.

    eccentricities = np.zeros(len(areas))
    lengths = np.zeros(len(areas))

    # As in the original tuning code, measure small candidate shapes only.
    eligible = (areas >= 100) & (areas < LARGE_AREA)
    candidate_labels = np.where(eligible[labels], labels, 0)
    for region in measure.regionprops(candidate_labels):
        eccentricities[region.label] = region.eccentricity
        lengths[region.label] = region.axis_major_length

    return labels, areas, eccentricities, lengths


def accepted_regions(features):
    """Return separate acceptance rules for large regions and thin cracks."""
    labels, areas, eccentricities, lengths = features
    large = areas >= LARGE_AREA
    thin = ((areas >= SMALL_AREA) & (eccentricities >= MIN_ECCENTRICITY)
            & (lengths >= MIN_LENGTH))
    large[0] = thin[0] = False
    return large, thin


def close_mask(mask):
    # Same 3 x 5 closing as in the validated experiments.
    if mask.any():
        return morphology.binary_closing(mask, footprint=CLOSING_FOOTPRINT)
    return mask


def grow_mask(seed, allowed):
    """Expand accepted seeds into nearby allowed pixels, at most three steps."""
    if not seed.any():
        return seed.copy()
    return ndimage.binary_dilation(
        seed, structure=GROWTH_FOOTPRINT, iterations=GROWTH_STEPS,
        mask=(allowed | seed),
    )


# ==============================
# FINAL DETECTION PIPELINE
# ==============================


def predict_mask(image):
    """Return the V1.1 Boolean defect mask, at the input image resolution."""
    filtered = bilateral_filter(preprocess(image))

    # Radius 7: initial dark-defect candidates and their shape properties.
    middle = blackhat_response(filtered, MIDDLE_RADIUS)
    middle_features = measure_candidates(middle > MIDDLE_THRESHOLD)
    labels = middle_features[0]
    large, thin = accepted_regions(middle_features)
    initial_seed = close_mask((large | thin)[labels])

    # Skip expensive coarse processing when no radius-7 region can be accepted.
    if not initial_seed.any():
        return initial_seed

    # Radius 10: independent confirmation using the same area/shape rules.
    coarse = blackhat_response(filtered, COARSE_RADIUS)
    coarse_features = measure_candidates(coarse > COARSE_THRESHOLD)
    coarse_large, coarse_thin = accepted_regions(coarse_features)
    coarse_seed = close_mask((coarse_large | coarse_thin)[coarse_features[0]])
    coarse_mask = grow_mask(coarse_seed, coarse > 0.75 * COARSE_THRESHOLD)

    # Selective IMAGE confirmation: large R7 regions are accepted directly.
    # Small thin R7 regions need an accepted R10 region anywhere in the image.
    # This is image-level confirmation, not a spatial-overlap requirement.
    keep = large | (thin & bool(coarse_mask.any()))
    keep[0] = False
    seed = close_mask(keep[labels])

    # Refine the boundaries using both response scales, but do not create
    # new disconnected defects or grow an empty mask into a positive image.
    support = ((middle > MIDDLE_GROWTH_THRESHOLD)
               | (coarse > COARSE_GROWTH_THRESHOLD))
    return grow_mask(seed, support)


def detect_defects(image):
    """Return (classification, binary mask, connected region properties)."""
    mask = predict_mask(image)
    regions = measure.regionprops(measure.label(mask, connectivity=2))
    classification = "Defective" if regions else "Non-defective"
    return classification, mask, regions


# ==============================
# VISUALIZATION AND CLI
# ==============================


def print_defects(regions):
    for region in regions:
        print(f"\nDefect ID: {region.label}")
        print(f"Area: {region.area:.0f} pixels")
        print("Bounding box (row, col, row, col):", region.bbox)
        print("Centroid (row, col):", region.centroid)
        print(f"Major axis: {region.axis_major_length:.2f} pixels")
        print(f"Minor axis: {region.axis_minor_length:.2f} pixels")


def visualize(image, mask, regions, classification):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    gray = preprocess(image)
    fig, axes = plt.subplots(1, 3, figsize=(12, 9))
    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Predicted mask")
    axes[2].imshow(gray, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(classification)
    for region in regions:
        min_row, min_col, max_row, max_col = region.bbox
        axes[2].add_patch(Rectangle(
            (min_col - 0.5, min_row - 0.5), max_col - min_col,
            max_row - min_row, edgecolor="red", facecolor="none", linewidth=1.5,
        ))
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    image = io.imread(args.image_path)
    classification, mask, regions = detect_defects(image)
    print("Configuration:", CONFIGURATION)
    print("Classification:", classification)
    print("Number of detected regions:", len(regions))
    print_defects(regions)

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        mask_path = args.save_dir / f"{args.image_path.stem}_mask.png"
        io.imsave(mask_path, mask.astype(np.uint8) * 255, check_contrast=False)
        print("Saved mask:", mask_path)

    if not args.no_show or args.save_dir is not None:
        import matplotlib.pyplot as plt
        fig = visualize(image, mask, regions, classification)
        if args.save_dir is not None:
            preview_path = args.save_dir / f"{args.image_path.stem}_prediction.png"
            fig.savefig(preview_path, dpi=160, bbox_inches="tight")
            print("Saved visualization:", preview_path)
        if not args.no_show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
