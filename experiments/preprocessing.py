import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, morphology
from skimage.filters import gaussian, threshold_local, threshold_otsu
from skimage.restoration import denoise_bilateral
from skimage.util import random_noise


# Helper: display several images in one figure
def show_comparison(title, images, titles, rows, cols):
    fig, axes = plt.subplots(rows, cols, figsize=(12, 8))
    fig.suptitle(title, fontsize=16)

    for ax, img, name in zip(axes.ravel(), images, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
        ax.axis("off")

    plt.tight_layout()


# 1. Generate a metallic surface with a dark scratch
image = np.tile(np.linspace(0.3, 0.85, 256), (256, 1))
image[50:210, 115:119] -= 0.25

# Known location of the synthetic scratch (ground truth)
ground_truth = np.zeros(image.shape, dtype=bool)
ground_truth[50:210, 115:119] = True


# 2. Thresholding
binary_global = image < 0.4
binary_otsu = image < threshold_otsu(image)
local_threshold = threshold_local(image, block_size=35, offset=0.02)
binary_local = image < local_threshold

show_comparison(
    "1. Thresholding",
    [image, binary_global, binary_otsu, binary_local],
    ["Original", "Global", "Otsu", "Local"],
    2, 2
)


# 3. Add noise and apply Gaussian filtering
noisy_image = random_noise(image, mode="gaussian", var=0.005, rng=42)
filtered_image1 = gaussian(noisy_image, sigma=1)
filtered_image2 = gaussian(noisy_image, sigma=3)

# Local thresholding before and after smoothing
def detect_dark_pixels(img):
    threshold = threshold_local(img, block_size=35, offset=0.02)
    return img < threshold


binary_noisy = detect_dark_pixels(noisy_image)
binary_local1 = detect_dark_pixels(filtered_image1)
binary_local2 = detect_dark_pixels(filtered_image2)

show_comparison(
    "2. Gaussian filtering and thresholding",
    [noisy_image, filtered_image1, filtered_image2,
     binary_noisy, binary_local1, binary_local2],
    ["Noisy image", "Sigma = 1", "Sigma = 3",
     "Noisy mask", "Mask: sigma = 1", "Mask: sigma = 3"],
    2, 3
)


# 4. Contrast enhancement and bilateral filtering
equalized_image = exposure.equalize_hist(filtered_image1)
clahe_image = exposure.equalize_adapthist(filtered_image1, clip_limit=0.03)
bilateral_image = denoise_bilateral(noisy_image)

show_comparison(
    "3. Image enhancement",
    [image, noisy_image, filtered_image1,
     equalized_image, clahe_image, bilateral_image],
    ["Original", "Noisy", "Gaussian",
     "Histogram equalization", "CLAHE", "Bilateral"],
    2, 3
)


# 5. Morphological operations on the sigma=1 binary mask
footprint = np.ones((3, 3), dtype=bool)

dilated_image = morphology.dilation(binary_local1, footprint=footprint)
eroded_image = morphology.erosion(binary_local1, footprint=footprint)
opened_image = morphology.opening(binary_local1, footprint=footprint)
closed_image = morphology.closing(binary_local1, footprint=footprint)
cleaned_image = morphology.closing(opened_image, footprint=footprint)

show_comparison(
    "4. Morphological operations",
    [binary_local1, dilated_image, eroded_image,
     opened_image, closed_image, cleaned_image],
    ["Original mask", "Dilation", "Erosion",
     "Opening", "Closing", "Opening + closing"],
    2, 3
)


# 6. Evaluate masks with Intersection over Union (IoU)
def calculate_iou(predicted, actual):
    intersection = np.logical_and(predicted, actual).sum()
    union = np.logical_or(predicted, actual).sum()
    return intersection / union if union else 1.0


print("Detection accuracy (IoU):")
for name, mask in [
    ("No filtering", binary_noisy),
    ("Gaussian sigma=1", binary_local1),
    ("Gaussian sigma=3", binary_local2),
    ("Dilation", dilated_image),
    ("Erosion", eroded_image),
    ("Opening", opened_image),
    ("Closing", closed_image),
    ("Opening + closing", cleaned_image),
]:
    print(f"{name:20s}: {calculate_iou(mask, ground_truth):.3f}")

# Display all four figures
plt.show()
