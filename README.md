# Industrial Surface Defect Detection — Classical Computer Vision

V1.1 is a rule-based visual inspection prototype for industrial surface cracks. It classifies images as defective or non-defective, generates binary defect masks, and localizes connected regions with bounding boxes. It uses no trained neural network, model weights, or ground-truth annotation at prediction time.

## Pipeline

1. Convert the image to grayscale and normalize its intensities.
2. Reduce surface texture using bilateral filtering.
3. Extract dark structures using radius-7 black top-hat filtering and threshold 0.16.
4. Accept large regions (at least 300 pixels) and thin candidates (at least 150 pixels, eccentricity at least 0.98, major axis at least 40 pixels).
5. Confirm small candidates using an independently accepted radius-10 region at threshold 0.22. This confirmation is image-level, not a spatial-overlap test.
6. Apply 3 × 5 morphological closing and constrained three-step region growing using both response scales.
7. Return the classification, predicted mask, and connected-component measurements and bounding boxes.

The final detector uses the original image resolution. The thresholds and pixel-area rules depend on the imaging conditions and resolution.

## Dataset and evaluation protocol

[Kolektor Surface-Defect Dataset (KSDD), fine annotations](https://www.vicos.si/resources/kolektorsdd/) contains 399 JPG images with BMP masks: 52 defective and 347 non-defective. Download the fine-annotation version separately; the dataset is not included here.

The project uses a custom 70/30 split of physical component folders with NumPy random seed 42: 279 development images (37 defective, 242 normal) and 120 test images (15 defective, 105 normal). This is not the authors' official three-fold benchmark. All tuning was performed on development images. The same test split was used for V1.0 and V1.1, so the latter is a comparative evaluation, not a fresh independent validation. The masks are used for evaluation, never as predictor inputs.

## Reported results

The following values come from the author's local Windows runs on KSDD. They are not measurements from the synthetic smoke tests bundled here.

| Metric | V1.0 test | V1.1 test |
|---|---:|---:|
| Accuracy | 94.17% | 95.83% |
| Precision | 75.00% | 85.71% |
| Recall | 80.00% | 80.00% |
| F1-score | 77.42% | 82.76% |
| Mean mask IoU | 29.62% | 36.16% |
| Mean detector time / image | 1.556 s | 1.164 s |
| True positives | 12 | 12 |
| True negatives | 101 | 103 |
| False positives | 4 | 2 |
| False negatives | 3 | 3 |

Mean IoU is averaged over ground-truth-positive images, including missed defects with zero IoU. Timing excludes file I/O and metric computation; the reported timings are not a controlled speed benchmark.

Selected development experiments (279 images):

| Experiment | Precision | Recall | F1 | Mean IoU |
|---|---:|---:|---:|---:|
| Initial area-based algorithm | 53.57% | 81.08% | 64.52% | 25.04% |
| Area-only grid search | 96.15% | 67.57% | 79.37% | 22.37% |
| Shape strict | 77.50% | 83.78% | 80.52% | 25.20% |
| Seeded region growing | 77.50% | 83.78% | 80.52% | 29.47% |
| Hybrid scale growth | 77.50% | 83.78% | 80.52% | 31.29% |
| Final selective image fusion | 93.55% | 78.38% | 85.29% | 29.69% |

The final configuration was selected for its development-set F1. Other operating points achieve higher recall. The detector is a prototype: 3 of 15 defective test images were missed; mask overlap is modest, and performance on other surfaces or imaging systems is unknown.

## Setup (Windows / PowerShell)

If your existing environment already runs the validated scripts, reuse it rather than upgrading dependencies unnecessarily. The requirements file records direct dependency versions tested in the packaging environment (Python 3.13.5). For a clean setup, use a compatible Python version, preferably 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Extract the dataset into `dataset/` so that JPGs and masks are in the same physical-component directories:

```text
dataset/
  kos01/
    Part0.jpg
    Part0_label.bmp
    ...
  kos02/
    ...
```

All commands below are run from the project root.

## Prediction

```powershell
python predict_final.py dataset/kos04/Part3.jpg
```

To save the predicted mask and visualization without opening a GUI:

```powershell
python predict_final.py dataset/kos04/Part3.jpg --no-show --save-dir results/predictions
```

The predictor needs a JPG or other supported input image only; the original annotation is not required.

## Evaluation

```powershell
python evaluate_final.py --split test
python evaluate_final.py --split development
```

The evaluator saves metrics JSON and per-image predictions CSV under `results/`. Do not adjust parameters using test results. A new independent dataset is needed for stronger validation.

## Smoke tests

```powershell
python -m unittest discover -s tests -v
```

These tests exercise synthetic masks/images, connected regions, the frozen prediction interface, split isolation and evaluation calculations. They do not establish real-world detection performance.

## Project structure

```text
predict_final.py       # Frozen V1.1 prediction pipeline and CLI
evaluate_final.py      # Reproducible component-level evaluation
experiments/           # Original course and development scripts
tests/                 # Lightweight synthetic regression tests
requirements.txt       # Direct dependency versions
.gitignore             # Excludes dataset, local environment and generated output
README.md              # Setup, methodology and reported results
```

The archived experiment scripts retain their original imports, comments and relative paths. To rerun them, keep the working directory at the project root, for example `python experiments/tune_shape.py`. Their intermediate CSV and checkpoint files are written relative to the working directory. Later experiments may require output from earlier scripts. Copy the original experiment logs into the project root if you want to resume those workflows. Do not use experiment scripts as dependencies of the final detector.

## Dataset license and citation

The dataset is licensed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International. Follow the [dataset license](https://creativecommons.org/licenses/by-nc-sa/4.0/) and contact the dataset authors for commercial use. That dataset license does not automatically specify the license of this project's own code; select a code license separately before public distribution.

Tabernik, D., Šela, S., Skvarč, J., & Skočaj, D. (2019). Segmentation-Based Deep-Learning Approach for Surface-Defect Detection. *Journal of Intelligent Manufacturing*. DOI: [10.1007/s10845-019-01476-x](https://doi.org/10.1007/s10845-019-01476-x).
