# ISCAT CNN

## What this project does

This project contains the final kept iSCAT preprocessing, analysis, training, and validation scripts that I used to build a CNN workflow from raw camera folders to model evaluation.

The repository now preserves two parts of that pipeline:

- final preprocessing / analysis scripts from `ISCAT machine new setup`
- historical but curated CNN training chain from `machine learning old ISCAT`

## Why I built it

I built these tools to standardize the full iSCAT workflow: prepare camera data, generate background-corrected stacks, analyze RGB ratio behavior, train several CNN versions, and validate the final model on saved weights.

## Technologies used

- Python
- NumPy
- Pillow
- OpenCV
- ImageIO
- Matplotlib
- scikit-learn
- PyTorch / torchvision
- Tkinter for lightweight GUI selection

## Input format

- The preprocessing scripts expect camera-folder style microscopy datasets such as `Cam 1`, `Cam 2`, `Cam 3`, plus a `background` folder when background subtraction is required.
- The training and validation scripts expect data arranged by class and camera subfolders, for example `positive/cam 1`, `positive/cam 2`, `positive/cam 3`.
- Model checkpoints are kept in `machine learning old ISCAT/model/`.

## Installation

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to run

Generate averaged background images:

```bash
python "ISCAT machine new setup/generate_background_images.py"
```

Preprocess stacks with drift correction and background subtraction:

```bash
python "ISCAT machine new setup/preprocess_stacks_with_drift_and_background.py"
```

Analyze RGB ratio distributions and ROI-based statistics:

```bash
python "ISCAT machine new setup/analyze_rgb_ratios_with_roi.py"
```

Run the curated training / validation chain inside `machine learning old ISCAT/scripts`:

```text
batch_transfer_tiff_files.py
-> organize_background_subtract_and_flip_cam1.py
-> train_tciscat_cnn_visualized_v1.py
-> train_tciscat_cnn_visualized_v2.py
-> train_tciscat_cnn_visualized_v3.py
-> validate_tciscat_model_v3.py
```

Additional model-output visualization script:

```text
train_three_color_cnn_v4_with_outputs.py
```

## Example result

- generated background TIFFs and background-corrected camera stacks
- RGB ratio plots and ROI-based analysis outputs
- multiple preserved CNN training versions showing the model evolution
- model checkpoints stored separately in `model/`

## Notes

- This repository is intentionally not open-sourced under a permissive license. It is released as view-only research code under `All Rights Reserved`. See `LICENSE`.
- The broader iSCAT project represented here is still unpublished.
- Experimental output results, processed result folders, and nonpublic research materials are intentionally not included.
- The `result/` folder is kept as a placeholder only and is currently empty by design.

## Project structure

```text
ISCAT_CNN/
- ISCAT machine new setup/
  - analyze_rgb_ratios_with_roi.py
  - copy_tiff_by_suffix.py
  - generate_background_images.py
  - preprocess_stacks_with_drift_and_background.py
  - tiff_sequence_to_video.py
- machine learning old ISCAT/
  - model/
  - result/
  - scripts/
    - batch_transfer_tiff_files.py
    - organize_background_subtract_and_flip_cam1.py
    - train_tciscat_cnn_visualized_v1.py
    - train_tciscat_cnn_visualized_v2.py
    - train_tciscat_cnn_visualized_v3.py
    - train_three_color_cnn_v4_with_outputs.py
    - validate_tciscat_model_v3.py
- LICENSE
- README.md
- requirements.txt
```
