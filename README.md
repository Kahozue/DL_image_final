# Document Shadow Removal via Full-Resolution Shadow-Map Upsampling

A PyTorch implementation and comparative benchmark of classical background estimation and deep U-Net shadow-map prediction for document image shadow removal. To address the resolution gap between public training datasets and high-resolution smartphone photographs, this project evaluates two inference strategies sharing the exact same learned shadow map: downsampled correction followed by image upsampling (Low-Res, M2) versus bilinearly upsampling the shadow map and dividing the full-resolution input directly (Shadow-Map, M3).

On the RDD test set (545 native-resolution real-world pairs), full-resolution shadow-map correction (M3) improves mean PSNR from **16.17 dB** (unprocessed input) to **31.19 dB**, outperforming low-resolution correction (M2, **26.96 dB**) on **518 / 545 images (95.0%)** with a mean per-image gain of **+4.23 dB** (median **+4.01 dB**).

![Pipeline Architecture](assets/pipeline_architecture.png)

## 1. Methods

| Method | Description | Configuration |
|---|---|---|
| Original (M0) | Unprocessed input document image | None |
| Classical (M1) | Downscales long edge to 683 px, estimates local background via morphological closing (`k_c = 9`) and median filtering (`k_m = 61`), bilinearly upsamples to native resolution, and normalizes using the 90th-percentile paper color | `configs/m1.yaml` |
| Low-Res (M2) | ResNet-34 U-Net predicts a 3-channel RGB shadow map `S_low` in `[0.05, 1.0]` at 342 px long edge, computes `clamp(X_low / S_low, 0, 1)`, and bilinearly upsamples the corrected image back to native resolution | `configs/unet.yaml` |
| Shadow-Map (M3) | Shares the identical `S_low` prediction, bilinearly upsamples `S_low` to native resolution `S_up`, and computes `clamp(X / S_up, 0, 1)` directly on the original image to preserve high-frequency stroke details | `configs/unet.yaml` |

Both M2 and M3 run from a single forward pass and identical weights so that quantitative and visual differences isolate the effect of applying shadow correction at native resolution.

![Shadow Map Comparison](assets/shadow_map_comparison.png)

## 2. Quantitative and Visual Results

### RDD Test Set Evaluation (n = 545)

Summary and per-image test metrics are stored in `results/comparison_table.csv` and `results/per_image_psnr.csv`. Validation grid search and 40-epoch training logs are archived in `results/m1_tuning_val.csv` and `results/train_log.csv`.

| Method | Mean PSNR (dB) | Median PSNR (dB) | Samples |
|---|---:|---:|---:|
| Original (M0) | 16.17 | 14.33 | 545 |
| Classical (M1) | 22.62 | 22.98 | 545 |
| Low-Res (M2) | 26.96 | 27.04 | 545 |
| Shadow-Map (M3) | **31.19** | **31.47** | 545 |

Across all 545 test pairs, M3 outperforms M2 on 518 images (95.0%), with a mean per-image gain of +4.23 dB and a median gain of +4.01 dB.

![RDD Test Set PSNR Distribution](assets/psnr_distribution.png)

![Per-Image PSNR Gain Distribution](assets/psnr_gain_m3_vs_m2.png)

<details>
<summary>Training convergence curves and classical validation grid search</summary>

![Classical Baseline Validation Heatmap](assets/m1_val_heatmap.png)

![U-Net Training and Validation Curves](assets/training_curves.png)

</details>

### High-Resolution Real-World Cases (SD7K)

Three high-resolution demonstration pages (2471x3670 to 2498x3728 px) are sourced from SD7K (Li et al., ICCV 2023; MIT License, see `licenses/`). Fixed 400x300 crop coordinates used for zoomed stroke inspection are recorded in `configs/cases.yaml`.

![Full-Page Visual Comparison](assets/cases_overview.png)

![Zoomed Stroke-Level Comparison](assets/cases_zoom_comparison.png)

- **Case 1 (Text page with soft shadows)**: Both M1 and M3 substantially attenuate broad shadows. Zoomed crops show severe stroke blurring in M2 whereas M3 retains native text sharpness, though localized over-brightening remains visible along the lower-half shadow transition in the full-page view.
- **Case 2 (Page with color diagram)**: M3 removes band shadows while preserving diagram colors and fine typography, avoiding the interpolation blur observed in M2.
- **Case 3 (Hard shadow edge across text, challenging case)**: M3 preserves sharp glyph edges relative to M2, while a faint purplish color shift persists along the abrupt shadow boundary, likely due to bilinear upsampling of a low-resolution (342 px long edge) shadow map across steep illumination transitions.

## 3. Installation

Verified on Python 3.11 across Linux, Windows, and macOS (Apple Silicon; official `torch==2.5.1` macOS wheels support `arm64` only and do not support Intel Macs). Model training uses an NVIDIA CUDA GPU, while inference and evaluation run on CPU or CUDA. Runtime dependencies are pinned in `requirements.txt`; install `pytest` separately to run unit tests.

### Linux (bash / zsh)

```bash
python3.11 -m venv ".venv"
source ".venv/bin/activate"
# CPU environment (replace cpu with cu121 below for compatible NVIDIA CUDA 12.1 GPUs)
python -m pip install "torch==2.5.1" "torchvision==0.20.1" --index-url "https://download.pytorch.org/whl/cpu"
python -m pip install -r "requirements.txt"
```

### macOS (Apple Silicon, zsh)

```bash
python3.11 -m venv ".venv"
source ".venv/bin/activate"
python -m pip install "torch==2.5.1" "torchvision==0.20.1"
python -m pip install -r "requirements.txt"
```

### Windows (PowerShell)

```powershell
py -3.11 -m venv ".venv"
& ".\.venv\Scripts\Activate.ps1"
# CPU environment (replace cpu with cu121 below for compatible NVIDIA CUDA 12.1 GPUs)
python -m pip install "torch==2.5.1" "torchvision==0.20.1" --index-url "https://download.pytorch.org/whl/cpu"
python -m pip install -r "requirements.txt"
```

## 4. Quick Demo

Three EXIF-stripped SD7K document pairs (`case1_shadow.jpg` to `case3_shadow.jpg` and corresponding references) are included in `data/phone/`. Running `src.demo` writes a native-resolution deshadowed PNG and an optional side-by-side comparison.

### Weight-Free Classical Shadow-Map Demo

Run full-resolution M3 correction immediately using the classical background estimator as the shadow-map source (no pretrained weights required):

```bash
python -m src.demo --input "data/phone/case1_shadow.jpg" --out "demo_out_m1_shadow" --source m1 --side-by-side
```

### U-Net Full-Resolution Demo

After training a checkpoint (`runs/<run_id>/best.pt`, see Section 5), run full-resolution U-Net shadow-map correction on any document photo:

```bash
python -m src.demo --input "data/phone/case1_shadow.jpg" --out "demo_out" --source unet --weights "runs/formal/best.pt" --side-by-side
python -m src.demo --input "data/phone/case2_shadow.jpg" --out "demo_out" --source unet --weights "runs/formal/best.pt" --side-by-side
python -m src.demo --input "data/phone/case3_shadow.jpg" --out "demo_out" --source unet --weights "runs/formal/best.pt" --side-by-side
```

## 5. Dataset, Training, and Evaluation

Quantitative experiments use the Real-World Document Shadow Removal Dataset (RDD; [Zhang et al., CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Document_Image_Shadow_Removal_Guided_by_Color-Aware_Background_CVPR_2023_paper.html)), which provides paired shadowed (`img/`) and shadow-free ground-truth (`gt/`) photographs for pixel-level L1 (MAE) supervision (`back_gt/` is unused).

- **Fixed Splits**: Stored in `data/manifests/` (`train.csv`: 3,934 pairs; `val.csv`: 437 pairs; `test.csv`: 545 pairs; `dev200.csv`: first 200 training pairs).
- **Dataset Directory**: Defaults to `data/rdd/` and can be overridden via `RDD_ROOT` (`export RDD_ROOT="/path/to/rdd"` on Linux/macOS or `$env:RDD_ROOT = "D:\datasets\rdd"` in PowerShell). Expected structure: `train/img`, `train/gt`, `test/img`, `test/gt`.

```bash
# 1. Fetch RDD splits using the bundled remote index manifests (dev, train, or test)
python -m src.data.fetch_rdd --profile dev --workers 4
python -m src.data.fetch_rdd --profile train --workers 4
python -m src.data.fetch_rdd --profile test --workers 4

# 2. Tune classical M1 kernel sizes on the 437-pair validation split (overwrites configs/m1.yaml)
python -m src.methods.tune_m1

# 3. Train ResNet-34 U-Net (run 1-epoch smoke check on 50 pairs, then 40-epoch training; use --device cpu if no GPU)
#    Reference run selected epoch 39 with 32.62 dB low-res validation PSNR (unprocessed val input: 14.71 dB)
python -m src.train --smoke --device cuda --run-id smoke
python -m src.train --device cuda --run-id formal --smoke-summary "results/train/smoke/smoke_summary.json"

# 4. Evaluate M0 to M3 at native resolution (writes per_image.csv and summary.json)
python -m src.evaluate --split test --source unet --weights "runs/formal/best.pt" --device cpu --out "eval_test"
python -m src.evaluate --split val --source unet --weights "runs/formal/best.pt" --device cpu --out "eval_val"
```

### Unit Tests

```bash
python -m pip install pytest
python -m pytest -q
```

## 6. Repository Structure

```text
DL_image_final/
├── LICENSE               MIT License for project source code
├── README.md
├── requirements.txt
├── assets/               Architecture, quantitative plots, training curves, and case comparisons
├── configs/              Method configs (m1.yaml, unet.yaml) and fixed crop coordinates (cases.yaml)
├── data/
│   ├── manifests/        RDD remote index and fixed train/val/test/dev200 split manifests
│   └── phone/            Three high-resolution EXIF-free SD7K demonstration pairs
├── licenses/             SD7K MIT license text and attribution notice
├── results/              Test comparison table, per-image PSNR, M1 validation grid, and training log
├── src/                  Data fetching, classical baseline, U-Net model, training, evaluation, and demo CLI
└── tests/                Unit tests for core modules
```

## 7. License

- **Project Code and Tests (`src/`, `tests/`, `configs/`)**: Licensed under the MIT License (see `LICENSE`).
- **SD7K Demonstration Images (`data/phone/`)**: Sourced from Li et al. (ICCV 2023) under the MIT License (see `licenses/SD7K_MIT.txt` and `licenses/SD7K_NOTICE.md`).
- **RDD Dataset**: Not redistributed in this repository. Please obtain RDD from the original authors and follow their usage terms.

## 8. References

- Bako, S., Darabi, S., Shechtman, E., Wang, J., Sunkavalli, K., & Sen, P. (2016). Removing shadows from images of documents. *ACCV 2016*, pp. 173-183.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*.
- Zhang, L., He, Y., Zhang, Q., Liu, Z., Zhang, X., & Xiao, C. (2023). Document image shadow removal guided by color-aware background. *CVPR 2023*.
- Li, Z., Chen, X., Pun, C.-M., & Cun, X. (2023). High-Resolution Document Shadow Removal via A Large-Scale Real-World Dataset and A Frequency-Aware Shadow Erasing Net. *ICCV 2023*.
