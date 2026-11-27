# Experiment Log – MVTec AD2 Anomaly Detection

## 1. Project Overview

This project investigates image-level anomaly detection using convolutional autoencoders on three categories from the MVTec AD2 dataset: fruit_jelly, vial, and wallplugs.

The experiments compare a baseline reconstruction-error approach with two alternatives: Top 1% reconstruction error scoring and standard data augmentation.

## 2. Experimental Setup

- **Dataset:** MVTec AD2
- **Categories:** fruit_jelly, vial, wallplugs
- **Model:** Convolutional Autoencoder (CNN Autoencoder)
- **Framework:** PyTorch
- **Execution environment:** Python 3.11, CPU
- **Evaluation metric:** Image-level Area Under the Receiver Operating Characteristic Curve (AUROC)
- **Anomaly scoring methods:** Mean Squared Error (MSE) and Top 1% reconstruction error
- **Additional experiment:** Training with standard data augmentation


### Standard Data Augmentation Configuration

Standard data augmentation was applied to the normal training images to improve the robustness of the CNN Autoencoder.

The following transformations were used:

- Image resizing to 128 × 128 pixels.
- Random horizontal flipping with a probability of 0.5.
- Random vertical flipping with a probability of 0.5.
- Random rotation within ±10 degrees.
- Color jitter with brightness and contrast adjustments of 0.15.
- Conversion of images into PyTorch tensors.

**Training Configuration:**
- Epochs: 5
- Batch size: 8
- Learning rate: 0.001
- Optimizer: Adam
- Loss function: Mean Squared Error (MSE)
- Device: CPU

**Training Dataset:**

| Category | Normal Training Images |
|---|---:|
| Fruit Jelly | 263 |
| Vial | 291 |
| Wallplugs | 293 |

Data augmentation was applied during training using torchvision transforms.

### Training Configuration

The baseline CNN Autoencoder was trained separately for each of the three MVTec AD2 categories using normal training images.

- **Epochs:** 5
- **Batch size:** 8
- **Learning rate:** 0.001
- **Optimizer:** Adam
- **Loss function:** Mean Squared Error (MSE)
- **Framework:** PyTorch
- **Device:** CPU
- **Data shuffling:** Enabled
- **DataLoader workers:** 0


### Standard Augmentation Training Configuration

The standard augmentation experiment used a CNN Autoencoder trained separately on three MVTec AD2 categories: fruit_jelly, vial, and wallplugs.

- **Epochs:** 5
- **Batch size:** 8
- **Learning rate:** 0.001
- **Optimizer:** Adam
- **Loss function:** Mean Squared Error (MSE)
- **Framework:** PyTorch
- **Data shuffling:** Enabled
- **DataLoader workers:** 0

### Standard Augmentation Final Training Loss

| Category | Final Training Loss |
|---|---:|
| fruit_jelly | 0.014218 |
| vial | 0.014558 |
| wallplugs | 0.007364 |

The trained model checkpoints were saved in the corresponding category directories under
 `results/standard_aug/`.


### Final Training Loss

| Category | Final Training Loss |
|---|---:|
| fruit_jelly | 0.004613 |
| vial | 0.009949 |
| wallplugs | 0.007005 |

All three baseline models completed five training epochs, and their trained weights were saved as `cnn_autoencoder.pth` in the corresponding category directories under `results/`.

The training loss values describe reconstruction performance on the training data and should not be interpreted as anomaly detection AUROC scores.

## 3. Evaluation Dataset

| Category | Good Images | Anomalous Images | Total |
|---|---:|---:|---:|
| fruit_jelly | 20 | 60 | 80 |
| vial | 35 | 105 | 140 |
| wallplugs | 60 | 90 | 150 |

## 4. Experimental Results

| Category | Original MSE AUROC | Top 1% AUROC | Standard Augmentation AUROC |
|---|---:|---:|---:|
| fruit_jelly | 0.7533 | 0.7683 | 0.6042 |
| vial | 0.4155 | 0.4835 | 0.3546 |
| wallplugs | 0.4956 | 0.5122 | 0.5030 |

## 5. Observations

**Experiment 1 – Baseline CNN Autoencoder**

The baseline model achieved its highest AUROC on fruit_jelly (0.7533). Performance was substantially lower on vial (0.4155) and wallplugs (0.4956).

**Experiment 2 – Top 1% Reconstruction Error**

Using the Top 1% reconstruction error improved the AUROC for all three categories compared with the baseline MSE scoring method. Fruit_jelly increased to 0.7683, vial to 0.4835, and wallplugs to 0.5122.

**Experiment 3 – Standard Data Augmentation**

Standard data augmentation did not consistently improve anomaly detection performance. Compared with the baseline, AUROC decreased from 0.7533 to 0.6042 for fruit_jelly and from 0.4155 to 0.3546 for vial.

 A slight improvement was observed for wallplugs, from 0.4956 to 0.5030. These findings suggest that the selected augmentation transformations were not consistently beneficial for the CNN Autoencoder under the current experimental settings.

## 6. Limitations

The original evaluation used image-level AUROC. Additional pixel-level analyses were conducted using public-test defect masks, with approximate rather than official benchmark AUPRO. Performance on vial and wallplugs remained close to or below random-ranking performance. The observed results do not establish generalization to other categories.

## 7. Saved Outputs

- `results/improvement_results.csv`
- `results/method_comparison.png`
- `results/fruit_jelly/reconstruction_error.png`
- `results/vial/reconstruction_error.png`
- `results/wallplugs/reconstruction_error.png`
- `results/standard_aug/fruit_jelly/reconstruction_error.png`
- `results/standard_aug/vial/reconstruction_error.png`
- `results/standard_aug/wallplugs/reconstruction_error.png`

## 8. Reproducibility Notes

The project contains separate notebooks for data preparation, baseline training, augmented training, and model evaluation. Trained model checkpoints and evaluation figures are stored in the `results` directory.

Baseline and standard-augmentation notebooks record five training epochs, batch size 8, Adam optimization (learning rate 0.001), and reconstruction MSE loss. The recorded training runs do not explicitly fix random seeds, limiting exact numerical reproducibility. Data preprocessing, software environment, and dataset attribution are documented across the project notebooks and accompanying reproducibility and attribution files.

## 9. GAN Experiments and FID Evaluation

GAN-based image generation experiments were conducted for three MVTec AD2 categories: fruit_jelly, vial, and wallplugs.

Generated images and trained GAN checkpoints were saved separately for each category. Image quality was evaluated using the Fréchet Inception Distance (FID), where lower scores indicate better agreement between the generated and reference image distributions.

### FID Comparison

| Category | Previous FID | Updated FID | Interpretation |
|---|---:|---:|---|
| fruit_jelly | 216.6453 | 315.3832 | Not causally comparable across changed protocols |
| vial | 284.7734 | 344.4571 | Not causally comparable across changed protocols |
| wallplugs | 443.9685 | 431.3097 | Not causally comparable across changed protocols |

### Observations

The reported FID values differed between two GAN experiment configurations. Because image resolution, training duration, and FID preprocessing changed across configurations, these results cannot isolate the effect of a single factor or establish a causal improvement or deterioration. High FID values also illustrate the difficulty of matching the reference image distribution under the evaluated setups.

### Saved GAN Outputs

- `gan_checkpoints/`
- `generated_images/`
- `gan_fid_comparison.csv`
- `gan_fid_comparison.png`

The GAN FID results evaluate generated image quality and should not be directly compared numerically with the CNN anomaly detection AUROC results.

## 10. Additional Experiments and Evaluation Scope

### Evaluation protocols

The original CNN model-evaluation pipeline and the subsequent additional-experiments pipeline employed different preprocessing and scoring implementations. Accordingly, their AUROC point estimates are reported as results from separate evaluation pipelines and are not pooled or treated as interchangeable.

### Statistical baselines

Two simple normal-image reference methods were evaluated: a mean-image reconstruction baseline and principal component analysis (PCA). Reported image-level AUROCs were:

| Category | Mean-image AUROC | PCA AUROC | Additional CNN MSE AUROC |
|---|---:|---:|---:|
| fruit_jelly | 0.7175 | 0.7658 | 0.7542 |
| vial | 0.5216 | 0.6941 | 0.4327 |
| wallplugs | 0.5180 | 0.6257 | 0.4996 |

The additional CNN values are from the separate evaluation implementation, not the original results reported in Section 4. PCA outperformed the additional CNN evaluation on each of the three categories. No claim that the CNN consistently outperforms classical baselines is supported by these results.

### Scoring-rule ablation

A fixed CNN checkpoint was evaluated with alternative reconstruction-error aggregations: whole-image MSE and the mean of the highest-error 1%, 5%, and 10% of pixels. This analysis changes the anomaly scoring rule while holding model weights constant. Complete category-wise values are stored in `results/additional_experiments/scoring_ablation.csv`.

### Synthetic brightness sensitivity

The public-test images were also evaluated after multiplying image intensity by 0.75, 1.00, and 1.25. The experiment assesses sensitivity to this controlled synthetic perturbation and is **not** an official MVTec AD 2 lighting-condition benchmark.

| Category | ×0.75 AUROC | ×1.00 AUROC | ×1.25 AUROC |
|---|---:|---:|---:|
| fruit_jelly | 0.7975 | 0.7542 | 0.4683 |
| vial | 0.4610 | 0.4327 | 0.4525 |
| wallplugs | 0.4911 | 0.4996 | 0.5280 |

### Image-level uncertainty

The additional analysis used 500 bootstrap resamples of the public evaluation set to estimate confidence intervals for fixed-checkpoint image-level AUROC. These intervals describe evaluation-set sampling uncertainty, **not** variability across independently trained model seeds.

| Category | AUROC | 95% bootstrap confidence interval |
|---|---:|---|
| fruit_jelly | 0.7542 | [0.6267, 0.8625] |
| vial | 0.4327 | [0.3266, 0.5450] |
| wallplugs | 0.4996 | [0.3956, 0.5854] |

### Pixel-level evaluation

Ground-truth defect masks were available for 255 anomalous public-test images: 60 fruit_jelly, 105 vial, and 90 wallplugs. Normal images were assigned zero-valued reference masks. Reconstruction residual maps and masks were evaluated at 128 × 128 resolution. The pixel-level AUROCs and approximate AUPRO values reported from the additional evaluation were:

| Category | Pixel-level AUROC | Approximate AUPRO (FPR ≤ 0.30) |
|---|---:|---:|
| fruit_jelly | 0.9520 | 0.4570 |
| vial | 0.7638 | 0.3720 |
| wallplugs | 0.7246 | 0.3912 |

AUPRO used resized masks, a finite threshold grid, connected defect regions, and integration over a restricted false-positive-rate range. These values are **approximate** and must not be represented as official benchmark AUPRO scores.

### Data integrity and reproducibility limitations

An exact-byte SHA-256 overlap check between locally stored training and public-test image files returned zero matches for each category. This excludes exact-byte duplicates found by that check but does not exclude perceptually near-duplicate images, verify the validation split, or establish the absence of every form of data leakage. Original image-level evaluation totals differ from the count of distinct image files found during the broader folder scan because these counts describe different scopes.

The original CNN and GAN training notebooks do not explicitly record fixed random seeds. An analysis-stage seed, where used, does not retroactively control the previously trained models. The CNN experiments used a CPU environment; the GAN experiments were executed in a separate environment. Run-specific total training times and full hardware specifications were not consistently retained.

GAN FID measures image-generation fidelity rather than the downstream effect of generated images on anomaly classification. The reported GAN comparisons also differ in training duration, output resolution, and FID preprocessing. Therefore no detection improvement due to GAN augmentation or isolated effect of extended GAN training is claimed.


## 11. Gap analysis against the project guidelines

| Requirement | Status in the original repository | Action |
|---|---|---|
| Testable hypothesis with GAN augmentation under illumination shift | Not tested: no GAN-augmented detector exists | `train_ae_multiseed.py --variants gan_aug` (not yet run); paper claims nothing about it |
| >= 3 controlled experiments | E1 scoring rule, E2 standard augmentation, E3 synthetic brightness (+ baselines) | Documented in the paper (Table II) |
| Uncertainty across seeds | Not available (seeds not fixed; only evaluation bootstrap) | `train_ae_multiseed.py` (5 seeds) |
| Learning curves | Only final-epoch loss saved | `losses.csv` from the new script |
| Robustness by lighting condition | Only synthetic brightness; real conditions (regular / overexposed / shift_1 ...) appear in mask names but were not used | `analyze_scores.py` -> per_condition_auroc.csv |
| Train/validation/test protocol | Validation split unused; scoring rule examined on test | Use validation for choosing k / reporting; stated as limitation |
| Controlled FID | Two runs differ in resolution, epochs, smoothing, preprocessing; 100 vs 100 images; real images = training images; per-image min-max normalisation in `save_image(normalize=True)` | `fid_controlled.py` (held-out real set, noise floor, KID) |
| Environment record | Reproducibility statement disagreed with `environment_info.json` | Statement corrected |
