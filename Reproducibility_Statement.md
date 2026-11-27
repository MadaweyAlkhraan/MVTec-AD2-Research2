# Reproducibility Statement

**Study:** Industrial Anomaly Detection Using CNN Autoencoders and GAN-Based Image Generation on MVTec AD 2  
**Dataset categories:** `fruit_jelly`, `vial`, and `wallplugs`

## 1. Code and Artifacts

The research code is organized in the project repository: https://github.com/MadaweyAlkhraan/MVTec-AD2-Research. The study uses notebooks for dataset preparation, baseline CNN training, standard-augmentation CNN training, model evaluation, GAN image generation, and additional evaluations. Experimental tables and figures are organized in the `results/` directory. Reproduction of any particular result depends on access to the corresponding notebook version, saved outputs, and, where applicable, model checkpoint.

The original MVTec AD 2 image data are not redistributed as part of the research documentation. GAN training data and generated images may be stored locally rather than in the public repository; therefore, public repository availability alone should not be treated as confirmation that all original images or checkpoint files are downloadable.

## 2. Dataset and Evaluation Protocol

Experiments focus on three MVTec AD 2 categories: `fruit_jelly`, `vial`, and `wallplugs`. The CNN autoencoders were trained using normal images from `train/good` and evaluated on available labeled `test_public` images. The recorded image-level evaluation contains 80 fruit_jelly images (20 normal, 60 anomalous), 140 vial images (35 normal, 105 anomalous), and 150 wallplugs images (60 normal, 90 anomalous).

A SHA-256 comparison of the locally selected training and public-test image files identified no byte-identical overlaps for these three categories. This does not exclude near-duplicate, visually similar, or shared-source images and does not independently validate the training/validation split. The official dataset split and benchmark restrictions remain applicable.

For pixel-level evaluation, ground-truth masks were available for 60 fruit_jelly, 105 vial, and 90 wallplugs anomalous public-test images. Evaluation used 128 × 128 reconstruction-error maps with correspondingly resized reference masks; normal images were assigned all-zero masks.

## 3. Software and Hardware Environment

The CNN experiments were run locally on a Windows computer using CPU execution. The recorded environment was Python 3.11.18, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, NumPy 2.4.6 (as recorded in `results/additional_experiments/environment_info.json` and `requirements.txt`), with associated scientific Python packages. The machine-readable environment record is `results/additional_experiments/environment_info.json`; the project's dependency list is `requirements.txt`. The precise software versions used in the collaborator's GAN runs may differ from the CNN environment.

Actual per-experiment wall-clock training times were not consistently recorded, so no retrospective runtime estimates are asserted.

## 4. CNN Model and Training Configuration

A convolutional autoencoder was trained separately for each category using 128 × 128 RGB images. The baseline configuration used five epochs, batch size eight, Adam optimization with learning rate 0.001, and mean squared reconstruction error as the training objective. Training used shuffled batches and zero DataLoader workers on CPU.

The standard-augmentation run used the same main optimizer and training settings, applying random horizontal and vertical flips (each probability 0.5), rotations up to 10 degrees, and brightness/contrast jitter of 0.15. Images were resized to 128 × 128 and converted to tensors.

The training notebooks do not explicitly record a fixed random seed. Consequently, identical results from a fresh model-training run are not guaranteed. Any seed used for later statistical analysis should not be interpreted as the original model-training seed.

## 5. GAN Generation and FID

GAN image-generation experiments were conducted separately for the three categories. The revised training configuration recorded 50 epochs, batch size 16, Adam learning rate 0.0002 with beta parameters (0.5, 0.999), latent dimension 100, 128 × 128 image generation, binary-cross-entropy-with-logits training, and real-label smoothing to 0.9.

The earlier and revised GAN experiments differ in multiple respects, including image resolution, training duration, generator implementation, and FID preprocessing. Their FID values are therefore not a one-factor controlled ablation. FID measures the similarity of real and generated image distributions; it does **not** establish that GAN-generated augmentation improved CNN anomaly-detection AUROC. The study did not measure such an improvement directly.

## 6. Metrics and Additional Analyses

The primary image-level metric was AUROC, with per-category results reported for whole-image reconstruction MSE, Top 1% reconstruction-error scoring, and the standard-augmentation models. Additional analyses included a mean-image baseline, a PCA baseline, fixed-checkpoint score-aggregation ablations, synthetic brightness perturbations, and 500 bootstrap resamples for evaluation-set confidence intervals.

Image-level AUROC numbers from the original evaluation notebook and the later additional-experiments notebook differ slightly because of differences in evaluation implementation and preprocessing. The two sets of estimates are reported separately rather than combined.

Pixel-level AUROC was computed using available defect masks. The region-overlap metric was calculated using a finite-threshold, resized-mask implementation with integration up to a false-positive rate of 0.30; it is described as **approximate AUPRO**, not the official MVTec AD 2 benchmark score. Synthetic brightness multipliers of 0.75, 1.00, and 1.25 were applied to public-test images as a sensitivity analysis and do **not** represent the dataset's official lighting-condition benchmark.

The bootstrap confidence intervals quantify variation from resampling the evaluation images for an already trained checkpoint. They do not quantify variability across multiple independently trained model seeds.

## 7. Reproduction Workflow

The experiments can be reconstructed by installing the dependencies listed in `requirements.txt`, obtaining MVTec AD 2 from its official distribution, preserving the dataset's permitted splits, and using the dataset layout expected by the notebooks. The dataset preparation, baseline and standard-augmentation CNN training, and evaluation notebooks establish the original CNN results. The additional-experiments notebook generates the statistical-baseline, scoring, brightness, uncertainty, mask, pixel-AUROC, and approximate-AUPRO analyses. GAN training and FID require the corresponding generator implementation, image samples, and documented FID preprocessing.

The expected numerical tables and associated run artifacts are described in `Experiment_Log.md` and in the saved CSV files under `results/`. Results obtained with freshly initialized models may vary because the original CNN and GAN training seeds were not fixed explicitly.

## 8. Research Integrity and Limitations

The project reports negative and inconclusive results rather than assuming improvement. Standard augmentation did not consistently improve CNN image-level AUROC across the three categories; classical statistical baselines can outperform the evaluated CNN on some categories. The limited categories, short training schedule, CPU-only CNN environment, absence of recorded training seeds, protocol differences between some evaluations, and absence of a direct GAN-augmentation detection experiment constrain generalization and causal claims.

The project uses data obtained under the dataset provider's stated terms. Dataset attribution and use restrictions are recorded in `Dataset_License_Attribution.md`.


## 9. Added scripts (prepared after the reported experiments)

`src/` contains seeded multi-seed CNN-AE training with per-epoch learning curves (`train_ae_multiseed.py`), a seeded DCGAN with loss logging and fixed-mapping image export (`train_gan.py`), a controlled FID/KID protocol on held-out validation images (`fid_controlled.py`) and per-lighting-condition / histogram analysis (`analyze_scores.py`). Their outputs are **not** part of the numbers reported in the paper until they are run on the full dataset. See `FIXES.md`.
