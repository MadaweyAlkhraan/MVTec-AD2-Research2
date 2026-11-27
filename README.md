# MVTec AD2 Research Project

## Project Overview

This project investigates industrial image anomaly detection and GAN-based image generation using three categories from the MVTec AD2 dataset: fruit_jelly, vial, and wallplugs.

The study evaluates a CNN Autoencoder for anomaly detection using image-level AUROC, including baseline reconstruction error, Top 1% reconstruction error, and standard data augmentation. 
It also investigates GAN-based synthetic image generation and evaluates image quality using Fréchet Inception Distance (FID).


## Dataset Categories
- Fruit Jelly
- Vial
- Wallplugs

### Dataset Image Count

| Category | Real Images | Fake Images | Total |
|---|---:|---:|---:|
| Fruit Jelly | 100 | 100 | 200 |
| Vial | 100 | 100 | 200 |
| Wallplugs | 100 | 100 | 200 |

Total: 600 images (300 real and 300 fake).


## Methodology

### 1. Dataset Preparation
- Select three MVTec AD2 categories: fruit_jelly, vial, and wallplugs.
- Organize training, validation, and test images.
- Resize and preprocess images.

### 2. CNN Autoencoder Anomaly Detection
- Train a CNN Autoencoder using normal training images.
- Calculate reconstruction errors to identify anomalies.
- Evaluate image-level anomaly detection using AUROC.

### 3. CNN Improvement Experiments
- Compare baseline MSE with Top 1% reconstruction error.
- Train separate CNN Autoencoders using standard data augmentation.
- Compare AUROC scores across the three categories.

### 4. GAN-Based Image Generation
- Train GAN models for the selected categories.
- Generate synthetic images.
- Save generated samples and trained model checkpoints.

### 5. GAN Image Quality Evaluation
- Evaluate generated images using Fréchet Inception Distance (FID).
- Compare the original and updated GAN results.
- Perform visual inspection of generated images.

### 6. Results and Reproducibility
- Record experimental configurations and results.
- Compare the performance of the different methods.
- Document dependencies, dataset attribution, and reproducibility information.


## Generated Outputs
- Generated Images
- GAN Model Checkpoints
- FID Results
- FID Comparison Chart
- Generated Images Comparison

## Evaluation
FID (Fréchet Inception Distance) was used
to evaluate the generated images.

## Results

The FID scores obtained were:

| Category | FID Score |
|---|---:|
| Fruit Jelly | 216.6453 |
| Vial | 284.7734 |
| Wallplugs | 443.9685 |

The results are saved in fid_results.csv.
 
# MVTec-AD2-Research
GAN-Based Illumination-Robust Industrial Anomaly Detection
## CNN Autoencoder Experiments

### Overview

In this part of the project, we worked with three categories from the MVTec AD 2 dataset: fruit_jelly, vial, and wallplugs. We used a CNN autoencoder to examine how well reconstruction errors could help identify anomalous images.

### Methodology

The autoencoder reconstructs an input image, and the difference between the original and reconstructed images is used as an anomaly score.

We compared two ways of calculating this score. The first uses the Mean Squared Error (MSE) across the entire image. The second focuses on the 1% of pixels with the highest reconstruction errors.

We evaluated both methods using image-level AUROC to see whether focusing on the highest-error pixels would improve anomaly detection.

### Experimental Results

| Category | Images | MSE AUROC | Top 1% AUROC |
|---|---:|---:|---:|
| fruit_jelly | 80 | 0.7533 | 0.7683 |
| vial | 140 | 0.4155 | 0.4835 |
| wallplugs | 150 | 0.4956 | 0.5122 |

### Discussion

The results varied across the three categories. Fruit_jelly performed better than the other two, reaching an AUROC of 0.7683 with the Top 1% method.

For vial, the AUROC increased from 0.4155 to 0.4835. Wallplugs showed a smaller improvement, from 0.4956 to 0.5122.

Although the Top 1% method improved the results in all three categories, the scores for vial and wallplugs remained close to or below 0.5. This suggests that reconstruction error alone was not reliable enough for these categories.

Overall, the experiment gave us a useful baseline and helped us identify where the model still needs improvement.

### Experimental Setup

We trained a CNN autoencoder using normal training images from the MVTec AD 2 dataset. The experiments focused on three categories: fruit_jelly, vial, and wallplugs.

For the baseline training, we used five epochs with a batch size of 8 and a learning rate of 0.001. The model was optimized using Adam, with Mean Squared Error (MSE) as the loss function. Training images were shuffled during loading.

After training, the model weights were saved separately for each category. We then evaluated the models on the public test images using two anomaly scores: the average reconstruction error across the image and the average error of the highest 1% of pixels. We compared their performance using image-level AUROC.


## CNN Autoencoder Results

The CNN Autoencoder was evaluated on three MVTec AD2 categories using image-level AUROC.

| Category | Baseline AUROC | Top 1% AUROC | Standard Augmentation AUROC |
|---|---:|---:|---:|
| fruit_jelly | 0.7533 | 0.7683 | 0.6042 |
| vial | 0.4155 | 0.4835 | 0.3546 |
| wallplugs | 0.4956 | 0.5122 | 0.5030 |

### CNN Results Discussion

The Top 1% reconstruction-error method improved AUROC across all three categories compared with the baseline.

Standard augmentation produced mixed results. It slightly improved wallplugs but reduced AUROC for fruit_jelly and vial.

These findings indicate that the effectiveness of anomaly detection improvements depends on the dataset category.



## GAN Image Generation Results

GAN-based image generation was evaluated for three MVTec AD2 categories using the Fréchet Inception Distance (FID). Lower FID values indicate better similarity between generated and reference image distributions.

| Category | Previous FID | Updated FID | Outcome |
|---|---:|---:|---|
| fruit_jelly | 216.6453 | 315.3832 | Performance worsened |
| vial | 284.7734 | 344.4571 | Performance worsened |
| wallplugs | 443.9685 | 431.3097 | Slight improvement |

### GAN Results Discussion

The updated GAN experiments did not consistently improve image generation quality. FID increased for fruit_jelly and vial, indicating poorer performance, while wallplugs showed a modest reduction in FID.

These results illustrate the challenges of GAN-based image generation for industrial object categories.


## November 2026 documentation update — reproducible evidence status

The *original* CNN image-level classification results are in `results/improvement_results.csv`.
The earlier 10-epoch GAN FID results are in `fid_results.csv`, while the 50-epoch revised GAN results are in `gan_fid_comparison.csv`. 
These are **not directly controlled FID comparisons**, because architecture/image resolution, training duration and FID preprocessing differ.
The GAN component measures image generation fidelity only; there is **no validated GAN-augmented CNN detection experiment** in the supplied repository.
Do not claim that GAN augmentation improves detection accuracy.

The supplied `Additional_Experiments.ipynb` adds two simple baselines (mean normal image, PCA), fixed-model scoring ablation (MSE/Top 1%/5%/10%), a synthetic brightness sensitivity test, stratified bootstrap confidence intervals, and an availability inspection for public-test anomaly masks.

 The additional experiments include statistical baselines, anomaly-scoring ablations, synthetic brightness sensitivity analysis, bootstrap confidence intervals, pixel-level AUROC, and approximate AUPRO.
  The complete evaluation results are maintained in the project's results directory.  

### Training and comparisons

- Baseline and standard-augmentation CNN: 128×128 RGB, 5 epochs per category, batch size 8, Adam learning rate 0.001, MSE, training on `train/good` images; no explicit seed in the training notebooks.

- Standard augmentation: random horizontal/vertical flips, rotations ±10°, brightness and contrast jitter 0.15; this changes the training condition but random initialization is uncontrolled.

- GAN: early run 10 epochs with 64×64 generator; revised run 50 epochs with 128×128 generator, batch 16, latent dim 100, Adam LR 0.0002, betas (0.5,0.999), BCE-with-logits, revised real-label smoothing 0.9. Original and revised FID are protocol-confounded.

- Exact-duplicate hash checking did not reveal byte-identical train/test overlaps in the locally executed check; this does not rule out visually near-duplicate or source leakage.

- Synthetic brightness perturbation is **not official MVTec AD 2 lighting-condition validation**.

- Any AUPRO from the added local evaluations is an **approximation**, not an official benchmark score.

 


 
