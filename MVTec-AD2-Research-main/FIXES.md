# What was reviewed, what was fixed, what is still open

## Findings in the existing work
1. The research question (GAN augmentation under illumination shift) is **not tested**; only GAN fidelity (FID) exists. The paper therefore reports CNN-AE vs. baselines, scoring-rule, augmentation and brightness experiments and makes no GAN-augmentation claim.
2. Two evaluation pipelines (default Pillow resize + 3-channel flat top-1% vs. bilinear resize + channel-averaged residual) give slightly different AUROC for the same checkpoints (e.g. vial 0.4155 vs 0.4327). Both are reported, never pooled.
3. Training seeds were never fixed; the bootstrap CI measures test-set sampling only.
4. Validation split unused; k (top-k) and method comparisons were looked at on the test set.
5. FID comparison old vs. new is confounded (64 vs 128 px, 10 vs 50 epochs, label smoothing, normalize flag, and the real reference images saved at 64x64 appear to be reused). `save_image(normalize=True)` rescales every image individually. 100 vs 100 images is far too few for 2048-d FID.
6. `Model_Evaluation.ipynb` saves histograms for several categories from whichever global `scores` was computed last; regenerate them with `src/analyze_scores.py`.
7. `Reproducibility_Statement.md` listed different package versions from `environment_info.json` / `requirements.txt` (corrected).
8. README typo ("he GAN component") fixed.

## Added code (src/) -- NOT yet run on the dataset
| Script | Purpose |
|---|---|
| `metrics.py`, `lighting.py` | top-k scores, stratified & paired bootstrap, approximate AUPRO, per-group AUROC, lighting tag parser. Unit-tested on synthetic data (AUPRO: perfect=1.0, random~0.16). |
| `common.py` | seeding, identical CNN-AE / DCGAN architectures, datasets (baseline / standard_aug / gan_aug), training with learning curves |
| `train_gan.py` | seeded DCGAN, loss log, fixed [0,1] image export |
| `train_ae_multiseed.py` | 5-seed CNN-AE runs, brightness test, per-image scores with lighting tag |
| `fid_controlled.py` | FID + KID with held-out real images and noise floor |
| `analyze_scores.py` | per-lighting AUROC, histograms, seed mean/std |

## Suggested run order
```
python src/train_gan.py --category vial --seed 0 --epochs 50           # per category
python src/train_gan.py --category vial --generate 300 --ckpt gan_runs/vial_seed0_G.pth
python src/train_ae_multiseed.py --variants baseline standard_aug gan_aug --seeds 0 1 2 3 4
python src/analyze_scores.py --in results/multiseed
python src/fid_controlled.py
```
Check `condition_counts.csv` first: the lighting tag is parsed from file names (e.g. `000_overexposed_mask.png`) and may be `unknown` for good images if they are named differently.
Note: `gan_aug` adds images, so it also adds optimizer steps; report this confound or equalise steps.
