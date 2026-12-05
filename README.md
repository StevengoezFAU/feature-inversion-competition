# Feature to Image Inversion

Solution for Competition 4 of CAP 6415 Computer Vision (FAU, Fall 2026).
Author: William Steven Goez Marin.

The task gives 5000 feature maps of shape `(256, 64, 64)`, stored as float16. Each one was computed from a
256x256 RGB image by an unknown encoder. The goal is to rebuild the 5000 images. Submissions are scored with
LPIPS against the hidden originals (lower is better). We get no example image/feature pairs and no
description of the encoder.

## Approach

The pipeline has four ideas, one per stage.

```mermaid
flowchart LR
    A[Competition features<br/>5000 x 256 x 64 x 64] --> B[1. Identify the encoder<br/>statistics + inversion residual]
    R[Reference images<br/>Kaggle ImageNet 256] --> B
    B --> C[2. Train a decoder<br/>features to image, L1 + LPIPS]
    R --> C
    C --> D[3. Per image optimization<br/>match the features exactly]
    B --> D
    D --> E[4. Validate on held out images<br/>LPIPS, PSNR, timing]
    E --> F[5000 PNG files<br/>submission.zip]
```

**1. Identify the encoder.** A `(256, 64, 64)` output from a 256x256 input means 256 channels at stride 4.
Several well known pretrained networks produce exactly that shape at an early layer: ResNet layer1, the third
block of VGG, the Stable Diffusion VAE encoder after its second down block, and the first stage of ConvNeXt
XLarge. `01_identify_encoder.py` tests 19 such candidates, each with three input normalizations, in two steps.

- *Statistics.* Reference images go through each candidate. Per channel means, per channel stds and the
  256x256 channel correlation matrix are compared with the same statistics of the competition features.
  Channel correlations do not change under a per channel scale and offset, so this test still works if the
  features were rescaled.
- *Inversion residual.* For the best candidates, a few competition samples are inverted by gradient descent.
  With the right encoder there is an image whose features match the target almost exactly, so the relative
  error `||E(x) - y|| / ||y||` becomes small. With a wrong encoder no image can match and the error stays high.
  This is the test that decides. A per channel affine calibration is also tried, in case the features were
  standardized after the encoder.

**2. Learned decoder.** A convolutional decoder (2.9M parameters with the default width of 256, two 2x
upsampling stages) is trained on reference images to map features back to pixels, with L1 + LPIPS(vgg) loss.
Training features are rounded to float16 to match the competition data. Its output is the starting image of
stage 3. Whether that start actually helps is measured in stage 4, which compares `decoder_only`,
`inversion_from_gray` and `decoder_plus_inversion` on the same held out images.

**3. Per image optimization.** Starting from the decoder output, each image is refined with Adam so that its
features match the target: minimize `||E(x) - y||^2 / ||y||^2 + lambda * TV(x)`. The image is kept in logit
space (`x = sigmoid(z)`) so every pixel stays inside `[0, 1]`. A cosine learning rate schedule and mixed
precision keep it fast. This is the classic inversion of Mahendran and Vedaldi, made faster and more stable by
the learned starting point (an amortized plus iterative approach).

**4. Validation.** The validation phase of the competition was over, so the score is estimated locally:
held out reference images are encoded, stored as float16 and reconstructed with each setting. LPIPS (AlexNet
and VGG), PSNR, feature error and time per image are reported, and the best setting is used for the final run.

## Results

Fill this table with `outputs/validation/validation_results.md` after running `03_validate.py`.

| Setting | LPIPS (alex) | LPIPS (vgg) | PSNR (dB) | Feature error | Seconds per image |
|---|---|---|---|---|---|
| decoder_only | | | | | |
| inversion_from_gray | | | | | |
| decoder_plus_inversion | | | | | |
| more_steps | | | | | |
| no_total_variation | | | | | |
| lower_learning_rate | | | | | |

Identified encoder: *(fill in from `outputs/identification/selected_encoder.json`)*

## How to reproduce

### On Google Colab (recommended)

1. Open `notebooks/run_on_colab.ipynb` in Colab (File > Open notebook > GitHub, paste this repository URL).
2. Runtime > Change runtime type > T4 GPU > Save.
3. In the second code cell, set `REPOSITORY_URL` to this repository.
4. Run the cells in order. Each stage prints its progress and saves its results to Google Drive.

Every new Colab session needs the first three steps again (mount Drive, get the code, download the data),
because the data lives on the temporary Colab disk. Results on Drive are kept, and stages 2 and 4 resume
from where they stopped.

### On any machine with a GPU

```bash
pip install -r requirements.txt
python scripts/00_download_data.py          # features + reference images
python scripts/run_smoke_test.py            # optional: every stage on a few images
python scripts/01_identify_encoder.py
python scripts/02_train_decoder.py
python scripts/03_validate.py
python scripts/04_reconstruct.py            # run again to resume, or split with --start-index/--end-index
python scripts/05_make_submission.py        # writes outputs/submission.zip
python -m pytest -q tests                   # unit tests, CPU only
```

All scripts take `--config` (default `configs/default.yaml`). Stages 1 to 5 also take `--smoke-test`.

If the automatic download of the features fails (the SharePoint link can require an FAU sign in), download the
file in a browser and pass it with `--features-archive /path/to/file`. Zip, tar and 7z archives are supported.

### Running time

Every long stage prints its elapsed and remaining time while it runs. `03_validate.py` also prints the
estimated hours for the 5000 images with the best setting on the current GPU, so the final run can be planned
before starting it.

## Repository structure

```
configs/
  default.yaml          every setting, with comments
  colab.yaml            Colab paths (data on local disk, results on Google Drive)
src/feature_inversion/
  config.py             YAML loading, base config inheritance, smoke test overrides
  paths.py              where each stage reads and writes
  download.py           SharePoint download, archive extraction, Kaggle reference images
  data.py               feature files, reference images, train/validation split
  encoders.py           the 19 candidate encoders and the FeatureEncoder wrapper
  statistics.py         feature statistics and candidate comparison
  identification.py     stage 1
  decoder.py            stage 2
  inversion.py          optimization based inversion
  pipeline.py           decoder start + inversion for one batch
  metrics.py            LPIPS and PSNR
  evaluation.py         stage 3
  reconstruction.py     stage 4, resumable
  submission.py         stage 5, checks and zip
scripts/                one entry point per stage, plus run_smoke_test.py
notebooks/              Colab notebook that runs everything
tests/                  CPU unit tests with random weights
```

## Outputs

```
outputs/
  environment.json                      library versions and GPU used
  reference_split.json                  which reference images are used for training and validation
  identification/feature_profile.json   statistics of the competition features
  identification/candidate_report.json  every candidate with its scores
  identification/selected_encoder.json  the encoder used by the next stages
  identification/preview_*.png          inversions of a few samples, one image per tested candidate
  decoder/decoder_checkpoint.pt         decoder weights, optimizer and scheduler (for resuming)
  decoder/training_log.csv
  validation/validation_report.json
  validation/validation_results.md
  validation/comparison_grid.png        real images on top, then one row per setting
  reconstructions/sample*.png           the 5000 reconstructions
  reconstruction_log.csv                final feature error of every sample
  submission.zip
```

## Reproducibility

- One seed (`seed` in the config) controls the reference split, the sample choices and the training.
- The reference split is deterministic and saved to `reference_split.json`.
- Library versions and the GPU are saved to `environment.json` by every stage.
- `torch.backends.cudnn.benchmark` is on for speed, so results can differ in the last decimals between GPUs.

## Design decisions

- **Identify first, then invert.** If the encoder is known exactly, feature inversion from such an early layer
  (256 x 64 x 64 = 1,048,576 feature values for 3 x 256 x 256 = 196,608 pixel values) is close to a well posed problem. The whole
  pipeline depends on this step, so it is a separate stage with a clear verdict and preview images.
- **Two identification tests.** Statistics are cheap and rank all 57 candidate and normalization pairs; the
  inversion residual is expensive but decisive, so it only runs on the best few.
- **Logit parameterization.** Keeps pixels in `[0, 1]` without clipping, which would stop the gradients.
- **Float16 rounding everywhere.** Training and validation features get the same rounding as the competition
  data, so the decoder and the local LPIPS estimate see the same input distribution.
- **Validation decides the final setting.** The reconstruction stage reads the best setting from the
  validation report instead of a hand picked value.
- **Resumable stages.** Colab sessions stop. Decoder training saves checkpoints and reconstruction skips the
  PNG files that already exist; every file is written to a temporary name first and then renamed, so a stop
  in the middle never leaves a broken file.

## Limitations

- If the hidden encoder is not one of the 19 candidates, stage 1 reports "Clear match: NO" and the
  inversion stages are not meaningful. New candidates can be added to `CANDIDATES` in `encoders.py`.
- The thresholds of the "clear match" verdict (relative error below 0.35 and below half of the best different
  encoder) are heuristics. The preview images are the final check.
- The local LPIPS uses ImageNet images that look like the competition images but are not the same images.

## References

- A. Mahendran and A. Vedaldi. Understanding Deep Image Representations by Inverting Them. CVPR 2015.
- A. Dosovitskiy and T. Brox. Inverting Visual Representations with Convolutional Networks. CVPR 2016.
- R. Zhang, P. Isola, A. Efros, E. Shechtman and O. Wang. The Unreasonable Effectiveness of Deep Features as a
  Perceptual Metric (LPIPS). CVPR 2018.
- K. He, X. Zhang, S. Ren and J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.
- K. Simonyan and A. Zisserman. Very Deep Convolutional Networks for Large-Scale Image Recognition. ICLR 2015.
- R. Rombach, A. Blattmann, D. Lorenz, P. Esser and B. Ommer. High-Resolution Image Synthesis with Latent
  Diffusion Models. CVPR 2022.
- Z. Liu, H. Mao, C. Wu, C. Feichtenhofer, T. Darrell and S. Xie. A ConvNet for the 2020s. CVPR 2022.
