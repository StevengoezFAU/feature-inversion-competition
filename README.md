# Feature to Image Inversion

Solution for Competition 4 of CAP 6415 Computer Vision (FAU, Fall 2026), by William Steven Goez Marin.

The task gives 5000 feature maps of shape `(256, 64, 64)`, stored as float16. Each one was computed from a
256x256 RGB image by an encoder that is not disclosed, and the goal is to rebuild the 5000 images.
Submissions are scored with LPIPS against the hidden originals (lower is better). There are no example
image and feature pairs and no description of the encoder.

## Quick start (to reproduce the submission)

1. Download the competition features archive from the competition link (it asks for an FAU sign in) and save it
   in Google Drive as `MyDrive/feature_inversion/features.zip`. Another location works too, by changing
   `FEATURES_ARCHIVE` in step 2 of the notebook.
2. Open the notebook in Colab with this link:
   [run_on_colab.ipynb](https://colab.research.google.com/github/StevengoezFAU/feature-inversion-competition/blob/main/notebooks/run_on_colab.ipynb)
3. Choose Runtime > Change runtime type > T4 GPU > Save, then Runtime > Run all, and accept the Google Drive
   permission.
4. When it finishes, `MyDrive/feature_inversion/outputs/submission.zip` holds the 5000 PNG files in a
   `submission/` folder, ready to upload. The validation table and every intermediate result are in the same
   `outputs` folder.

Nothing else has to be edited. The reference images download by themselves from Kaggle
(`dimensi0n/imagenet-256`). If kagglehub asks for credentials outside Colab, create a Kaggle API token in
kaggle.com > Settings > API. Every long stage prints its remaining time and resumes after a disconnection when
Run all is clicked again.

## Approach

```mermaid
flowchart LR
    A[Competition features<br/>5000 x 256 x 64 x 64] --> B[1. Identify the encoder<br/>statistics + inversion residual]
    R[Reference images<br/>Kaggle ImageNet 256] --> B
    B -->|no clear match| S[1b. Align a surrogate<br/>channel matching]
    A --> S
    S --> C[2. Train a decoder<br/>surrogate features to image]
    R --> C
    C --> D[3. Per image optimization<br/>through the aligned surrogate]
    S --> D
    D --> E[4. Proxy validation<br/>LPIPS on known images]
    E --> F[5000 PNG files<br/>submission.zip]
```

**1. Identify the encoder.** A `(256, 64, 64)` output from a 256x256 input means 256 channels at stride 4.
Several pretrained networks give exactly that shape at an early layer, among them ResNet layer1, the third
block of VGG, the Stable Diffusion VAE encoder after its second down block and the first stage of ConvNeXt
XLarge. `01_identify_encoder.py` tests 19 such candidates with three input normalizations each. A cheap test
compares per channel statistics and the channel correlation matrix with those of the competition features,
and the best candidates then go through the decisive test. A few competition samples are inverted by
gradient descent, and with the right encoder the relative error `||E(x) - y|| / ||y||` becomes small because
an image whose features match the target exists. With a wrong encoder the error stays high.

**1b. Align a surrogate.** When no candidate matches, the closest public encoder is used as a surrogate and
its channels are lined up with the competition channels. The order of the channels and their scale are the
two things a different encoder is most likely to change, so `01b_align_channels.py` first matches channels
one to one with the Hungarian algorithm on statistics that ignore order and scale (fraction of zeros, std over
mean, skewness, kurtosis and spatial smoothness). It then inverts 32 competition samples through the aligned
surrogate and matches the channels again by the spatial correlation between the competition maps and the
maps of the reconstructed images, for three rounds. Each channel is also rescaled so its mean matches the
competition mean.

**2. Learned decoder.** A convolutional decoder (2.9M parameters with the default width of 256, two 2x
upsampling stages) learns to map surrogate features back to pixels with an L1 plus LPIPS(vgg) loss on
reference images. Training features are rounded to float16 like the competition data. At test time the
decoder reads features of an encoder it has never seen, aligned to the surrogate. Training reproduces that
situation. Half of the batches come from five other public ResNet encoders (ResNet152 V1, ResNeXt101 32x8d
V1, Wide ResNet50 V1, ResNeXt50 V1 and ResNet50 V2), each aligned to the surrogate with the method of stage
1b, and the other half from the surrogate itself. Gaussian noise and channel dropout on the input add more
robustness. The validation proxy is never used for training. Competition features reach the decoder through
the inverse of their alignment.

**3. Per image optimization.** Starting from the decoder output, each image is refined with Adam so that the
aligned surrogate features match the target, minimizing `||E(x) - y||^2 / ||y||^2 + lambda * TV(x)`. The image
lives in logit space (`x = sigmoid(z)`) so every pixel stays inside `[0, 1]`, and a cosine learning rate
schedule with mixed precision keeps it fast. This is the inversion of Mahendran and Vedaldi with the learned
start of Dosovitskiy and Brox.

**4. Proxy validation.** The validation phase of the competition was over, so the score is estimated
locally. Evaluating with the surrogate itself would be unfair, because the real encoder is a different
network. Instead a known encoder (torchvision ResNet101 V1, stem and layer1) plays the hidden encoder. Held
out reference images go through it, the surrogate is aligned to it with exactly the method of stage 1b, and
every reconstruction setting is scored with LPIPS against the real images. The settings go from the decoder
alone to inversions of 30, 100 and 300 steps with different smoothness and learning rates. The setting with
the lowest LPIPS is used for the 5000 images, so the final configuration comes from a measurement and not
from a guess.

## What we found about the encoder

The competition features are never negative, so they come right after a ReLU. On the profiled samples 18.72%
of the values are exactly zero, the mean is 0.579, the std is 0.6434 and the largest value is 14.49.

None of the 19 candidates passed the identification. The lowest inversion residual was 0.629 (ResNet50 V2
layer1 with a per channel calibration) and the next family was the Stable Diffusion VAE at 0.661. A correct
encoder would be far below the clear match threshold of 0.35, so the verdict was "Clear match NO".

A residual test fails if the hidden encoder shuffled or rescaled its channels, so a wider search followed.
`scripts/extra_fingerprint_sweep.py` describes a feature distribution with fingerprints that do not change
when channels are moved or rescaled. Those are the sorted per channel zero fractions, the sorted per channel
std over mean and the eigenvalue spectrum of the channel correlation matrix. It compares the competition
features with every public encoder in torchvision, timm, Hugging Face and Keras that gives 256 channels at
stride 4. Two comparisons measure the noise of the method itself, the competition features against other
competition samples and ResNet50 against itself on other images.

| Encoder | Fingerprint distance |
|---|---|
| Noise floor (two independent comparisons) | 0.0569 and 0.0598 |
| timm `resnet50.tv_in1k` (torchvision ResNet50 V1 weights) | 0.2228 |
| timm `resnext101_32x8d.tv` | 0.2682 |
| timm `seresnext50_32x4d.racm` | 0.2766 |
| timm `resnet152.tv` | 0.3078 |
| Keras ResNet50 | 0.3872 |
| Control with random weights | 1.05 |

The torchvision V1 ResNets are clearly the closest family, but the best distance is about four times the
noise floor, so none of them is the hidden encoder. The channel alignment of stage 1b pointed the same way.
After alignment the best candidates reached a relative feature error between 0.6263 and 0.6466, against
0.6541 for the control with random weights.

### Second search, with controls

A failed search can also mean a broken test, so `scripts/extra_encoder_search.py` first checks the method
on encoders we know and then searches again with many more candidates. The whole run took 0.69 hours on a
T4 GPU.

| Control (32 ImageNet images) | Fingerprint | Relative feature error | LPIPS (alex) |
|---|---|---|---|
| Plain gray image, for reference | | | 0.9604 |
| A. Right encoder, channels in order, 300 steps from gray | | 0.2243 | 0.1718 |
| A. Right encoder, channels in order, 1000 steps from gray | | 0.1423 | 0.1046 |
| B. Right encoder, channels shuffled and rescaled, full alignment | 0.0598 | 0.1149 | 0.1017 |
| C. Hidden ResNet101 V1, surrogate ResNet50 V1, full alignment | 0.3389 | 0.5633 | 0.8301 |
| C. Hidden ResNet50 V2, surrogate ResNet50 V1, full alignment | 0.6453 | 0.6289 | 0.8589 |

Controls A and B show that the method works. With the right encoder the error falls to 0.11 to 0.14, and in
control B the alignment recovered all 256 channels of a shuffled and rescaled encoder. Control C shows what
a different encoder of the same family looks like. The error stays between 0.56 and 0.63 and the
reconstructions are poor.

The search then compared 123 combinations of 42 public encoders and input preprocessings with the
competition features. Among them were Detectron2 ResNet50, ResNet101 and ResNeXt101 32x8d (ImageNet and COCO
Faster/Mask R-CNN weights, BGR 0 to 255 input), all torchvision ResNets with BGR input, unnormalized input,
0 to 255 input and BatchNorm left in train mode, CLIP RN50 and RN101, DINO, SwAV, Barlow Twins, VICReg, MoCo
v2 and v3, DenseNet transition layers, VGG pool3 on 512 pixel input, ResNet18 and ResNet34 layer3 on 1024
pixel input, and ConvNeXt-B and Swin-B on 512 pixel input. The two robust ResNet checkpoints could not be
downloaded. The best fingerprint was still torchvision ResNet50 V1 (0.2196 with BGR input, 0.2228 with the
standard input). The three Detectron2 ResNeXt101 checkpoints gave identical numbers (best 0.2891), since
Detectron2 does not train the stem and res2 by default. For every candidate the correlation between its
channel means and the competition channel means, in their own channel order, stayed between -0.136 and
0.149, so no candidate matches without reordering. The six best candidates were aligned and inverted on 32
competition samples.

| Candidate on the competition features | Fingerprint | Relative feature error after alignment |
|---|---|---|
| torchvision ResNeXt101 32x8d V1, BGR input | 0.2596 | 0.6289 |
| torchvision ResNeXt101 32x8d V1 | 0.2682 | 0.6343 |
| torchvision ResNet50 V1 | 0.2228 | 0.6430 |
| torchvision ResNet50 V1, BGR input | 0.2196 | 0.6449 |
| Detectron2 ResNeXt101 32x8d, torchvision style input | 0.2891 | 0.6489 |
| torchvision ResNet50 V1, BatchNorm in train mode | 0.2301 | 0.6556 |

All of them stay in the range of control C and far from controls A and B. Our conclusion is that the encoder
is not a public checkpoint. It behaves like another network of the ResNet family trained privately, and the
closest public one (torchvision ResNet50 V1) is the surrogate used for the submission. ResNeXt101 reached a
slightly lower error (0.6289 against 0.6430), but the difference is small on 32 samples and ResNet50 is
several times lighter, so it stays the surrogate.

Control C also measured inversion settings with a wrong encoder. Inverting from gray gave LPIPS between 0.80
and 0.86 for every setting, and 1000 steps scored worse than 300 steps with both hidden encoders. A long
inversion follows the wrong encoder instead of the image. That is why the decoder trains on other encoders
and why the validation tries short inversions and the decoder alone.

## Results

The table comes from `outputs/validation/validation_results.md` after `03_validate.py` on a T4 GPU. ResNet101
V1 played the hidden encoder on 100 held out images, and its channels were aligned to the surrogate with a
final relative feature error of 0.551. Every inversion setting starts from the decoder output except
`inversion_from_gray`, and uses a learning rate of 0.05 and a total variation weight of 0.01 unless its name
says otherwise.

| Setting | Inversion steps | LPIPS (alex) | LPIPS (vgg) | PSNR (dB) | Feature error | Seconds per image |
|---|---|---|---|---|---|---|
| **decoder_only** | 0 | **0.5744** | **0.5786** | 11.48 | 0.7806 | 0.08 |
| inversion_from_gray | 300 | 0.7524 | 0.6770 | 11.87 | 0.5615 | 0.62 |
| decoder_plus_inversion | 300 | 0.7055 | 0.6488 | 11.51 | 0.5672 | 0.62 |
| very_short_inversion | 30 | 0.7749 | 0.6451 | 11.41 | 0.6602 | 0.09 |
| no_total_variation | 300 | 0.7052 | 0.6496 | 11.51 | 0.5672 | 0.62 |
| lower_learning_rate (0.02) | 300 | 0.6842 | 0.6301 | 11.54 | 0.5804 | 0.62 |
| short_inversion | 100 | 0.7167 | 0.6366 | 11.48 | 0.6032 | 0.22 |
| strong_total_variation (0.05) | 300 | 0.7042 | 0.6487 | 11.53 | 0.5673 | 0.62 |

The decoder alone gave the best LPIPS (0.5744 with AlexNet), so the submission uses it for the 5000 images. The
validation estimated 0.11 hours for all of them on the T4. Every inversion lowered the feature error and made
LPIPS worse, between 0.6842 and 0.7749. That agrees with control D of the encoder search: with an encoder that is
not the hidden one, matching its features pulls the image away from the original. The decoder trained on
aligned features of five other encoders is what made the difference. Inverting from gray scored 0.7524, the
decoder alone 0.5744, and a plain gray image 0.9604.

The competition score is probably worse than 0.5744. The hidden encoder of the competition is farther from the
surrogate than the proxy is. Its alignment ended at a relative error of 0.643 in the search, against 0.551 for
the proxy. The surrogate alignment history and the final channel order are saved in
`identification/selected_encoder.json`.

## How to reproduce

### On Google Colab (recommended)

Open `notebooks/run_on_colab.ipynb` in Colab with File > Open notebook > GitHub and this repository URL.
Choose Runtime > Change runtime type > T4 GPU > Save, then Runtime > Run all and accept the Google Drive
permission. Every stage prints its progress, saves its results to Google Drive and stops the run if it fails.
The features archive is expected on Drive at `MyDrive/feature_inversion/features.zip`, because the SharePoint
link asks for an FAU sign in. The last cell disconnects the runtime.

After a disconnection, Run all again. The data is unpacked again because it lives on the temporary Colab disk,
the identification is skipped when its report is on Drive, and decoder training and reconstruction resume from
where they stopped.

### On any machine with a GPU

```bash
pip install -r requirements.txt
python scripts/00_download_data.py --features-archive /path/to/features.zip
python -m pytest -q tests                   # unit tests, CPU only
python scripts/run_smoke_test.py            # every stage on a few images
python scripts/01_identify_encoder.py
python scripts/01b_align_channels.py
python scripts/02_train_decoder.py
python scripts/03_validate.py
python scripts/04_reconstruct.py            # run again to resume, or split with --start-index/--end-index
python scripts/05_make_submission.py        # writes outputs/submission.zip
python scripts/extra_fingerprint_sweep.py   # optional, the encoder search behind the surrogate choice
python scripts/extra_encoder_search.py     # optional, controls + Detectron2, CLIP, SSL and other encoders
```

All scripts take `--config` (default `configs/default.yaml`), and the stages also take `--smoke-test`.
Zip, tar and 7z archives are supported for the features. The sweep also uses `transformers` and `tensorflow`
when they are installed (both come with Colab) and skips those encoders otherwise.

### Running time

Every long stage prints its elapsed and remaining time. `03_validate.py` also prints the estimated hours for
the 5000 images with the best setting on the current GPU, so the final run can be planned before it starts.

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
  encoders.py           the 19 candidate encoders, FeatureEncoder and AlignedEncoder
  statistics.py         feature statistics and candidate comparison
  identification.py     stage 1
  fingerprints.py       order and scale free fingerprints used by the sweep
  alignment.py          stage 1b, the proxy alignment of validation and the foreign encoders of the decoder
  decoder.py            stage 2
  inversion.py          optimization based inversion
  pipeline.py           decoder start + inversion for one batch
  metrics.py            LPIPS and PSNR
  evaluation.py         stage 3 (proxy validation)
  reconstruction.py     stage 4, resumable
  submission.py         stage 5, checks and zip
scripts/                one entry point per stage, run_smoke_test.py and the two extra encoder searches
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
  identification/selected_encoder.json  the encoder used by the next stages, with the channel alignment
  identification/preview_*.png          inversions of a few samples, one image per tested candidate
  alignment/alignment_preview.png       competition samples inverted through the aligned surrogate
  alignment/foreign_alignments.json     channel alignment of each public encoder used to train the decoder
  decoder/decoder_checkpoint.pt         decoder weights, optimizer and scheduler (for resuming)
  decoder/training_log.csv
  validation/validation_report.json     includes the validation mode and the proxy alignment history
  validation/validation_results.md
  validation/comparison_grid.png        real images on top, then one row per setting
  reconstructions/sample*.png           the 5000 reconstructions
  reconstruction_log.csv                final feature error of every sample
  submission.zip
  encoder_search/results.json           controls and candidates of scripts/extra_encoder_search.py
```

## Reproducibility

One seed (`seed` in the config) controls the reference split, the sample choices, the alignment and the
training. The reference split is saved to `reference_split.json` and the channel alignment to
`selected_encoder.json`, so later stages never recompute them. Every stage saves the library versions and the
GPU to `environment.json`. `torch.backends.cudnn.benchmark` is on for speed, so results can differ in the last
decimals between GPUs.

## Design decisions

The pipeline identifies the encoder before inverting anything. With the exact encoder, inversion from such an
early layer (1,048,576 feature values for 196,608 pixel values) is close to a well posed problem, so that
check gets its own stage with a clear verdict and preview images. When the verdict is negative, the
surrogate is aligned instead of used as it is, because a public network with the right architecture but a
different training run computes similar features in a different channel order and scale. The alignment is
stored once and every later stage reads it.

The decoder works in the surrogate space and not in the competition space. It can only be trained on
features of images we have, and those come from public encoders. Training it on aligned features of other
public encoders prepares it for the mismatch it meets on the competition features, and the controls showed
that this mismatch is the main problem, much larger than any inversion setting.

Validation uses a proxy encoder instead of the surrogate. Scoring the surrogate on its own features would
hide the mismatch with the real encoder and favour long inversions that only fit the surrogate. The proxy
makes the local test face the same problem as the competition. Validation also decides the final setting,
since the reconstruction stage reads the best setting from the validation report.

The first full run of the decoder training diverged. Its loss became `nan` at step 4800 of 8000 and never
recovered. Since then the training clamps the normalized inputs to a fixed range, keeps alignment scales between
0.01 and 100 (a channel that is always zero gave a scale of 0), clips the gradient norm, skips any step whose
loss is not finite, never saves a checkpoint with non finite weights and goes back to the last checkpoint when
needed. The second run finished all 8000 steps.

Pixels live in logit space, which keeps them inside `[0, 1]` without clipping the gradients. Features are
rounded to float16 everywhere, so the decoder and the local LPIPS estimate see the same input distribution as
the competition data. Colab sessions stop, so decoder training saves checkpoints, reconstruction skips the PNG
files that already exist and every file is written under a temporary name before it is renamed.

## Limitations

The surrogate is not the hidden encoder. After alignment the features of our reconstructions still differ from
the targets by a relative error between 0.63 and 0.66 on the tested samples, against 0.11 to 0.14 with the right
encoder. The reconstructions recover the layout and the large structures better than the fine texture. ResNet101
V1 is closer to the surrogate and to the training encoders of the decoder than the hidden encoder is (alignment
error 0.551 against 0.643), since they are all torchvision ResNets, so the local LPIPS is likely optimistic. The
local estimate also uses ImageNet images that look like the competition images but are not the same images.
The clear match threshold of stage 1 (relative error below 0.35 and below half of the next encoder) is a
heuristic, and the preview images are the final check.

## References

A. Mahendran and A. Vedaldi. Understanding Deep Image Representations by Inverting Them. CVPR 2015.

A. Dosovitskiy and T. Brox. Inverting Visual Representations with Convolutional Networks. CVPR 2016.

R. Zhang, P. Isola, A. Efros, E. Shechtman and O. Wang. The Unreasonable Effectiveness of Deep Features as a
Perceptual Metric. CVPR 2018.

K. He, X. Zhang, S. Ren and J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016.

H. W. Kuhn. The Hungarian Method for the Assignment Problem. Naval Research Logistics Quarterly, 1955.

Y. Li, J. Yosinski, J. Clune, H. Lipson and J. Hopcroft. Convergent Learning. Do Different Neural Networks
Learn the Same Representations? ICLR 2016.

K. Simonyan and A. Zisserman. Very Deep Convolutional Networks for Large-Scale Image Recognition. ICLR 2015.

R. Rombach, A. Blattmann, D. Lorenz, P. Esser and B. Ommer. High-Resolution Image Synthesis with Latent
Diffusion Models. CVPR 2022.

Z. Liu, H. Mao, C. Wu, C. Feichtenhofer, T. Darrell and S. Xie. A ConvNet for the 2020s. CVPR 2022.
