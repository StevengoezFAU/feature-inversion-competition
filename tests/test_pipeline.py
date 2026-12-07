"""Fast CPU tests with random weights. They check shapes and logic, not reconstruction quality."""

import os
import sys
import zipfile

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.alignment import match_by_signatures, match_by_spatial_correlation, channel_signatures  # noqa: E402,E501
from feature_inversion.decoder import build_decoder  # noqa: E402
from feature_inversion.download import build_sharepoint_download_urls  # noqa: E402
from feature_inversion.encoders import AlignedEncoder, FeatureEncoder, build_backbone, to_base_space  # noqa: E402
from feature_inversion.inversion import invert_features, measure_feature_error  # noqa: E402
from feature_inversion.statistics import compare_summaries, compute_calibration, summarize_features  # noqa: E402
from feature_inversion.submission import run_submission  # noqa: E402


def test_config_smoke_overrides():
    config = load_config("configs/colab.yaml", smoke_test=True)
    assert config["paths"]["output_dir"].endswith("outputs_smoke")
    assert config["reconstruction"]["sample_limit"] == 8
    assert config["inversion"]["learning_rate"] == 0.05


def test_sharepoint_urls():
    share_url = "https://example.sharepoint.com/:u:/g/personal/some_user/TOKEN123?e=abc"
    download_urls = build_sharepoint_download_urls(share_url)
    assert download_urls[0] == share_url + "&download=1"
    assert download_urls[1] == "https://example.sharepoint.com/personal/some_user/_layouts/15/download.aspx?share=TOKEN123"


def test_decoder_output_shape():
    decoder = build_decoder(256, 128)
    with torch.no_grad():
        images = decoder(torch.randn(2, 256, 64, 64))
    assert tuple(images.shape) == (2, 3, 256, 256)
    assert float(images.min()) >= 0.0 and float(images.max()) <= 1.0


def test_encoder_output_shapes():
    candidate_names = ["resnet50_v1_layer1", "vgg16_relu3_3", "vgg16_bn_relu3_3", "vgg19_relu3_4"]
    for candidate_name in candidate_names:
        backbone = build_backbone(candidate_name, pretrained=False)
        feature_encoder = FeatureEncoder(backbone, "imagenet").eval()
        with torch.no_grad():
            features = feature_encoder(torch.rand(1, 3, 256, 256))
        assert tuple(features.shape) == (1, 256, 64, 64), candidate_name


def test_inversion_reduces_feature_error():
    torch.manual_seed(0)
    backbone = build_backbone("resnet50_v1_layer1", pretrained=False)
    feature_encoder = FeatureEncoder(backbone, "imagenet").eval()
    # Smooth random image, closer to a photo than pure noise
    true_images = torch.nn.functional.interpolate(torch.rand(1, 3, 16, 16), size=(256, 256), mode="bilinear")
    with torch.no_grad():
        target_features = feature_encoder(true_images)
    initial_images = torch.full_like(true_images, 0.5)
    initial_error = float(measure_feature_error(feature_encoder, initial_images, target_features)[0])
    settings = {"steps": 20, "learning_rate": 0.05, "final_learning_rate_ratio": 0.1, "total_variation_weight": 0.0}
    final_images, final_errors = invert_features(feature_encoder, target_features, initial_images, settings, use_amp=False)
    assert tuple(final_images.shape) == (1, 3, 256, 256)
    assert float(final_errors[0]) < initial_error


def test_identical_features_compare_perfectly():
    features = torch.rand(2, 256, 8, 8)
    summary = summarize_features(features)
    comparison = compare_summaries(summary, summary)
    assert comparison["stats_score"] > 0.999
    scale, offset = compute_calibration(summary, summary)
    assert torch.allclose(scale, torch.ones_like(scale), atol=1e-4)
    assert torch.allclose(offset, torch.zeros_like(offset), atol=1e-4)


def test_submission_zip(tmp_path):
    features_directory = tmp_path / "features"
    output_directory = tmp_path / "outputs"
    reconstructions_directory = output_directory / "reconstructions"
    features_directory.mkdir()
    reconstructions_directory.mkdir(parents=True)
    for position in range(3):
        sample_name = f"sample{position:06d}"
        np.save(features_directory / (sample_name + ".npy"), np.zeros((256, 64, 64), dtype=np.float16))
        Image.new("RGB", (256, 256)).save(reconstructions_directory / (sample_name + ".png"))
    config = {
        "paths": {"features_dir": str(features_directory), "output_dir": str(output_directory)},
        "reconstruction": {"sample_limit": None},
    }
    zip_path = run_submission(config)
    with zipfile.ZipFile(zip_path) as archive:
        names = sorted(archive.namelist())
    assert names == ["submission/sample000000.png", "submission/sample000001.png", "submission/sample000002.png"]


def test_aligned_encoder_and_base_space_are_inverse():
    torch.manual_seed(0)
    backbone = build_backbone("resnet50_v1_layer1", pretrained=False)
    base_encoder = FeatureEncoder(backbone, "imagenet").eval()
    permutation = torch.randperm(256)
    scale = torch.rand(256) + 0.5
    aligned_encoder = AlignedEncoder(base_encoder, permutation, scale).eval()
    images = torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        base_features = base_encoder(images)
        aligned_features = aligned_encoder(images)
    recovered_features = to_base_space(aligned_features, permutation, scale)
    assert torch.allclose(recovered_features, base_features, atol=1e-5)


def test_matching_recovers_a_known_permutation():
    torch.manual_seed(0)
    # Smooth random maps with different statistics per channel
    candidate_features = torch.nn.functional.interpolate(torch.randn(4, 256, 8, 8), size=(32, 32), mode="bilinear")
    candidate_features = torch.relu(candidate_features + torch.linspace(-1.0, 1.0, 256).view(1, -1, 1, 1))
    true_permutation = torch.randperm(256)
    scale = torch.rand(256) + 0.5
    target_features = candidate_features[:, true_permutation] * scale.view(1, -1, 1, 1)
    spatial_permutation, matched_correlation = match_by_spatial_correlation(target_features, candidate_features)
    assert torch.equal(spatial_permutation, true_permutation)
    assert matched_correlation > 0.999
    target_signatures, target_mean = channel_signatures(target_features)
    candidate_signatures, candidate_mean = channel_signatures(candidate_features)
    signature_permutation = match_by_signatures(target_signatures, candidate_signatures)
    # The same maps rescaled have the same order and scale free statistics
    assert float((signature_permutation == true_permutation).float().mean()) > 0.9
