"""Extra: compare public encoders with the competition features using order free fingerprints.

This is the investigation behind the choice of the surrogate encoder (see the README). It is not needed to
build the submission. It prints the noise floor of the fingerprint distance, a ranking of all encoders that
produce 256 channels at stride 4, and a channel alignment test for the best ones.
"""

import argparse
import gc
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import timm  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from feature_inversion.alignment import align_channels  # noqa: E402
from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.data import list_feature_files, load_feature_batch, load_reference_batch, read_reference_split  # noqa: E402,E501
from feature_inversion.encoders import (NORMALIZATIONS, FeatureEncoder, build_backbone, build_base_encoder,  # noqa: E402
                                         encode_images)
from feature_inversion.fingerprints import compare_fingerprints, fingerprint  # noqa: E402

SAMPLE_COUNT = 64
BATCH_SIZE = 16
MAXIMUM_PARAMETERS = 120_000_000
SCAN_SECONDS = 1800
ALIGNMENT_TESTS = 3
TIMM_PREFIXES = ["resnet", "resnext", "wide_resnet", "seresnet", "seresnext", "ecaresnet", "resnest", "res2net",
                 "res2next", "skresnet", "skresnext", "ese_vovnet", "vovnet", "regnetx", "cspresnet", "dpn", "gernet",
                 "selecsls", "tresnet", "repvgg", "inception_resnet"]


class NormalizedBackbone(nn.Module):
    def __init__(self, backbone, mean, std):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, images):
        return self.backbone((images - self.input_mean) / self.input_std)


class TimmStride4(nn.Module):
    def __init__(self, model, position):
        super().__init__()
        self.model = model
        self.position = position

    def forward(self, images):
        return self.model(images)[self.position]


class HuggingFaceStage1(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(pixel_values=images, output_hidden_states=True).hidden_states[1]


def freeze(module, device):
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module.to(device).eval()


def build_timm(model_name, position, device):
    model = timm.create_model(model_name, pretrained=True, features_only=True)
    pretrained_cfg = getattr(model, "pretrained_cfg", None) or {}
    imagenet_mean, imagenet_std = NORMALIZATIONS["imagenet"]
    mean = pretrained_cfg.get("mean", imagenet_mean)
    std = pretrained_cfg.get("std", imagenet_std)
    return freeze(NormalizedBackbone(TimmStride4(model, position), mean, std), device)


def build_hugging_face(repository, device):
    from transformers import ResNetModel
    model = ResNetModel.from_pretrained(repository)
    imagenet_mean, imagenet_std = NORMALIZATIONS["imagenet"]
    return freeze(NormalizedBackbone(HuggingFaceStage1(model), imagenet_mean, imagenet_std), device)


def keras_features(model_name, images, device):
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    builders = {"ResNet50": tf.keras.applications.ResNet50, "ResNet101": tf.keras.applications.ResNet101,
                "ResNet152": tf.keras.applications.ResNet152}
    base_model = builders[model_name](include_top=False, weights="imagenet", input_shape=(256, 256, 3))
    stage1_model = tf.keras.Model(base_model.input, base_model.get_layer("conv2_block3_out").output)
    prepared = tf.keras.applications.resnet.preprocess_input(images.permute(0, 2, 3, 1).numpy() * 255.0)
    output = stage1_model.predict(prepared, batch_size=BATCH_SIZE, verbose=0)
    return torch.from_numpy(output).permute(0, 3, 1, 2).contiguous().to(device).half().float()


def find_stride4_position(architecture):
    probe = timm.create_model(architecture, pretrained=False, features_only=True)
    parameter_count = 0
    for parameter in probe.parameters():
        parameter_count += parameter.numel()
    channels = probe.feature_info.channels()
    reductions = probe.feature_info.reduction()
    del probe
    if parameter_count > MAXIMUM_PARAMETERS:
        return None
    for position in range(len(channels)):
        if channels[position] == 256 and reductions[position] == 4:
            return position
    return None


def record(results, label, kind, payload, features, target_print):
    candidate_print = fingerprint(features)
    total, zero_distance, variation_distance, eigen_distance = compare_fingerprints(candidate_print, target_print)
    results.append([total, label, kind, payload])
    print(f"{label:52s} total {total:.4f} | zero {zero_distance:.4f} | variation {variation_distance:.4f} "
          f"| eigen {eigen_distance:.4f} | zeros {candidate_print['global_zero']:.4f} "
          f"| negatives {candidate_print['global_negative']:.4f} | mean/std {candidate_print['mean_over_std']:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Fingerprint sweep over public encoders")
    parser.add_argument("--config", default="configs/default.yaml")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_paths = list_feature_files(config)
    shuffled_positions = list(range(len(feature_paths)))
    random.Random(config["seed"]).shuffle(shuffled_positions)
    first_paths = []
    second_paths = []
    for position in shuffled_positions[:SAMPLE_COUNT]:
        first_paths.append(feature_paths[position])
    for position in shuffled_positions[SAMPLE_COUNT:2 * SAMPLE_COUNT]:
        second_paths.append(feature_paths[position])
    statistic_targets = load_feature_batch(first_paths).to(device)
    target_print = fingerprint(statistic_targets)
    second_target_print = fingerprint(load_feature_batch(second_paths).to(device))
    test_targets = load_feature_batch(feature_paths[:int(config["alignment"]["test_sample_count"])]).to(device)

    training_paths, validation_paths = read_reference_split(config)
    reference_images = load_reference_batch(training_paths[:SAMPLE_COUNT])
    second_reference_images = load_reference_batch(training_paths[SAMPLE_COUNT:2 * SAMPLE_COUNT])

    print("Noise floor")
    print("  target vs other target samples   total", round(compare_fingerprints(second_target_print, target_print)[0], 4))
    noise_encoder = build_base_encoder("resnet50_v1_layer1", "imagenet", device)
    first_noise_print = fingerprint(encode_images(noise_encoder, reference_images, BATCH_SIZE, device).to(device))
    second_noise_print = fingerprint(encode_images(noise_encoder, second_reference_images, BATCH_SIZE, device).to(device))
    print("  resnet50 v1 vs itself on other images   total",
          round(compare_fingerprints(second_noise_print, first_noise_print)[0], 4))
    del noise_encoder
    torch.cuda.empty_cache()

    results = []
    print("")
    print("Control: ResNet50 stem + layer1 with random weights")
    control_encoder = FeatureEncoder(build_backbone("resnet50_v1_layer1", pretrained=False), "imagenet").to(device).eval()
    control_features = encode_images(control_encoder, reference_images, BATCH_SIZE, device).to(device)
    record(results, "control resnet50 random weights", "control", None, control_features, target_print)
    del control_features

    print("")
    print("Keras ResNet (original Microsoft weights, caffe preprocessing)")
    for keras_name in ["ResNet50", "ResNet101", "ResNet152"]:
        try:
            features = keras_features(keras_name, reference_images, device)
            record(results, "keras " + keras_name, "keras", keras_name, features, target_print)
        except Exception as error:
            print("Skipped keras", keras_name, "|", str(error)[:150])

    print("")
    print("Hugging Face ResNet")
    for repository in ["microsoft/resnet-50", "microsoft/resnet-101", "microsoft/resnet-152"]:
        try:
            encoder = build_hugging_face(repository, device)
            features = encode_images(encoder, reference_images, BATCH_SIZE, device).to(device)
            record(results, "hf " + repository, "hf", repository, features, target_print)
            del encoder
        except Exception as error:
            print("Skipped", repository, "|", str(error)[:150])
        torch.cuda.empty_cache()

    print("")
    print("timm models with a 256 channel output at stride 4")
    timm_names = []
    for model_name in timm.list_pretrained():
        architecture = model_name.split(".")[0]
        for prefix in TIMM_PREFIXES:
            if architecture.startswith(prefix):
                timm_names.append(model_name)
                break
    architecture_positions = {}
    scan_start = time.time()
    for model_name in timm_names:
        if time.time() - scan_start > SCAN_SECONDS:
            print("Time budget reached, stopping the timm scan")
            break
        architecture = model_name.split(".")[0]
        if architecture not in architecture_positions:
            try:
                architecture_positions[architecture] = find_stride4_position(architecture)
            except Exception:
                architecture_positions[architecture] = None
        position = architecture_positions[architecture]
        if position is None:
            continue
        try:
            encoder = build_timm(model_name, position, device)
            features = encode_images(encoder, reference_images, BATCH_SIZE, device).to(device)
            if tuple(features.shape[1:]) == (256, 64, 64):
                record(results, "timm " + model_name, "timm", [model_name, position], features, target_print)
            del encoder, features
        except Exception as error:
            print("Skipped", model_name, "|", str(error)[:150])
        gc.collect()
        torch.cuda.empty_cache()

    print("")
    print("Ranking (lower total is better)")
    results.sort()
    for result in results[:20]:
        print(f"{result[0]:.4f}  {result[1]}")

    print("")
    print("Channel alignment test on the best", ALIGNMENT_TESTS, "PyTorch candidates, then on the control")
    print("Control")
    align_channels(control_encoder, statistic_targets, test_targets, reference_images, config["alignment"], BATCH_SIZE)
    del control_encoder
    torch.cuda.empty_cache()
    tested_count = 0
    for result in results:
        if tested_count >= ALIGNMENT_TESTS:
            break
        if result[2] in ["keras", "control"]:
            continue
        print("Candidate:", result[1])
        if result[2] == "timm":
            encoder = build_timm(result[3][0], result[3][1], device)
        else:
            encoder = build_hugging_face(result[3], device)
        align_channels(encoder, statistic_targets, test_targets, reference_images, config["alignment"], BATCH_SIZE)
        del encoder
        torch.cuda.empty_cache()
        tested_count += 1


if __name__ == "__main__":
    main()
