"""Extra: long search for the hidden encoder, with controls that check the search itself.

Run it after the data is ready (notebook steps 1 to 3). Every result goes to outputs/encoder_search/results.json
as soon as it is computed, so a disconnection loses little.

Part 1, controls with encoders we know:
  A. The right encoder with its channels in order, inverted from gray. Shows how low the error gets.
  B. The right encoder with its channels shuffled and rescaled, then the full alignment. Shows whether the
     alignment recovers the channel order.
  C. Other weights of the same family (ResNet101 V1 and ResNet50 V2) aligned with ResNet50 V1. Shows what
     "close but not the same encoder" looks like, to compare with the competition numbers.
  D. With those aligned encoders, LPIPS of several inversion settings, to choose the final settings.
Part 2, fingerprint of every candidate encoder and preprocessing against the competition features.
Part 3, full channel alignment and inversion on the competition features for the best candidates.
"""

import argparse
import copy
import importlib
import os
import pickle
import random
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as functional  # noqa: E402
import torchvision  # noqa: E402
from torch import nn  # noqa: E402

from feature_inversion.alignment import align_channels  # noqa: E402
from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.data import list_feature_files, load_feature_batch, load_reference_batch, read_reference_split  # noqa: E402,E501
from feature_inversion.encoders import NORMALIZATIONS, AlignedEncoder, encode_images  # noqa: E402
from feature_inversion.fingerprints import compare_fingerprints, fingerprint  # noqa: E402
from feature_inversion.inversion import invert_features  # noqa: E402
from feature_inversion.metrics import build_lpips_network, lpips_distance  # noqa: E402
from feature_inversion.paths import output_directory  # noqa: E402
from feature_inversion.utils import ensure_directory, get_device, save_image_grid, save_json, set_seed  # noqa: E402

SAMPLE_COUNT = 64
TEST_COUNT = 32
BATCH_SIZE = 16
ALIGNED_CANDIDATE_COUNT = 6
IDENTITY_CORRELATION_THRESHOLD = 0.9
FINGERPRINT_HOURS = 4.0
TOTAL_HOURS = 7.5
CLEAR_MATCH_ERROR = 0.35
CACHE_DIRECTORY = os.path.expanduser("~/.cache/encoder_search")

IMAGENET_MEAN = NORMALIZATIONS["imagenet"][0]
IMAGENET_STD = NORMALIZATIONS["imagenet"][1]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
DETECTRON_MEAN_BGR = [103.530, 116.280, 123.675]
DETECTRON_STD_MSRA = [1.0, 1.0, 1.0]
DETECTRON_STD_FAIR = [57.375, 57.120, 58.395]

DETECTRON_URL = "https://dl.fbaipublicfiles.com/detectron2/"
ROBUST_URL = "https://robustnessws4285631339.blob.core.windows.net/public-models/robust_imagenet/"

SETTINGS_TO_SCORE = [(100, 0.0), (300, 0.0), (300, 0.01), (300, 0.05), (1000, 0.01)]

START_TIME = time.time()


def elapsed_hours():
    return (time.time() - START_TIME) / 3600


def short_error(error):
    return type(error).__name__ + ": " + str(error)[:200]


def download(url):
    ensure_directory(CACHE_DIRECTORY)
    file_name = re.sub(r"[^A-Za-z0-9._-]", "_", url.split("//", 1)[1])
    path = os.path.join(CACHE_DIRECTORY, file_name)
    if not os.path.exists(path):
        print("  downloading", url)
        torch.hub.download_url_to_file(url, path, progress=False)
    return path


def freeze(module, device):
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module.to(device).eval()


class Preprocess(nn.Module):
    # Images in [0, 1] RGB, turned into what a backbone expects
    def __init__(self, mean, std, channel_order="rgb", value_scale=1.0, resize_to=None):
        super().__init__()
        self.channel_order = channel_order
        self.value_scale = value_scale
        self.resize_to = resize_to
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, images):
        if self.resize_to is not None:
            images = functional.interpolate(images, size=(self.resize_to, self.resize_to), mode="bilinear",
                                            align_corners=False)
        if self.channel_order == "bgr":
            images = images.flip(1)
        return (images * self.value_scale - self.mean) / self.std


class CandidateEncoder(nn.Module):
    def __init__(self, preprocess, backbone, output_relu=False):
        super().__init__()
        self.preprocess = preprocess
        self.backbone = backbone
        self.output_relu = output_relu

    def forward(self, images):
        features = self.backbone(self.preprocess(images))
        if isinstance(features, (list, tuple)):
            features = features[-1]
        if features.shape[1] != 256 and features.shape[-1] == 256:
            features = features.permute(0, 3, 1, 2)
        if self.output_relu:
            features = functional.relu(features)
        return features


class BatchStatisticsNorm(nn.Module):
    # BatchNorm that always uses the statistics of the current batch, like a model left in train mode
    def __init__(self, batch_norm):
        super().__init__()
        self.register_buffer("weight", batch_norm.weight.detach().clone())
        self.register_buffer("bias", batch_norm.bias.detach().clone())
        self.epsilon = batch_norm.eps

    def forward(self, features):
        return functional.batch_norm(features, None, None, self.weight, self.bias, training=True, eps=self.epsilon)


def with_batch_statistics(backbone):
    copied_backbone = copy.deepcopy(backbone)
    for module in list(copied_backbone.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, child_name, BatchStatisticsNorm(child))
    return copied_backbone


def torchvision_resnet_stage1(model_name, weights):
    model = torchvision.models.get_model(model_name, weights=weights)
    return nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1)


def torchvision_resnet_layer3(model_name, weights):
    model = torchvision.models.get_model(model_name, weights=weights)
    return nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1, model.layer2, model.layer3)


def torchvision_densenet_transition1(model_name):
    # Output of the ReLU inside the first transition: 256 channels at stride 4, never negative
    features = torchvision.models.get_model(model_name, weights="IMAGENET1K_V1").features
    return nn.Sequential(features.conv0, features.norm0, features.relu0, features.pool0, features.denseblock1,
                         features.transition1.norm, nn.ReLU(inplace=False))


def torchvision_vgg_prefix(model_name, layer_count):
    model = torchvision.models.get_model(model_name, weights="IMAGENET1K_V1")
    layers = []
    for position in range(layer_count):
        layer = model.features[position]
        if isinstance(layer, nn.ReLU):
            layer = nn.ReLU(inplace=False)
        layers.append(layer)
    return nn.Sequential(*layers)


def convert_caffe2_name(name):
    # Same renaming rules as detectron2/checkpoint/c2_model_loading.py
    name = {"pred_b": "linear_b", "pred_w": "linear_w"}.get(name, name)
    name = name.replace("_", ".")
    name = re.sub(r"\.b$", ".bias", name)
    name = re.sub(r"\.w$", ".weight", name)
    name = re.sub(r"bn\.s$", "norm.weight", name)
    name = re.sub(r"bn\.bias$", "norm.bias", name)
    name = re.sub(r"bn\.rm", "norm.running_mean", name)
    name = re.sub(r"bn\.running.mean$", "norm.running_mean", name)
    name = re.sub(r"bn\.riv$", "norm.running_var", name)
    name = re.sub(r"bn\.running.var$", "norm.running_var", name)
    name = re.sub(r"bn\.gamma$", "norm.weight", name)
    name = re.sub(r"bn\.beta$", "norm.bias", name)
    name = re.sub(r"^res\.conv1\.norm\.", "conv1.norm.", name)
    name = re.sub(r"^conv1\.", "stem.conv1.", name)
    name = name.replace(".branch1.", ".shortcut.")
    name = name.replace(".branch2a.", ".conv1.")
    name = name.replace(".branch2b.", ".conv2.")
    name = name.replace(".branch2c.", ".conv3.")
    return name


def load_detectron_weights(url):
    with open(download(url), "rb") as weight_file:
        data = pickle.load(weight_file, encoding="latin1")
    if "model" in data:
        data = data["model"]
    elif "blobs" in data:
        data = data["blobs"]
    weights = {}
    for name, value in data.items():
        if not hasattr(value, "shape"):
            continue
        tensor = torch.from_numpy(np.ascontiguousarray(value)).float()
        if name.startswith("backbone.bottom_up."):
            weights[name[len("backbone.bottom_up."):]] = tensor
        elif "." not in name:
            weights[convert_caffe2_name(name)] = tensor
    return weights


class DetectronStage1(nn.Module):
    # Detectron2 ResNet stem + res2 (three bottleneck blocks), with FrozenBN folded into a scale and a shift
    def __init__(self, weights):
        super().__init__()
        self.layer_names = ["stem.conv1", "res2.0.shortcut"]
        for block in range(3):
            for convolution in ["conv1", "conv2", "conv3"]:
                self.layer_names.append("res2." + str(block) + "." + convolution)
        missing_names = []
        for layer_name in self.layer_names:
            for suffix in [".weight", ".norm.weight", ".norm.bias"]:
                if layer_name + suffix not in weights:
                    missing_names.append(layer_name + suffix)
        if len(missing_names) > 0:
            raise ValueError("missing " + str(missing_names[:3]) + " | example names " + str(sorted(weights)[:6]))
        for layer_name in self.layer_names:
            buffer_name = layer_name.replace(".", "_")
            weight = weights[layer_name + ".norm.weight"]
            bias = weights[layer_name + ".norm.bias"]
            if layer_name + ".norm.running_var" in weights:
                scale = weight / torch.sqrt(weights[layer_name + ".norm.running_var"] + 1e-5)
                shift = bias - weights[layer_name + ".norm.running_mean"] * scale
            else:
                scale = weight
                shift = bias
            self.register_buffer(buffer_name + "_weight", weights[layer_name + ".weight"])
            self.register_buffer(buffer_name + "_scale", scale.view(1, -1, 1, 1))
            self.register_buffer(buffer_name + "_shift", shift.view(1, -1, 1, 1))
        self.middle_groups = weights["res2.0.conv1.weight"].shape[0] // weights["res2.0.conv2.weight"].shape[1]

    def convolve(self, features, layer_name, stride=1, padding=0, groups=1):
        buffer_name = layer_name.replace(".", "_")
        features = functional.conv2d(features, getattr(self, buffer_name + "_weight"), stride=stride, padding=padding,
                                     groups=groups)
        return features * getattr(self, buffer_name + "_scale") + getattr(self, buffer_name + "_shift")

    def forward(self, images):
        features = functional.relu(self.convolve(images, "stem.conv1", stride=2, padding=3))
        features = functional.max_pool2d(features, kernel_size=3, stride=2, padding=1)
        for block in range(3):
            prefix = "res2." + str(block) + "."
            if block == 0:
                shortcut = self.convolve(features, "res2.0.shortcut")
            else:
                shortcut = features
            block_features = functional.relu(self.convolve(features, prefix + "conv1"))
            block_features = functional.relu(self.convolve(block_features, prefix + "conv2", padding=1,
                                                           groups=self.middle_groups))
            block_features = self.convolve(block_features, prefix + "conv3")
            features = functional.relu(block_features + shortcut)
        return features


def detectron_stage1(url):
    return DetectronStage1(load_detectron_weights(url))


def resnet50_checkpoint_stage1(url):
    # Loads a ResNet50 checkpoint saved with any common prefix and checks that the first stage really loaded
    checkpoint = torch.load(download(url), map_location="cpu", weights_only=False)
    for key in ["state_dict", "model"]:
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get(key), dict):
            checkpoint = checkpoint[key]
    model = torchvision.models.resnet50(weights=None)
    expected_names = set(model.state_dict().keys())
    best_state = {}
    for prefix in ["module.encoder_q.", "module.base_encoder.", "module.model.", "module.", "model.", "encoder.",
                   "backbone.", ""]:
        state = {}
        for name, value in checkpoint.items():
            if name.startswith(prefix) and name[len(prefix):] in expected_names:
                state[name[len(prefix):]] = value
        if len(state) > len(best_state):
            best_state = state
    needed_names = []
    for name in expected_names:
        if name.split(".")[0] in ["conv1", "bn1", "layer1"] and not name.endswith("num_batches_tracked"):
            needed_names.append(name)
    missing_names = []
    for name in needed_names:
        if name not in best_state:
            missing_names.append(name)
    if len(missing_names) > 0:
        raise ValueError("first stage not found in the checkpoint, missing " + str(sorted(missing_names)[:3]))
    model.load_state_dict(best_state, strict=False)
    return nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1)


class ClipStage1(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, images):
        return self.visual.layer1(self.visual.stem(images))


def clip_stage1(model_name):
    try:
        import open_clip
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"], check=True)
        importlib.invalidate_caches()
        import open_clip
    model = open_clip.create_model(model_name, pretrained="openai")
    return ClipStage1(model.visual.float())


def timm_stage(model_name, out_index, **keyword_arguments):
    import timm
    return timm.create_model(model_name, pretrained=True, features_only=True, out_indices=(out_index,),
                             **keyword_arguments)


def preprocess_settings(mean, std, channel_order="rgb", value_scale=1.0, resize_to=None):
    return {"mean": mean, "std": std, "channel_order": channel_order, "value_scale": value_scale,
            "resize_to": resize_to}


def variant(name, preprocess, output_relu=False, batch_statistics=False):
    return {"variant": name, "preprocess": preprocess, "output_relu": output_relu, "batch_statistics": batch_statistics}


TORCHVISION_VARIANTS = [
    variant("standard", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD)),
    variant("bgr", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD, channel_order="bgr")),
    variant("no_normalization", preprocess_settings([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
    variant("range_0_255", preprocess_settings([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], value_scale=255.0)),
    variant("batch_statistics", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD), batch_statistics=True),
]


def detectron_variants(detectron_std):
    return [
        variant("native_bgr_0_255", preprocess_settings(DETECTRON_MEAN_BGR, detectron_std, channel_order="bgr",
                                                        value_scale=255.0)),
        variant("rgb_given_as_bgr", preprocess_settings(DETECTRON_MEAN_BGR, detectron_std, value_scale=255.0)),
        variant("torchvision_style", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD)),
    ]


STANDARD_ONLY = [variant("standard", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD))]
AT_512 = [variant("standard_at_512", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD, resize_to=512))]
AT_512_WITH_RELU = [variant("standard_at_512_relu", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD, resize_to=512),
                            output_relu=True)]
AT_1024 = [variant("standard_at_1024", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD, resize_to=1024))]
CLIP_VARIANTS = [
    variant("standard", preprocess_settings(CLIP_MEAN, CLIP_STD)),
    variant("imagenet_normalization", preprocess_settings(IMAGENET_MEAN, IMAGENET_STD)),
]


def build_backbone_list():
    # In order of priority: if time runs out, the last ones are skipped
    backbone_list = []
    detectron_models = [
        ("detectron2_faster_rcnn_x101_fpn_coco", "COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x/139173657/model_final_68b088.pkl",
         DETECTRON_STD_FAIR),
        ("detectron2_mask_rcnn_x101_fpn_coco",
         "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x/139653917/model_final_2d9806.pkl", DETECTRON_STD_FAIR),
        ("detectron2_x101_32x8d_imagenet", "ImageNetPretrained/FAIR/X-101-32x8d.pkl", DETECTRON_STD_FAIR),
        ("detectron2_faster_rcnn_r50_fpn_coco", "COCO-Detection/faster_rcnn_R_50_FPN_3x/137849458/model_final_280758.pkl",
         DETECTRON_STD_MSRA),
        ("detectron2_mask_rcnn_r50_fpn_coco", "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl",
         DETECTRON_STD_MSRA),
        ("detectron2_faster_rcnn_r101_fpn_coco", "COCO-Detection/faster_rcnn_R_101_FPN_3x/137851257/model_final_f6e8b1.pkl",
         DETECTRON_STD_MSRA),
        ("detectron2_r50_imagenet", "ImageNetPretrained/MSRA/R-50.pkl", DETECTRON_STD_MSRA),
        ("detectron2_r101_imagenet", "ImageNetPretrained/MSRA/R-101.pkl", DETECTRON_STD_MSRA),
    ]
    for name, path, detectron_std in detectron_models:
        backbone_list.append({"name": name, "build": (lambda url=DETECTRON_URL + path: detectron_stage1(url)),
                      "variants": detectron_variants(detectron_std)})

    torchvision_models = [
        ("resnet50", "IMAGENET1K_V1"), ("resnet50", "IMAGENET1K_V2"),
        ("resnext101_32x8d", "IMAGENET1K_V1"), ("resnext101_32x8d", "IMAGENET1K_V2"),
        ("resnext101_64x4d", "IMAGENET1K_V1"),
        ("resnet101", "IMAGENET1K_V1"), ("resnet101", "IMAGENET1K_V2"),
        ("resnet152", "IMAGENET1K_V1"), ("resnet152", "IMAGENET1K_V2"),
        ("resnext50_32x4d", "IMAGENET1K_V1"), ("resnext50_32x4d", "IMAGENET1K_V2"),
        ("wide_resnet50_2", "IMAGENET1K_V1"), ("wide_resnet50_2", "IMAGENET1K_V2"),
        ("wide_resnet101_2", "IMAGENET1K_V1"), ("wide_resnet101_2", "IMAGENET1K_V2"),
    ]
    for model_name, weights in torchvision_models:
        backbone_list.append({"name": "torchvision_" + model_name + "_" + weights.lower(),
                      "build": (lambda model_name=model_name, weights=weights:
                                torchvision_resnet_stage1(model_name, weights)),
                      "variants": TORCHVISION_VARIANTS})

    for model_name in ["RN50", "RN101"]:
        backbone_list.append({"name": "clip_" + model_name.lower(), "build": (lambda model_name=model_name: clip_stage1(model_name)),
                      "variants": CLIP_VARIANTS})

    checkpoints = [
        ("ssl_dino_resnet50", "https://dl.fbaipublicfiles.com/dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth"),
        ("ssl_swav_resnet50", "https://dl.fbaipublicfiles.com/deepcluster/swav_800ep_pretrain.pth.tar"),
        ("ssl_barlow_twins_resnet50",
         "https://dl.fbaipublicfiles.com/barlowtwins/ep1000_bs2048_lrw0.2_lrb0.0048_lambd0.0051/resnet50.pth"),
        ("ssl_vicreg_resnet50", "https://dl.fbaipublicfiles.com/vicreg/resnet50.pth"),
        ("ssl_moco_v2_resnet50",
         "https://dl.fbaipublicfiles.com/moco/moco_checkpoints/moco_v2_800ep/moco_v2_800ep_pretrain.pth.tar"),
        ("ssl_moco_v3_resnet50", "https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar"),
        ("robust_resnet50_l2_eps3", ROBUST_URL + "resnet50_l2_eps3.ckpt"),
        ("robust_resnet50_linf_eps4", ROBUST_URL + "resnet50_linf_eps4.0.ckpt"),
    ]
    for name, url in checkpoints:
        backbone_list.append({"name": name, "build": (lambda url=url: resnet50_checkpoint_stage1(url)),
                      "variants": STANDARD_ONLY})

    for model_name in ["densenet121", "densenet169", "densenet201"]:
        backbone_list.append({"name": "torchvision_" + model_name + "_transition1",
                      "build": (lambda model_name=model_name: torchvision_densenet_transition1(model_name)),
                      "variants": TORCHVISION_VARIANTS[:2]})
    for model_name, layer_count in [("vgg16", 17), ("vgg19", 19), ("vgg16_bn", 24)]:
        backbone_list.append({"name": "torchvision_" + model_name + "_pool3",
                      "build": (lambda model_name=model_name, layer_count=layer_count:
                                torchvision_vgg_prefix(model_name, layer_count)),
                      "variants": AT_512})
    for model_name in ["resnet18", "resnet34"]:
        backbone_list.append({"name": "torchvision_" + model_name + "_layer3",
                      "build": (lambda model_name=model_name: torchvision_resnet_layer3(model_name, "IMAGENET1K_V1")),
                      "variants": AT_1024})
    for model_name in ["convnext_base.fb_in1k", "convnext_base.fb_in22k_ft_in1k"]:
        backbone_list.append({"name": "timm_" + model_name + "_stage1",
                      "build": (lambda model_name=model_name: timm_stage(model_name, 1)),
                      "variants": AT_512_WITH_RELU})
    backbone_list.append({"name": "timm_swin_base_window8_512_stage1",
                  "build": (lambda: timm_stage("swin_base_patch4_window12_384.ms_in22k_ft_in1k", 1, img_size=512,
                                               window_size=8)),
                  "variants": AT_512_WITH_RELU})
    return backbone_list


def make_candidate(backbone, variant_settings, device):
    if variant_settings["batch_statistics"]:
        backbone = with_batch_statistics(backbone)
    preprocess = Preprocess(**variant_settings["preprocess"])
    return freeze(CandidateEncoder(preprocess, backbone, variant_settings["output_relu"]), device)


def pearson_correlation(first_values, second_values):
    first_values = first_values.float() - first_values.float().mean()
    second_values = second_values.float() - second_values.float().mean()
    denominator = (first_values.norm() * second_values.norm()).clamp_min(1e-12)
    return float((first_values * second_values).sum() / denominator)


def describe_features(features, target_print, target_channel_mean, target_channel_zero):
    candidate_print = fingerprint(features)
    total, zero_distance, variation_distance, eigen_distance = compare_fingerprints(candidate_print, target_print)
    channel_mean = features.float().mean(dim=(0, 2, 3))
    channel_zero = (features == 0).float().mean(dim=(0, 2, 3))
    return {
        "fingerprint": round(total, 4),
        "zero_distance": round(zero_distance, 4),
        "variation_distance": round(variation_distance, 4),
        "eigen_distance": round(eigen_distance, 4),
        "zero_fraction": round(candidate_print["global_zero"], 4),
        "negative_fraction": round(candidate_print["global_negative"], 4),
        "mean_over_std": round(candidate_print["mean_over_std"], 4),
        "same_order_mean_correlation": round(pearson_correlation(channel_mean, target_channel_mean), 4),
        "same_order_zero_correlation": round(pearson_correlation(channel_zero, target_channel_zero), 4),
    }


def mean_lpips(lpips_network, images, references):
    return round(float(lpips_distance(lpips_network, images, references).mean()), 4)


def run_controls(config, images, lpips_network, device, results, results_path):
    settings = config["alignment"]
    inversion_settings = {"steps": int(settings["steps"]), "learning_rate": float(settings["learning_rate"]),
                          "final_learning_rate_ratio": 0.05, "total_variation_weight": 0.0}
    surrogate = make_candidate(torchvision_resnet_stage1("resnet50", "IMAGENET1K_V1"), STANDARD_ONLY[0], device)
    test_images = images["control_test"].to(device)
    controls = {}

    gray_lpips = mean_lpips(lpips_network, torch.full_like(test_images, 0.5), test_images)
    controls["gray_image_baseline"] = {"relative_error": None, "lpips_alex": gray_lpips}
    print("LPIPS alex of a plain gray image (worst case reference):", gray_lpips)

    print("")
    print("Control A: right encoder, channels in order, inverted from gray")
    known_targets = encode_images(surrogate, images["control_test"], BATCH_SIZE, device).to(device)
    for steps in [int(settings["steps"]), 1000]:
        long_settings = dict(inversion_settings)
        long_settings["steps"] = steps
        gray_images = torch.full_like(test_images, 0.5)
        final_images, final_errors = invert_features(surrogate, known_targets, gray_images, long_settings, use_amp=False)
        entry = {"steps": steps, "relative_error": round(float(final_errors.mean()), 4),
                 "lpips_alex": mean_lpips(lpips_network, final_images, test_images)}
        controls["A_right_encoder_" + str(steps) + "_steps"] = entry
        print("  steps", steps, "| relative error", entry["relative_error"], "| LPIPS alex", entry["lpips_alex"])
    save_image_grid([test_images[:8].cpu(), final_images[:8].cpu()],
                    os.path.join(os.path.dirname(results_path), "control_A_right_encoder.png"))
    results["controls"] = controls
    save_json(results, results_path)

    print("")
    print("Control B: right encoder, channels shuffled and rescaled, full alignment")
    generator = torch.Generator().manual_seed(int(config["seed"]))
    true_permutation = torch.randperm(256, generator=generator).to(device)
    true_scale = (0.5 + 1.5 * torch.rand(256, generator=generator)).to(device).view(1, -1, 1, 1)
    statistic_targets = encode_images(surrogate, images["control_statistic"], BATCH_SIZE, device).to(device)
    statistic_targets = statistic_targets[:, true_permutation] * true_scale
    shuffled_test_targets = known_targets[:, true_permutation] * true_scale
    reference_features = encode_images(surrogate, images["reference"], BATCH_SIZE, device).to(device)
    distance = compare_fingerprints(fingerprint(reference_features), fingerprint(statistic_targets))[0]
    permutation, scale, history, final_images = align_channels(surrogate, statistic_targets, shuffled_test_targets,
                                                               images["reference"], settings, BATCH_SIZE)
    entry = {"fingerprint": round(distance, 4),
             "order_recovered": round(float((permutation == true_permutation).float().mean()), 4),
             "history": history, "lpips_alex": mean_lpips(lpips_network, final_images, test_images)}
    controls["B_right_encoder_shuffled"] = entry
    print("  fingerprint", entry["fingerprint"], "| channel order recovered", entry["order_recovered"],
          "| final error", history[-1]["relative_error"], "| LPIPS alex", entry["lpips_alex"])
    results["controls"] = controls
    save_json(results, results_path)

    for proxy_name, model_name, weights in [("resnet101_v1", "resnet101", "IMAGENET1K_V1"),
                                            ("resnet50_v2", "resnet50", "IMAGENET1K_V2")]:
        print("")
        print("Control C: hidden encoder", proxy_name, "| surrogate resnet50_v1")
        proxy = make_candidate(torchvision_resnet_stage1(model_name, weights), STANDARD_ONLY[0], device)
        statistic_targets = encode_images(proxy, images["control_statistic"], BATCH_SIZE, device).to(device)
        proxy_test_targets = encode_images(proxy, images["control_test"], BATCH_SIZE, device).to(device)
        distance = compare_fingerprints(fingerprint(reference_features), fingerprint(statistic_targets))[0]
        permutation, scale, history, final_images = align_channels(surrogate, statistic_targets, proxy_test_targets,
                                                                   images["reference"], settings, BATCH_SIZE)
        entry = {"fingerprint": round(distance, 4), "history": history,
                 "lpips_alex": mean_lpips(lpips_network, final_images, test_images)}
        controls["C_hidden_" + proxy_name] = entry
        print("  fingerprint", entry["fingerprint"], "| final error", history[-1]["relative_error"],
              "| LPIPS alex", entry["lpips_alex"])
        print("Control D: inversion settings with the surrogate aligned to", proxy_name)
        aligned_surrogate = AlignedEncoder(surrogate, permutation, scale).to(device).eval()
        for steps, total_variation_weight in SETTINGS_TO_SCORE:
            setting = {"steps": steps, "learning_rate": float(settings["learning_rate"]),
                       "final_learning_rate_ratio": 0.05, "total_variation_weight": total_variation_weight}
            gray_images = torch.full_like(test_images, 0.5)
            final_images, final_errors = invert_features(aligned_surrogate, proxy_test_targets, gray_images, setting,
                                                         use_amp=False)
            setting_name = "D_" + proxy_name + "_steps_" + str(steps) + "_tv_" + str(total_variation_weight)
            controls[setting_name] = {"relative_error": round(float(final_errors.mean()), 4),
                                      "lpips_alex": mean_lpips(lpips_network, final_images, test_images)}
            print("  steps", steps, "| total variation", total_variation_weight, "| relative error",
                  controls[setting_name]["relative_error"], "| LPIPS alex", controls[setting_name]["lpips_alex"])
            save_json(results, results_path)
        del aligned_surrogate
        results["controls"] = controls
        save_json(results, results_path)
        del proxy
        torch.cuda.empty_cache()
    del surrogate
    torch.cuda.empty_cache()


def run_fingerprints(backbone_list, images, targets, device, results, results_path):
    print("")
    print("Fingerprint of every candidate against the competition features")
    print("Noise floor:", results["noise_floor"])
    reference_images = images["reference"]
    candidates = []
    for backbone_position, backbone_entry in enumerate(backbone_list):
        if elapsed_hours() > FINGERPRINT_HOURS:
            print("Time budget for fingerprints reached, the remaining candidates are skipped")
            break
        try:
            backbone = freeze(backbone_entry["build"](), device)
        except Exception as error:
            print("Skipped", backbone_entry["name"], "|", short_error(error))
            results["skipped"].append({"name": backbone_entry["name"], "error": short_error(error)})
            save_json(results, results_path)
            continue
        for variant_position, variant_settings in enumerate(backbone_entry["variants"]):
            name = backbone_entry["name"] + " | " + variant_settings["variant"]
            try:
                candidate = make_candidate(backbone, variant_settings, device)
                features = encode_images(candidate, reference_images, BATCH_SIZE, device).to(device)
                if tuple(features.shape[1:]) != (256, 64, 64):
                    print("Skipped", name, "| output shape", tuple(features.shape[1:]))
                    continue
                entry = describe_features(features, targets["print"], targets["channel_mean"], targets["channel_zero"])
                entry["name"] = name
                entry["backbone_position"] = backbone_position
                entry["variant_position"] = variant_position
                candidates.append(entry)
                print(f"{name:62s} fingerprint {entry['fingerprint']:.4f} | zeros {entry['zero_fraction']:.4f} "
                      f"| negatives {entry['negative_fraction']:.4f} | mean/std {entry['mean_over_std']:.3f} "
                      f"| same order mean correlation {entry['same_order_mean_correlation']:.3f}")
                del candidate, features
            except Exception as error:
                print("Skipped", name, "|", short_error(error))
                results["skipped"].append({"name": name, "error": short_error(error)})
            torch.cuda.empty_cache()
        del backbone
        torch.cuda.empty_cache()
        results["candidates"] = sorted(candidates, key=lambda entry: entry["fingerprint"])
        save_json(results, results_path)
    return results["candidates"]


def choose_candidates_to_align(candidates):
    chosen = candidates[:ALIGNED_CANDIDATE_COUNT]
    for entry in candidates:
        if entry["same_order_mean_correlation"] > IDENTITY_CORRELATION_THRESHOLD and entry not in chosen:
            chosen.append(entry)
    return chosen


def run_alignments(config, backbone_list, chosen, images, targets, device, results, results_path):
    print("")
    print("Channel alignment and inversion on the competition features for the best candidates")
    search_directory = os.path.dirname(results_path)
    for entry in chosen:
        if elapsed_hours() > TOTAL_HOURS:
            print("Time budget reached, the remaining alignments are skipped")
            break
        print("Candidate:", entry["name"], "| fingerprint", entry["fingerprint"])
        backbone_entry = backbone_list[entry["backbone_position"]]
        try:
            candidate = make_candidate(freeze(backbone_entry["build"](), device), backbone_entry["variants"][entry["variant_position"]],
                                       device)
        except Exception as error:
            print("Skipped |", short_error(error))
            continue
        for test_count in [TEST_COUNT, 8]:
            try:
                permutation, scale, history, final_images = align_channels(
                    candidate, targets["statistic"], targets["test"][:test_count], images["reference"],
                    config["alignment"], BATCH_SIZE)
                aligned_entry = {"name": entry["name"], "fingerprint": entry["fingerprint"], "test_count": test_count,
                                 "history": history, "final_error": history[-1]["relative_error"]}
                results["aligned"].append(aligned_entry)
                save_json(results, results_path)
                preview_name = "aligned_" + re.sub(r"[^A-Za-z0-9]+", "_", entry["name"]).strip("_") + ".png"
                save_image_grid([final_images[:8].cpu()], os.path.join(search_directory, preview_name))
                print("  final relative error", aligned_entry["final_error"])
                break
            except torch.cuda.OutOfMemoryError:
                print("  out of GPU memory with", test_count, "samples, trying fewer")
                torch.cuda.empty_cache()
            except Exception as error:
                print("  failed |", short_error(error))
                break
        del candidate
        torch.cuda.empty_cache()


def print_summary(results):
    print("")
    print("Summary")
    print("Noise floor of the fingerprint:", results["noise_floor"])
    controls = results.get("controls", {})
    for name, entry in controls.items():
        if not isinstance(entry, dict):
            print(name, "|", entry)
        elif "history" in entry:
            print(name, "| fingerprint", entry["fingerprint"], "| final error", entry["history"][-1]["relative_error"],
                  "| order recovered", entry.get("order_recovered"), "| LPIPS alex", entry["lpips_alex"])
        else:
            print(name, "| relative error", entry["relative_error"], "| LPIPS alex", entry["lpips_alex"])
    print("Best fingerprints on the competition features:")
    for entry in results["candidates"][:12]:
        print("  ", entry["fingerprint"], "|", entry["name"], "| zeros", entry["zero_fraction"],
              "| same order mean correlation", entry["same_order_mean_correlation"])
    print("Alignment on the competition features:")
    for entry in sorted(results["aligned"], key=lambda aligned_entry: aligned_entry["final_error"]):
        print("  ", entry["final_error"], "|", entry["name"], "| fingerprint", entry["fingerprint"])

    control_error = controls.get("A_right_encoder_300_steps", {}).get("relative_error")
    order_recovered = controls.get("B_right_encoder_shuffled", {}).get("order_recovered")
    best_error = None
    best_name = None
    for entry in results["aligned"]:
        if best_error is None or entry["final_error"] < best_error:
            best_error = entry["final_error"]
            best_name = entry["name"]
    if control_error is None or control_error >= CLEAR_MATCH_ERROR or (order_recovered or 0) < 0.8:
        verdict = "The controls did not pass, so this search cannot decide anything yet."
    elif best_error is not None and best_error < CLEAR_MATCH_ERROR:
        verdict = "Possible match: " + best_name + " with relative error " + str(best_error) + "."
    else:
        verdict = "No candidate matches. Best competition error " + str(best_error) + " stays far above the controls."
    results["verdict"] = verdict
    print("Verdict:", verdict)


def main():
    parser = argparse.ArgumentParser(description="Long search for the hidden encoder, with controls")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--skip-controls", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    set_seed(config["seed"])
    device = get_device(config["device"])
    search_directory = ensure_directory(os.path.join(output_directory(config), "encoder_search"))
    results_path = os.path.join(search_directory, "results.json")
    results = {"noise_floor": {}, "controls": {}, "candidates": [], "aligned": [], "skipped": []}

    feature_paths = list_feature_files(config)
    shuffled_positions = list(range(len(feature_paths)))
    random.Random(config["seed"]).shuffle(shuffled_positions)
    statistic_paths = []
    other_paths = []
    for position in shuffled_positions[:SAMPLE_COUNT]:
        statistic_paths.append(feature_paths[position])
    for position in shuffled_positions[SAMPLE_COUNT:2 * SAMPLE_COUNT]:
        other_paths.append(feature_paths[position])
    statistic_targets = load_feature_batch(statistic_paths).to(device)
    target_print = fingerprint(statistic_targets)
    targets = {
        "statistic": statistic_targets,
        "test": load_feature_batch(feature_paths[:TEST_COUNT]).to(device),
        "print": target_print,
        "channel_mean": statistic_targets.mean(dim=(0, 2, 3)),
        "channel_zero": (statistic_targets == 0).float().mean(dim=(0, 2, 3)),
    }
    training_paths, validation_paths = read_reference_split(config)
    images = {
        "reference": load_reference_batch(training_paths[:SAMPLE_COUNT]),
        "control_statistic": load_reference_batch(training_paths[SAMPLE_COUNT:2 * SAMPLE_COUNT]),
        "control_test": load_reference_batch(training_paths[2 * SAMPLE_COUNT:2 * SAMPLE_COUNT + TEST_COUNT]),
    }

    other_print = fingerprint(load_feature_batch(other_paths).to(device))
    noise_encoder = make_candidate(torchvision_resnet_stage1("resnet50", "IMAGENET1K_V1"), STANDARD_ONLY[0], device)
    first_print = fingerprint(encode_images(noise_encoder, images["reference"], BATCH_SIZE, device).to(device))
    second_print = fingerprint(encode_images(noise_encoder, images["control_statistic"], BATCH_SIZE, device).to(device))
    results["noise_floor"] = {
        "competition_vs_other_competition_samples": round(compare_fingerprints(other_print, target_print)[0], 4),
        "resnet50_v1_vs_itself_on_other_images": round(compare_fingerprints(second_print, first_print)[0], 4),
    }
    del noise_encoder
    save_json(results, results_path)

    lpips_network = build_lpips_network("alex", device)
    if not arguments.skip_controls:
        try:
            run_controls(config, images, lpips_network, device, results, results_path)
        except Exception as error:
            print("Controls failed |", short_error(error))
            results["controls"]["error"] = short_error(error)
    backbone_list = build_backbone_list()
    candidates = run_fingerprints(backbone_list, images, targets, device, results, results_path)
    run_alignments(config, backbone_list, choose_candidates_to_align(candidates), images, targets, device, results,
                   results_path)
    print_summary(results)
    save_json(results, results_path)
    print("Results saved to", results_path)
    print("Total time:", round(elapsed_hours(), 2), "hours")


if __name__ == "__main__":
    main()
