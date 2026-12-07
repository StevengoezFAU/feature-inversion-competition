"""Candidate encoders that map a 256x256 RGB image to a (256, 64, 64) feature map."""

import os

import torch
import torchvision
from torch import nn

from feature_inversion.data import FEATURE_SHAPE, round_to_float16
from feature_inversion.paths import selected_encoder_path
from feature_inversion.utils import load_json

NORMALIZATIONS = {
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "zero_one": ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
    "minus_one_one": ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
}


def resnet_candidate(model_name, weights):
    return {"family": "torchvision_resnet", "model_name": model_name, "weights": weights,
            "normalization": "imagenet", "amp_safe": True}


def vgg_candidate(model_name, layer_count):
    # layer_count = how many modules of model.features to keep
    return {"family": "torchvision_vgg", "model_name": model_name, "weights": "IMAGENET1K_V1",
            "layer_count": layer_count, "normalization": "imagenet", "amp_safe": True}


CANDIDATES = {
    # ResNet stem + layer1: 256 channels at stride 4
    "resnet50_v1_layer1": resnet_candidate("resnet50", "IMAGENET1K_V1"),
    "resnet50_v2_layer1": resnet_candidate("resnet50", "IMAGENET1K_V2"),
    "resnet101_v1_layer1": resnet_candidate("resnet101", "IMAGENET1K_V1"),
    "resnet101_v2_layer1": resnet_candidate("resnet101", "IMAGENET1K_V2"),
    "resnet152_v1_layer1": resnet_candidate("resnet152", "IMAGENET1K_V1"),
    "resnet152_v2_layer1": resnet_candidate("resnet152", "IMAGENET1K_V2"),
    "wide_resnet50_2_v1_layer1": resnet_candidate("wide_resnet50_2", "IMAGENET1K_V1"),
    "wide_resnet50_2_v2_layer1": resnet_candidate("wide_resnet50_2", "IMAGENET1K_V2"),
    "resnext50_32x4d_v1_layer1": resnet_candidate("resnext50_32x4d", "IMAGENET1K_V1"),
    "resnext50_32x4d_v2_layer1": resnet_candidate("resnext50_32x4d", "IMAGENET1K_V2"),
    "resnext101_32x8d_v1_layer1": resnet_candidate("resnext101_32x8d", "IMAGENET1K_V1"),
    # VGG third block: 256 channels after two poolings
    "vgg16_relu3_3": vgg_candidate("vgg16", 16),
    "vgg16_conv3_3": vgg_candidate("vgg16", 15),
    "vgg16_bn_relu3_3": vgg_candidate("vgg16_bn", 23),
    "vgg19_relu3_4": vgg_candidate("vgg19", 18),
    "vgg19_conv3_4": vgg_candidate("vgg19", 17),
    # Stable Diffusion VAE encoder after its second down block: 256 channels at stride 4
    "sd_vae_ft_mse_stride4": {"family": "diffusers_vae", "repository": "stabilityai/sd-vae-ft-mse",
                              "normalization": "minus_one_one", "amp_safe": True},
    "sdxl_vae_stride4": {"family": "diffusers_vae", "repository": "stabilityai/sdxl-vae",
                         "normalization": "minus_one_one", "amp_safe": False},
    # ConvNeXt XLarge: its first stage has 256 channels at stride 4
    "convnext_xlarge_stem": {"family": "timm_convnext", "model_name": "convnext_xlarge.fb_in22k_ft_in1k",
                             "include_first_stage": False, "normalization": "imagenet", "amp_safe": True},
    "convnext_xlarge_stage1": {"family": "timm_convnext", "model_name": "convnext_xlarge.fb_in22k_ft_in1k",
                               "include_first_stage": True, "normalization": "imagenet", "amp_safe": True},
}


def build_resnet_layer1(candidate, pretrained):
    weights = None
    if pretrained:
        weights = candidate["weights"]
    model = torchvision.models.get_model(candidate["model_name"], weights=weights)
    return nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1)


def build_vgg_prefix(candidate, pretrained):
    weights = None
    if pretrained:
        weights = candidate["weights"]
    model = torchvision.models.get_model(candidate["model_name"], weights=weights)
    layers = []
    for position in range(candidate["layer_count"]):
        layer = model.features[position]
        if isinstance(layer, nn.ReLU):
            layer = nn.ReLU(inplace=False)
        layers.append(layer)
    return nn.Sequential(*layers)


def build_diffusers_vae_prefix(candidate, pretrained):
    from diffusers import AutoencoderKL

    if pretrained:
        vae = AutoencoderKL.from_pretrained(candidate["repository"])
    else:
        vae = AutoencoderKL(
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(128, 256, 512, 512),
            layers_per_block=2,
            latent_channels=4,
        )
    encoder = vae.encoder
    # 256x256 -> 128 channels at 128x128 -> 256 channels at 64x64
    return nn.Sequential(encoder.conv_in, encoder.down_blocks[0], encoder.down_blocks[1])


def build_timm_convnext_prefix(candidate, pretrained):
    import timm

    model = timm.create_model(candidate["model_name"], pretrained=pretrained)
    if candidate["include_first_stage"]:
        return nn.Sequential(model.stem, model.stages[0])
    return nn.Sequential(model.stem)


def build_backbone(candidate_name, pretrained=True):
    if candidate_name not in CANDIDATES:
        raise ValueError("Unknown candidate encoder: " + candidate_name)
    candidate = CANDIDATES[candidate_name]
    family = candidate["family"]
    if family == "torchvision_resnet":
        backbone = build_resnet_layer1(candidate, pretrained)
    elif family == "torchvision_vgg":
        backbone = build_vgg_prefix(candidate, pretrained)
    elif family == "diffusers_vae":
        backbone = build_diffusers_vae_prefix(candidate, pretrained)
    elif family == "timm_convnext":
        backbone = build_timm_convnext_prefix(candidate, pretrained)
    else:
        raise ValueError("Unknown encoder family: " + family)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return backbone


class FeatureEncoder(nn.Module):
    # Images in [0, 1] -> input normalization -> backbone -> optional per channel affine calibration
    def __init__(self, backbone, normalization_name, calibration_scale=None, calibration_offset=None):
        super().__init__()
        mean, std = NORMALIZATIONS[normalization_name]
        self.backbone = backbone
        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.use_calibration = calibration_scale is not None
        if self.use_calibration:
            scale_tensor = torch.as_tensor(calibration_scale, dtype=torch.float32).reshape(1, -1, 1, 1)
            offset_tensor = torch.as_tensor(calibration_offset, dtype=torch.float32).reshape(1, -1, 1, 1)
            self.register_buffer("calibration_scale", scale_tensor.clone())
            self.register_buffer("calibration_offset", offset_tensor.clone())

    def forward(self, images):
        features = self.backbone((images - self.input_mean) / self.input_std)
        if self.use_calibration:
            features = features * self.calibration_scale + self.calibration_offset
        return features


class AlignedEncoder(nn.Module):
    # Base encoder output with its channels reordered and rescaled to line up with the competition channels
    def __init__(self, base_encoder, permutation, scale):
        super().__init__()
        self.base_encoder = base_encoder
        self.register_buffer("permutation", torch.as_tensor(permutation, dtype=torch.long).clone())
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).reshape(1, -1, 1, 1).clone())

    def forward(self, images):
        return self.base_encoder(images)[:, self.permutation] * self.scale


def encode_images(feature_encoder, images, batch_size, device):
    # Gives features exactly like the competition ones: encoder output stored as float16
    feature_batches = []
    with torch.no_grad():
        for start_position in range(0, images.shape[0], batch_size):
            batch = images[start_position:start_position + batch_size].to(device)
            feature_batches.append(round_to_float16(feature_encoder(batch)).cpu())
    return torch.cat(feature_batches)


MINIMUM_ALIGNMENT_SCALE = 1e-2


def to_base_space(target_features, permutation, scale):
    # Inverse of AlignedEncoder: competition channels go back to the base encoder order and scale.
    # A channel that was always zero in the statistics gets scale 0, so the scale is kept away from 0.
    base_features = torch.empty_like(target_features)
    safe_scale = scale.reshape(1, -1, 1, 1).clamp_min(MINIMUM_ALIGNMENT_SCALE)
    base_features[:, permutation] = target_features / safe_scale
    return base_features


def uses_amp(config, candidate_name, device):
    return bool(config["inversion"]["use_amp"]) and CANDIDATES[candidate_name]["amp_safe"] and device.type == "cuda"


def build_base_encoder(candidate_name, normalization_name, device, calibration_scale=None, calibration_offset=None):
    backbone = build_backbone(candidate_name, pretrained=True)
    feature_encoder = FeatureEncoder(backbone, normalization_name, calibration_scale, calibration_offset)
    return feature_encoder.to(device).eval()


def load_selected_encoder(config, device):
    # Returns the base encoder, the encoder aligned to the competition channels and the alignment itself
    encoder_settings = config["encoder"]
    if encoder_settings.get("force_name"):
        candidate_name = encoder_settings["force_name"]
        normalization_name = encoder_settings.get("force_normalization")
        if not normalization_name:
            normalization_name = CANDIDATES[candidate_name]["normalization"]
        selection = {"candidate_name": candidate_name, "normalization": normalization_name,
                     "use_calibration": False, "calibration_scale": None, "calibration_offset": None}
        print("Using the encoder forced in the config:", candidate_name, "|", normalization_name)
    else:
        selection_path = selected_encoder_path(config)
        if not os.path.exists(selection_path):
            raise FileNotFoundError("Missing " + selection_path + ". Run scripts/01_identify_encoder.py "
                                    "and scripts/01b_align_channels.py first.")
        selection = load_json(selection_path)
        print("Using the encoder:", selection["candidate_name"], "|", selection["normalization"],
              "| mode:", selection.get("mode", "exact_match"))
    calibration_scale = None
    calibration_offset = None
    if selection["use_calibration"]:
        calibration_scale = selection["calibration_scale"]
        calibration_offset = selection["calibration_offset"]
    base_encoder = build_base_encoder(selection["candidate_name"], selection["normalization"], device,
                                      calibration_scale, calibration_offset)
    channel_count = FEATURE_SHAPE[0]
    if selection.get("permutation") is not None:
        permutation = torch.tensor(selection["permutation"], dtype=torch.long, device=device)
        scale = torch.tensor(selection["permutation_scale"], dtype=torch.float32, device=device)
        print("Channel alignment loaded: surrogate channels are reordered to match the competition features")
    else:
        permutation = torch.arange(channel_count, device=device)
        scale = torch.ones(channel_count, device=device)
    aligned_encoder = AlignedEncoder(base_encoder, permutation, scale).to(device).eval()
    return {
        "base": base_encoder,
        "aligned": aligned_encoder,
        "permutation": permutation,
        "scale": scale,
        "selection": selection,
        "use_amp": uses_amp(config, selection["candidate_name"], device),
    }
