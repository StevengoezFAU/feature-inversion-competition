"""The full reconstruction of one batch: decoder start (optional) followed by feature inversion."""

import torch

from feature_inversion.data import IMAGE_SIZE
from feature_inversion.decoder import decode_features
from feature_inversion.encoders import to_base_space
from feature_inversion.inversion import invert_features, measure_feature_error


def reconstruct_batch(target_features, encoders, decoder_bundle, settings):
    # target_features are in the competition channel order; encoders comes from load_selected_encoder
    batch_size = target_features.shape[0]
    use_decoder = decoder_bundle is not None and settings.get("use_decoder", True)
    if use_decoder:
        base_features = to_base_space(target_features, encoders["permutation"], encoders["scale"])
        initial_images = decode_features(decoder_bundle, base_features)
    else:
        initial_images = torch.full((batch_size, 3, IMAGE_SIZE, IMAGE_SIZE), 0.5, device=target_features.device)
    if int(settings["steps"]) > 0:
        final_images, final_errors = invert_features(encoders["aligned"], target_features, initial_images, settings,
                                                     encoders["use_amp"])
    else:
        final_images = initial_images
        final_errors = measure_feature_error(encoders["aligned"], final_images, target_features)
    return final_images, final_errors, initial_images
