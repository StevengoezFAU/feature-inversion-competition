"""The full reconstruction of one batch: decoder start (optional) followed by feature inversion."""

import torch

from feature_inversion.data import IMAGE_SIZE, round_to_float16
from feature_inversion.decoder import decode_features
from feature_inversion.inversion import invert_features, measure_feature_error


def encode_images(feature_encoder, images, batch_size, device):
    # Gives features exactly like the competition ones: encoder output stored as float16
    feature_batches = []
    with torch.no_grad():
        for start_position in range(0, images.shape[0], batch_size):
            batch = images[start_position:start_position + batch_size].to(device)
            features = feature_encoder(batch)
            feature_batches.append(round_to_float16(features).cpu())
    return torch.cat(feature_batches)


def reconstruct_batch(target_features, feature_encoder, decoder_bundle, settings, use_amp):
    batch_size = target_features.shape[0]
    use_decoder = decoder_bundle is not None and settings.get("use_decoder", True)
    if use_decoder:
        initial_images = decode_features(decoder_bundle, target_features)
    else:
        initial_images = torch.full((batch_size, 3, IMAGE_SIZE, IMAGE_SIZE), 0.5, device=target_features.device)
    if int(settings["steps"]) > 0:
        final_images, final_errors = invert_features(feature_encoder, target_features, initial_images, settings, use_amp)
    else:
        final_images = initial_images
        final_errors = measure_feature_error(feature_encoder, final_images, target_features)
    return final_images, final_errors, initial_images
