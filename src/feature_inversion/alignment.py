"""Channel alignment between a surrogate encoder and the competition features.

No public encoder reproduces the competition features (see the README), so the closest one is used as a
surrogate. Its channels are matched to the competition channels in two steps:
1. Statistics that do not depend on channel order or scale (zero fraction, variation, skewness, kurtosis,
   spatial smoothness) give a first one to one assignment.
2. A few competition samples are inverted through the aligned surrogate, and the channels are matched again
   by the spatial correlation between the competition maps and the maps of the reconstructed images.
   This is repeated for a few rounds.
"""

import os
import random

import torch
from scipy.optimize import linear_sum_assignment

from feature_inversion.data import (IMAGE_SIZE, list_feature_files, load_feature_batch, load_reference_batch,
                                    read_reference_split)
from feature_inversion.encoders import CANDIDATES, AlignedEncoder, build_base_encoder, encode_images
from feature_inversion.inversion import invert_features
from feature_inversion.paths import alignment_directory, environment_path, selected_encoder_path
from feature_inversion.utils import (ensure_directory, get_device, load_json, record_environment, save_image_grid,
                                     save_json, set_seed)

SCALE_MINIMUM = 1e-2
SCALE_MAXIMUM = 1e2


def channel_rows(features):
    return features.transpose(0, 1).reshape(features.shape[1], -1)


def rowwise_correlation(first_rows, second_rows):
    first_rows = first_rows - first_rows.mean(dim=1, keepdim=True)
    second_rows = second_rows - second_rows.mean(dim=1, keepdim=True)
    denominator = (first_rows.pow(2).sum(dim=1) * second_rows.pow(2).sum(dim=1)).sqrt().clamp_min(1e-12)
    return (first_rows * second_rows).sum(dim=1) / denominator


def channel_signatures(features):
    # Per channel numbers that do not change if the channel is moved or rescaled
    rows = channel_rows(features.float())
    channel_mean = rows.mean(dim=1)
    channel_std = rows.std(dim=1)
    zero_fraction = (rows == 0).float().mean(dim=1)
    log_variation = (channel_std / channel_mean.clamp_min(1e-6)).clamp(1e-3, 1e3).log()
    standardized = (rows - channel_mean[:, None]) / channel_std.clamp_min(1e-6)[:, None]
    skewness = standardized.pow(3).mean(dim=1).clamp(-50, 50)
    log_kurtosis = standardized.pow(4).mean(dim=1).clamp(1e-3, 1e4).log()
    del standardized, rows
    horizontal = rowwise_correlation(channel_rows(features[:, :, :, :-1].float()), channel_rows(features[:, :, :, 1:].float()))
    vertical = rowwise_correlation(channel_rows(features[:, :, :-1, :].float()), channel_rows(features[:, :, 1:, :].float()))
    signatures = torch.stack([zero_fraction, log_variation, skewness, log_kurtosis, horizontal, vertical], dim=1)
    return signatures, channel_mean


def match_by_signatures(target_signatures, candidate_signatures):
    combined = torch.cat([target_signatures, candidate_signatures])
    center = combined.mean(dim=0)
    spread = combined.std(dim=0).clamp_min(1e-6)
    cost = torch.cdist((target_signatures - center) / spread, (candidate_signatures - center) / spread)
    target_positions, candidate_positions = linear_sum_assignment(cost.cpu().numpy())
    return torch.as_tensor(candidate_positions, dtype=torch.long, device=target_signatures.device)


def match_by_spatial_correlation(target_features, candidate_features):
    # permutation[i] is the candidate channel whose maps best follow target channel i
    device = target_features.device
    target_rows = channel_rows(target_features.float())
    candidate_rows = channel_rows(candidate_features.float())
    target_rows = target_rows - target_rows.mean(dim=1, keepdim=True)
    candidate_rows = candidate_rows - candidate_rows.mean(dim=1, keepdim=True)
    target_rows = target_rows / target_rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
    candidate_rows = candidate_rows / candidate_rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
    correlation = target_rows @ candidate_rows.T
    target_positions, candidate_positions = linear_sum_assignment((-correlation).cpu().numpy())
    permutation = torch.as_tensor(candidate_positions, dtype=torch.long, device=device)
    matched_correlation = float(correlation[torch.arange(correlation.shape[0], device=device), permutation].mean())
    return permutation, matched_correlation


def channel_scale(target_mean, candidate_mean, permutation):
    # Ratio of channel means, kept in a sane range: a channel that is always zero must not give 0 or infinity
    return (target_mean / candidate_mean[permutation].clamp_min(1e-6)).clamp(SCALE_MINIMUM, SCALE_MAXIMUM)


def align_channels(base_encoder, statistic_targets, test_targets, reference_images, settings, batch_size):
    device = statistic_targets.device
    target_signatures, target_mean = channel_signatures(statistic_targets)
    candidate_features = encode_images(base_encoder, reference_images, batch_size, device).to(device)
    candidate_signatures, candidate_mean = channel_signatures(candidate_features)
    del candidate_features
    permutation = match_by_signatures(target_signatures, candidate_signatures)

    inversion_settings = {
        "steps": int(settings["steps"]),
        "learning_rate": float(settings["learning_rate"]),
        "final_learning_rate_ratio": 0.05,
        "total_variation_weight": 0.0,
    }
    rounds = int(settings["rounds"])
    current_images = torch.full((test_targets.shape[0], 3, IMAGE_SIZE, IMAGE_SIZE), 0.5, device=device)
    history = []
    for round_number in range(rounds + 1):
        scale = channel_scale(target_mean, candidate_mean, permutation)
        aligned_encoder = AlignedEncoder(base_encoder, permutation, scale).to(device).eval()
        current_images, final_errors = invert_features(aligned_encoder, test_targets, current_images,
                                                       inversion_settings, use_amp=False)
        entry = {"round": round_number, "relative_error": round(float(final_errors.mean()), 5)}
        if round_number < rounds:
            with torch.no_grad():
                reconstructed_features = base_encoder(current_images)
            new_permutation, matched_correlation = match_by_spatial_correlation(test_targets, reconstructed_features)
            entry["matched_spatial_correlation"] = round(matched_correlation, 5)
            entry["channels_reassigned"] = round(float((new_permutation != permutation).float().mean()), 5)
            permutation = new_permutation
        print("  alignment round", round_number, "|", entry)
        history.append(entry)
    scale = channel_scale(target_mean, candidate_mean, permutation)
    return permutation, scale, history, current_images


def align_to_proxy(config, base_encoder, proxy_name, training_paths, device):
    # A known encoder plays the hidden encoder, so the whole method can be scored against real images
    settings = config["alignment"]
    statistic_count = int(settings["statistic_sample_count"])
    test_count = int(settings["test_sample_count"])
    batch_size = int(config["inversion"]["batch_size"])
    proxy_encoder = build_base_encoder(proxy_name, CANDIDATES[proxy_name]["normalization"], device)
    proxy_statistic_images = load_reference_batch(training_paths[:statistic_count])
    surrogate_statistic_images = load_reference_batch(training_paths[statistic_count:2 * statistic_count])
    proxy_test_images = load_reference_batch(training_paths[2 * statistic_count:2 * statistic_count + test_count])
    statistic_targets = encode_images(proxy_encoder, proxy_statistic_images, batch_size, device).to(device)
    test_targets = encode_images(proxy_encoder, proxy_test_images, batch_size, device).to(device)
    permutation, scale, history, final_images = align_channels(base_encoder, statistic_targets, test_targets,
                                                               surrogate_statistic_images, settings, batch_size)
    return proxy_encoder, permutation, scale, history


def align_foreign_encoders(config, base_encoder, base_name, foreign_names, training_paths, device):
    # Each foreign encoder is aligned to the base encoder exactly like the competition features are, so the
    # decoder can train on aligned features of encoders it does not know. Results are cached on disk.
    settings = config["alignment"]
    statistic_count = int(settings["statistic_sample_count"])
    test_count = int(settings["test_sample_count"])
    batch_size = int(config["inversion"]["batch_size"])
    cache_path = os.path.join(ensure_directory(alignment_directory(config)), "foreign_alignments.json")
    cached_alignments = {}
    if os.path.exists(cache_path):
        cached_alignments = load_json(cache_path)
    statistic_images = load_reference_batch(training_paths[:statistic_count])
    test_images = load_reference_batch(training_paths[statistic_count:statistic_count + test_count])
    reference_images = load_reference_batch(training_paths[statistic_count + test_count:
                                                           2 * statistic_count + test_count])
    foreign_encoders = []
    for foreign_name in foreign_names:
        foreign_encoder = build_base_encoder(foreign_name, CANDIDATES[foreign_name]["normalization"], device)
        cache_key = foreign_name + " to " + base_name + " | " + str(statistic_count) + " | " + str(test_count)
        if cache_key in cached_alignments:
            permutation = torch.tensor(cached_alignments[cache_key]["permutation"], dtype=torch.long, device=device)
            scale = torch.tensor(cached_alignments[cache_key]["scale"], dtype=torch.float32, device=device)
            print("Foreign encoder", foreign_name, "| cached alignment, relative error",
                  cached_alignments[cache_key]["relative_error"])
        else:
            print("Aligning the foreign encoder", foreign_name, "to", base_name)
            statistic_targets = encode_images(foreign_encoder, statistic_images, batch_size, device).to(device)
            test_targets = encode_images(foreign_encoder, test_images, batch_size, device).to(device)
            permutation, scale, history, final_images = align_channels(base_encoder, statistic_targets, test_targets,
                                                                       reference_images, settings, batch_size)
            cached_alignments[cache_key] = {"permutation": permutation.cpu().tolist(), "scale": scale.cpu().tolist(),
                                            "relative_error": history[-1]["relative_error"]}
            save_json(cached_alignments, cache_path)
            del statistic_targets, test_targets, final_images
            torch.cuda.empty_cache()
        foreign_encoders.append({"name": foreign_name, "encoder": foreign_encoder, "permutation": permutation,
                                 "scale": scale})
    return foreign_encoders


def run_alignment(config):
    set_seed(config["seed"])
    device = get_device(config["device"])
    output_directory = ensure_directory(alignment_directory(config))
    record_environment(environment_path(config))
    settings = config["alignment"]
    batch_size = int(config["inversion"]["batch_size"])

    feature_paths = list_feature_files(config)
    statistic_count = min(int(settings["statistic_sample_count"]), len(feature_paths))
    chosen_positions = sorted(random.Random(config["seed"]).sample(range(len(feature_paths)), statistic_count))
    chosen_paths = []
    for position in chosen_positions:
        chosen_paths.append(feature_paths[position])
    statistic_targets = load_feature_batch(chosen_paths).to(device)
    test_count = min(int(settings["test_sample_count"]), len(feature_paths))
    test_targets = load_feature_batch(feature_paths[:test_count]).to(device)

    training_paths, validation_paths = read_reference_split(config)
    reference_images = load_reference_batch(training_paths[:statistic_count])

    surrogate_name = settings["surrogate"]
    normalization_name = CANDIDATES[surrogate_name]["normalization"]
    print("Surrogate encoder:", surrogate_name, "|", normalization_name)
    print("Competition samples for statistics:", statistic_count, "| for spatial matching:", test_count)
    base_encoder = build_base_encoder(surrogate_name, normalization_name, device)
    permutation, scale, history, final_images = align_channels(base_encoder, statistic_targets, test_targets,
                                                               reference_images, settings, batch_size)

    selection = {
        "mode": "surrogate_alignment",
        "candidate_name": surrogate_name,
        "normalization": normalization_name,
        "use_calibration": False,
        "calibration_scale": None,
        "calibration_offset": None,
        "permutation": permutation.cpu().tolist(),
        "permutation_scale": scale.cpu().tolist(),
        "relative_error": history[-1]["relative_error"],
        "alignment_history": history,
        "clear_match": False,
    }
    save_json(selection, selected_encoder_path(config))
    preview_path = os.path.join(output_directory, "alignment_preview.png")
    save_image_grid([final_images[:8]], preview_path)

    print("")
    print("Relative feature error by round:")
    for entry in history:
        print("  round", entry["round"], "|", entry["relative_error"])
    print("Alignment saved to", selected_encoder_path(config))
    print("Preview of the aligned inversions:", preview_path)
    return selection
