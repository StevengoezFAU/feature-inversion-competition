"""Find which candidate encoder produced the competition features.

Two tests, from cheap to strict:
1. Statistics: push reference images through each candidate and compare per channel means,
   stds and channel to channel correlations with the competition features.
2. Inversion residual: for the best candidates, invert a few competition samples. With the
   right encoder an image exists whose features match almost exactly, so the error gets small.
   With a wrong encoder no image can match and the error stays high.
"""

import os
import random
import time

import torch

from feature_inversion.data import (FEATURE_SHAPE, IMAGE_SIZE, list_feature_files, load_feature_batch,
                                    load_reference_batch, read_reference_split)
from feature_inversion.encoders import FeatureEncoder, build_backbone, encode_images
from feature_inversion.inversion import invert_features
from feature_inversion.paths import (candidate_report_path, environment_path, feature_profile_path,
                                     identification_directory, selected_encoder_path)
from feature_inversion.statistics import compare_summaries, compute_calibration, summarize_features, summary_to_json
from feature_inversion.utils import (ensure_directory, get_device, load_json, record_environment, save_image_grid,
                                     save_json, set_seed)

CLEAR_MATCH_MAXIMUM_ERROR = 0.35
CLEAR_MATCH_RATIO = 0.5
ENCODING_BATCH_SIZE = 16


def profile_competition_features(config, feature_paths, device):
    sample_count = min(int(config["identification"]["profile_sample_count"]), len(feature_paths))
    chosen_positions = sorted(random.Random(config["seed"]).sample(range(len(feature_paths)), sample_count))
    chosen_paths = []
    for position in chosen_positions:
        chosen_paths.append(feature_paths[position])
    target_features = load_feature_batch(chosen_paths).to(device)
    target_summary = summarize_features(target_features)
    del target_features

    print("Competition feature profile from", sample_count, "samples")
    print("Mean:", round(target_summary["global_mean"], 4), "| Std:", round(target_summary["global_std"], 4))
    print("Min:", round(target_summary["minimum"], 4), "| Max:", round(target_summary["maximum"], 4))
    print("Fraction of zeros:", round(target_summary["zero_fraction"], 4),
          "| Fraction of negatives:", round(target_summary["negative_fraction"], 4))

    profile = summary_to_json(target_summary)
    profile["sample_count"] = sample_count
    save_json(profile, feature_profile_path(config))
    return target_summary


def stats_score_of(result):
    return result["stats_score"]


def relative_error_of(result):
    return result["relative_error"]


def score_candidates(config, target_summary, reference_images, device):
    settings = config["identification"]
    results = []
    for candidate_name in settings["candidates"]:
        print("Candidate:", candidate_name)
        try:
            backbone = build_backbone(candidate_name, pretrained=True).to(device)
        except Exception as error:
            print("Skipped", candidate_name, "because it could not be loaded:", error)
            continue
        for normalization_name in settings["normalizations_to_try"]:
            feature_encoder = FeatureEncoder(backbone, normalization_name).to(device).eval()
            candidate_features = encode_images(feature_encoder, reference_images, ENCODING_BATCH_SIZE, device)
            if tuple(candidate_features.shape[1:]) != FEATURE_SHAPE:
                print("Skipped", candidate_name, "because its output shape is", tuple(candidate_features.shape[1:]))
                break
            candidate_summary = summarize_features(candidate_features.to(device))
            comparison = compare_summaries(candidate_summary, target_summary)
            calibration_scale, calibration_offset = compute_calibration(candidate_summary, target_summary)
            result = {"candidate_name": candidate_name, "normalization": normalization_name}
            result.update(comparison)
            result["calibration_scale"] = calibration_scale.cpu()
            result["calibration_offset"] = calibration_offset.cpu()
            results.append(result)
            print(f"  {normalization_name:14s} stats score {comparison['stats_score']:.4f} "
                  f"| mean corr {comparison['mean_correlation']:.4f} "
                  f"| std corr {comparison['std_correlation']:.4f} "
                  f"| channel corr {comparison['channel_correlation_similarity']:.4f} "
                  f"| scale ratio {comparison['scale_ratio']:.3f}")
            del candidate_features, candidate_summary
        del backbone
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def run_residual_test(config, top_results, feature_paths, device):
    settings = config["identification"]
    sample_count = min(int(settings["residual_sample_count"]), len(feature_paths))
    target_features = load_feature_batch(feature_paths[:sample_count]).to(device)
    inversion_settings = {
        "steps": int(settings["residual_steps"]),
        "learning_rate": float(settings["residual_learning_rate"]),
        "final_learning_rate_ratio": 0.05,
        "total_variation_weight": 0.0,
    }
    residual_results = []
    for result in top_results:
        candidate_name = result["candidate_name"]
        normalization_name = result["normalization"]
        backbone = build_backbone(candidate_name, pretrained=True).to(device)
        for use_calibration in [False, True]:
            calibration_scale = None
            calibration_offset = None
            label_suffix = ""
            if use_calibration:
                calibration_scale = result["calibration_scale"]
                calibration_offset = result["calibration_offset"]
                label_suffix = "_calibrated"
            feature_encoder = FeatureEncoder(backbone, normalization_name, calibration_scale, calibration_offset)
            feature_encoder = feature_encoder.to(device).eval()
            initial_images = torch.full((sample_count, 3, IMAGE_SIZE, IMAGE_SIZE), 0.5, device=device)
            start_time = time.time()
            # Full precision here: this test decides everything else
            final_images, final_errors = invert_features(feature_encoder, target_features, initial_images,
                                                         inversion_settings, use_amp=False)
            mean_error = float(final_errors.mean())
            preview_path = os.path.join(identification_directory(config),
                                        "preview_" + candidate_name + "_" + normalization_name + label_suffix + ".png")
            save_image_grid([final_images], preview_path)
            print(f"  {candidate_name} | {normalization_name} | calibrated {use_calibration} "
                  f"| relative feature error {mean_error:.4f} | {time.time() - start_time:.1f} s")
            residual_results.append({
                "candidate_name": candidate_name,
                "normalization": normalization_name,
                "use_calibration": use_calibration,
                "relative_error": mean_error,
                "preview": preview_path,
                "calibration_scale": result["calibration_scale"],
                "calibration_offset": result["calibration_offset"],
            })
        del backbone
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return residual_results


def choose_encoder(residual_results):
    ordered_results = sorted(residual_results, key=relative_error_of)
    best_result = ordered_results[0]
    # Keep the plain encoder when calibration only helps a little
    if best_result["use_calibration"]:
        for result in ordered_results:
            same_encoder = (result["candidate_name"] == best_result["candidate_name"]
                            and result["normalization"] == best_result["normalization"])
            if same_encoder and not result["use_calibration"]:
                if result["relative_error"] <= best_result["relative_error"] * 1.25:
                    best_result = result
    second_result = None
    for result in ordered_results:
        if result["candidate_name"] != best_result["candidate_name"]:
            second_result = result
            break
    clear_match = best_result["relative_error"] < CLEAR_MATCH_MAXIMUM_ERROR
    if second_result is not None:
        clear_match = clear_match and best_result["relative_error"] < CLEAR_MATCH_RATIO * second_result["relative_error"]
    return best_result, second_result, clear_match


def strip_calibration(result):
    clean_result = {}
    for key in result:
        if key not in ["calibration_scale", "calibration_offset"]:
            clean_result[key] = result[key]
    return clean_result


def run_identification(config):
    set_seed(config["seed"])
    device = get_device(config["device"])
    ensure_directory(identification_directory(config))
    record_environment(environment_path(config))
    settings = config["identification"]

    feature_paths = list_feature_files(config)
    print("Competition feature files:", len(feature_paths))
    target_summary = profile_competition_features(config, feature_paths, device)

    training_paths, validation_paths = read_reference_split(config)
    reference_count = min(int(settings["reference_image_count"]), len(training_paths))
    reference_images = load_reference_batch(training_paths[:reference_count])
    print("Reference images used for the statistics:", reference_count)

    print("")
    print("Test 1: feature statistics (higher is better)")
    stats_results = score_candidates(config, target_summary, reference_images, device)
    if len(stats_results) == 0:
        raise RuntimeError("No candidate encoder could be evaluated")
    ranked_results = sorted(stats_results, key=stats_score_of, reverse=True)
    top_results = ranked_results[:int(settings["residual_top_count"])]

    print("")
    print("Test 2: inversion residual on the best", len(top_results), "candidates (lower is better)")
    residual_results = run_residual_test(config, top_results, feature_paths, device)
    best_result, second_result, clear_match = choose_encoder(residual_results)

    selection = {
        "candidate_name": best_result["candidate_name"],
        "normalization": best_result["normalization"],
        "use_calibration": best_result["use_calibration"],
        "calibration_scale": None,
        "calibration_offset": None,
        "relative_error": best_result["relative_error"],
        "clear_match": clear_match,
        "second_best_candidate": None,
        "second_best_error": None,
    }
    if best_result["use_calibration"]:
        selection["calibration_scale"] = best_result["calibration_scale"].tolist()
        selection["calibration_offset"] = best_result["calibration_offset"].tolist()
    if second_result is not None:
        selection["second_best_candidate"] = second_result["candidate_name"]
        selection["second_best_error"] = second_result["relative_error"]
    previous_selection = None
    if os.path.exists(selected_encoder_path(config)):
        previous_selection = load_json(selected_encoder_path(config))
    keep_alignment = (not clear_match and previous_selection is not None
                      and previous_selection.get("mode") == "surrogate_alignment")
    if keep_alignment:
        # A rerun must not erase the channel alignment made by scripts/01b_align_channels.py
        print("No clear match, so the existing surrogate alignment is kept in", selected_encoder_path(config))
    else:
        save_json(selection, selected_encoder_path(config))

    stats_report = []
    for result in ranked_results:
        stats_report.append(strip_calibration(result))
    residual_report = []
    for result in sorted(residual_results, key=relative_error_of):
        residual_report.append(strip_calibration(result))
    save_json({"statistics": stats_report, "residual_test": residual_report}, candidate_report_path(config))

    print("")
    print("Residual ranking (lower is better)")
    for result in residual_report:
        print(f"  {result['relative_error']:.4f}  {result['candidate_name']} | {result['normalization']} "
              f"| calibrated {result['use_calibration']}")
    print("")
    print("Selected encoder:", selection["candidate_name"], "|", selection["normalization"],
          "| calibrated:", selection["use_calibration"], "| relative error:", round(selection["relative_error"], 4))
    if second_result is not None:
        print("Best different encoder:", second_result["candidate_name"],
              "| relative error:", round(second_result["relative_error"], 4))
    if clear_match:
        print("Clear match: yes")
    else:
        print("Clear match: NO. Look at the preview images in", identification_directory(config))
        print("If none of them looks like a real photo, the encoder is not in the candidate list.")
        print("Next step: scripts/01b_align_channels.py aligns the closest public encoder (the surrogate)")
        print("to the competition channels and replaces this selection.")
    print("Report saved to", candidate_report_path(config))
    return selection
