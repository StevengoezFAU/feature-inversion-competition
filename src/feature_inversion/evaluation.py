"""Local validation: estimate the competition LPIPS before submitting.

Held out reference images go through the identified encoder and are stored as float16, exactly
like the competition features. Each reconstruction setting rebuilds them and is scored with
LPIPS against the real images, so settings can be compared on known ground truth.
"""

import os
import time

import torch

from feature_inversion.data import load_reference_batch, read_reference_split
from feature_inversion.decoder import load_decoder_bundle
from feature_inversion.encoders import load_selected_encoder
from feature_inversion.metrics import build_lpips_network, lpips_distance, peak_signal_to_noise_ratio
from feature_inversion.paths import environment_path, validation_directory, validation_report_path
from feature_inversion.pipeline import encode_images, reconstruct_batch
from feature_inversion.utils import (ensure_directory, get_device, quantize_to_uint8, record_environment,
                                     save_image_grid, save_json, set_seed)

PREVIEW_COLUMNS = 6
COMPETITION_SAMPLE_COUNT = 5000


def build_validation_settings(config, decoder_available):
    base_settings = dict(config["inversion"])
    settings_list = []
    if decoder_available:
        decoder_only = dict(base_settings)
        decoder_only.update({"name": "decoder_only", "steps": 0, "use_decoder": True})
        settings_list.append(decoder_only)
    from_gray = dict(base_settings)
    from_gray.update({"name": "inversion_from_gray", "use_decoder": False})
    settings_list.append(from_gray)
    if decoder_available:
        combined = dict(base_settings)
        combined.update({"name": "decoder_plus_inversion", "use_decoder": True})
        settings_list.append(combined)
    for extra_settings in config["validation"]["extra_settings"]:
        setting = dict(base_settings)
        setting["use_decoder"] = decoder_available
        setting.update(extra_settings)
        settings_list.append(setting)
    return settings_list


def mean_of(values):
    return float(torch.cat(values).mean())


def write_markdown_table(results, path):
    lines = [
        "| Setting | LPIPS (alex) | LPIPS (vgg) | PSNR (dB) | Feature error | Seconds per image |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            f"| {result['name']} | {result['lpips_alex']:.4f} | {result['lpips_vgg']:.4f} | {result['psnr']:.2f} "
            f"| {result['relative_feature_error']:.4f} | {result['seconds_per_image']:.2f} |"
        )
    with open(path, "w") as markdown_file:
        markdown_file.write("\n".join(lines) + "\n")


def run_validation(config):
    set_seed(config["seed"])
    device = get_device(config["device"])
    output_directory = ensure_directory(validation_directory(config))
    record_environment(environment_path(config))

    feature_encoder, selection, use_amp = load_selected_encoder(config, device)
    decoder_bundle = load_decoder_bundle(config, device, selection)
    training_paths, validation_paths = read_reference_split(config)
    image_count = min(int(config["validation"]["image_count"]), len(validation_paths))
    validation_images = load_reference_batch(validation_paths[:image_count])
    batch_size = int(config["inversion"]["batch_size"])
    target_features = encode_images(feature_encoder, validation_images, batch_size, device)
    print("Validation images:", image_count)

    lpips_alex_network = build_lpips_network("alex", device)
    lpips_vgg_network = build_lpips_network("vgg", device)
    settings_list = build_validation_settings(config, decoder_bundle is not None)
    preview_count = min(PREVIEW_COLUMNS, image_count)
    preview_rows = [validation_images[:preview_count]]
    results = []

    for settings in settings_list:
        print("")
        print("Setting:", settings["name"], "| steps:", settings["steps"], "| learning rate:", settings["learning_rate"],
              "| total variation:", settings["total_variation_weight"], "| decoder start:", settings["use_decoder"])
        lpips_alex_values = []
        lpips_vgg_values = []
        psnr_values = []
        error_values = []
        start_time = time.time()
        for start_position in range(0, image_count, batch_size):
            batch_targets = target_features[start_position:start_position + batch_size].to(device)
            batch_references = validation_images[start_position:start_position + batch_size].to(device)
            final_images, final_errors, initial_images = reconstruct_batch(
                batch_targets, feature_encoder, decoder_bundle, settings, use_amp)
            final_images = quantize_to_uint8(final_images)
            lpips_alex_values.append(lpips_distance(lpips_alex_network, final_images, batch_references).cpu())
            lpips_vgg_values.append(lpips_distance(lpips_vgg_network, final_images, batch_references).cpu())
            psnr_values.append(peak_signal_to_noise_ratio(final_images, batch_references).cpu())
            error_values.append(final_errors.cpu())
            if start_position == 0:
                preview_rows.append(final_images[:preview_count].cpu())
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds_per_image = (time.time() - start_time) / image_count
        result = {
            "name": settings["name"],
            "lpips_alex": mean_of(lpips_alex_values),
            "lpips_vgg": mean_of(lpips_vgg_values),
            "psnr": mean_of(psnr_values),
            "relative_feature_error": mean_of(error_values),
            "seconds_per_image": seconds_per_image,
            "settings": settings,
        }
        results.append(result)
        print(f"LPIPS alex {result['lpips_alex']:.4f} | LPIPS vgg {result['lpips_vgg']:.4f} "
              f"| PSNR {result['psnr']:.2f} dB | feature error {result['relative_feature_error']:.4f} "
              f"| {seconds_per_image:.2f} s per image")

    best_result = results[0]
    for result in results:
        if result["lpips_alex"] < best_result["lpips_alex"]:
            best_result = result
    estimated_hours = best_result["seconds_per_image"] * COMPETITION_SAMPLE_COUNT / 3600

    report = {
        "encoder": selection["candidate_name"],
        "normalization": selection["normalization"],
        "image_count": image_count,
        "results": results,
        "best_name": best_result["name"],
        "best_setting": best_result["settings"],
    }
    save_json(report, validation_report_path(config))
    write_markdown_table(results, os.path.join(output_directory, "validation_results.md"))
    save_image_grid(preview_rows, os.path.join(output_directory, "comparison_grid.png"))

    print("")
    print("Best setting:", best_result["name"], "| LPIPS alex", round(best_result["lpips_alex"], 4))
    print("Estimated time for all", COMPETITION_SAMPLE_COUNT, "samples on this GPU:", round(estimated_hours, 2), "hours")
    print("Grid rows: real images, then one row per setting in the order above")
    print("Report saved to", validation_report_path(config))
    return report
