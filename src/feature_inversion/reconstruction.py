"""Rebuild the competition images and save them as PNG files. Safe to stop and resume."""

import os
import time

from feature_inversion.data import load_feature_batch, sample_name_from_path, select_submission_feature_paths
from feature_inversion.decoder import load_decoder_bundle
from feature_inversion.encoders import load_selected_encoder
from feature_inversion.paths import (environment_path, reconstruction_directory, reconstruction_log_path,
                                     validation_report_path)
from feature_inversion.pipeline import reconstruct_batch
from feature_inversion.utils import (append_csv_rows, ensure_directory, format_duration, get_device, load_json,
                                     record_environment, save_png, set_seed)


def choose_reconstruction_settings(config):
    settings = dict(config["inversion"])
    settings["name"] = "config_inversion_settings"
    settings["use_decoder"] = True
    report_path = validation_report_path(config)
    if config["reconstruction"]["use_best_validation_setting"] and os.path.exists(report_path):
        report = load_json(report_path)
        settings = dict(report["best_setting"])
        settings["batch_size"] = config["inversion"]["batch_size"]
        print("Using the best validation setting:", report["best_name"])
    else:
        print("Using the inversion settings from the config file")
    print("Steps:", settings["steps"], "| learning rate:", settings["learning_rate"],
          "| total variation:", settings["total_variation_weight"], "| decoder start:", settings["use_decoder"])
    return settings


def run_reconstruction(config, start_index=None, end_index=None):
    set_seed(config["seed"])
    device = get_device(config["device"])
    output_directory = ensure_directory(reconstruction_directory(config))
    record_environment(environment_path(config))

    feature_encoder, selection, use_amp = load_selected_encoder(config, device)
    decoder_bundle = load_decoder_bundle(config, device, selection)
    settings = choose_reconstruction_settings(config)
    if settings["use_decoder"] and decoder_bundle is None:
        print("No trained decoder found, every image starts from gray")

    feature_paths = select_submission_feature_paths(config)
    if start_index is None:
        start_index = 0
    if end_index is None:
        end_index = len(feature_paths)
    feature_paths = feature_paths[start_index:end_index]

    pending_paths = []
    for feature_path in feature_paths:
        png_path = os.path.join(output_directory, sample_name_from_path(feature_path) + ".png")
        if not os.path.exists(png_path):
            pending_paths.append(feature_path)
    print("Samples in range:", len(feature_paths), "| already done:", len(feature_paths) - len(pending_paths),
          "| pending:", len(pending_paths))

    batch_size = int(settings["batch_size"])
    log_header = ["sample", "relative_feature_error"]
    start_time = time.time()
    for start_position in range(0, len(pending_paths), batch_size):
        batch_paths = pending_paths[start_position:start_position + batch_size]
        target_features = load_feature_batch(batch_paths).to(device)
        final_images, final_errors, initial_images = reconstruct_batch(
            target_features, feature_encoder, decoder_bundle, settings, use_amp)
        log_rows = []
        for position in range(len(batch_paths)):
            sample_name = sample_name_from_path(batch_paths[position])
            save_png(final_images[position], os.path.join(output_directory, sample_name + ".png"))
            log_rows.append([sample_name, round(float(final_errors[position]), 5)])
        append_csv_rows(reconstruction_log_path(config), log_header, log_rows)

        processed_count = start_position + len(batch_paths)
        elapsed_seconds = time.time() - start_time
        remaining_seconds = elapsed_seconds / processed_count * (len(pending_paths) - processed_count)
        print(f"Saved {processed_count}/{len(pending_paths)} | mean feature error {float(final_errors.mean()):.4f} "
              f"| elapsed {format_duration(elapsed_seconds)} | remaining {format_duration(remaining_seconds)}")

    print("Reconstruction finished. Images are in", output_directory)
