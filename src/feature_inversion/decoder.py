"""Learned decoder: a CNN trained on reference images to map features back to images.

Its output is the starting point of the per image optimization, which then refines it.
"""

import os
import time

import torch
from torch import nn

from feature_inversion.data import (FEATURE_SHAPE, ReferenceImageDataset, load_reference_batch,
                                    read_reference_split, round_to_float16)
from feature_inversion.encoders import load_selected_encoder
from feature_inversion.inversion import relative_feature_error
from feature_inversion.metrics import build_lpips_network
from feature_inversion.paths import decoder_checkpoint_path, decoder_directory, environment_path, feature_profile_path
from feature_inversion.utils import (append_csv_rows, ensure_directory, format_duration, get_device, load_json,
                                     record_environment, save_image_grid, set_seed)


def build_decoder(feature_channels=256, width=256):
    if width % 128 != 0:
        raise ValueError("Decoder width must be a multiple of 128, got " + str(width))
    half_width = width // 2
    quarter_width = width // 4
    layers = [
        # 64x64 feature grid
        nn.Conv2d(feature_channels, width, kernel_size=3, padding=1), nn.GroupNorm(32, width), nn.SiLU(),
        nn.Conv2d(width, width, kernel_size=3, padding=1), nn.GroupNorm(32, width), nn.SiLU(),
        nn.Conv2d(width, width, kernel_size=3, padding=1), nn.GroupNorm(32, width), nn.SiLU(),
        nn.Conv2d(width, width, kernel_size=3, padding=1), nn.GroupNorm(32, width), nn.SiLU(),
        # 64x64 -> 128x128
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(width, half_width, kernel_size=3, padding=1), nn.GroupNorm(32, half_width), nn.SiLU(),
        nn.Conv2d(half_width, half_width, kernel_size=3, padding=1), nn.GroupNorm(32, half_width), nn.SiLU(),
        # 128x128 -> 256x256
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(half_width, quarter_width, kernel_size=3, padding=1), nn.GroupNorm(32, quarter_width), nn.SiLU(),
        nn.Conv2d(quarter_width, quarter_width, kernel_size=3, padding=1), nn.GroupNorm(32, quarter_width), nn.SiLU(),
        # RGB in [0, 1]
        nn.Conv2d(quarter_width, 3, kernel_size=3, padding=1),
        nn.Sigmoid(),
    ]
    return nn.Sequential(*layers)


def load_input_statistics(config, device):
    # Per channel mean and std of the competition features, used to normalize the decoder input
    profile = load_json(feature_profile_path(config))
    input_mean = torch.tensor(profile["channel_mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    input_std = torch.tensor(profile["channel_std"], dtype=torch.float32, device=device).clamp_min(1e-6)
    return input_mean, input_std.view(1, -1, 1, 1)


def decode_features(decoder_bundle, features):
    with torch.no_grad():
        decoder_input = (features.float() - decoder_bundle["input_mean"]) / decoder_bundle["input_std"]
        return decoder_bundle["decoder"](decoder_input).float()


def load_decoder_bundle(config, device, selection):
    checkpoint_path = decoder_checkpoint_path(config)
    if not config["decoder"]["enabled"] or not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["candidate_name"] != selection["candidate_name"]:
        print("The saved decoder was trained for", checkpoint["candidate_name"], "so it is not used")
        return None
    decoder = build_decoder(FEATURE_SHAPE[0], checkpoint["width"]).to(device)
    decoder.load_state_dict(checkpoint["decoder_state"])
    decoder.eval()
    input_mean = torch.tensor(checkpoint["input_mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    input_std = torch.tensor(checkpoint["input_std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    print("Loaded decoder trained for", checkpoint["step"], "of", checkpoint["training_steps"], "steps")
    return {"decoder": decoder, "input_mean": input_mean, "input_std": input_std}


def infinite_batches(data_loader):
    while True:
        for batch in data_loader:
            yield batch


def save_checkpoint(path, decoder, optimizer, scheduler, scaler, step, settings, selection, input_mean, input_std):
    checkpoint = {
        "decoder_state": decoder.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "step": step,
        "training_steps": int(settings["training_steps"]),
        "width": int(settings["width"]),
        "candidate_name": selection["candidate_name"],
        "normalization": selection["normalization"],
        "input_mean": input_mean.flatten().cpu().tolist(),
        "input_std": input_std.flatten().cpu().tolist(),
    }
    temporary_path = path + ".tmp"
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def run_decoder_training(config):
    settings = config["decoder"]
    if not settings["enabled"]:
        print("Decoder is disabled in the config, skipping training")
        return
    set_seed(config["seed"])
    device = get_device(config["device"])
    output_directory = ensure_directory(decoder_directory(config))
    record_environment(environment_path(config))

    feature_encoder, selection, use_amp = load_selected_encoder(config, device)
    input_mean, input_std = load_input_statistics(config, device)
    training_paths, validation_paths = read_reference_split(config)
    print("Training images:", len(training_paths))

    dataset = ReferenceImageDataset(training_paths, horizontal_flip=True)
    number_of_workers = int(settings["number_of_workers"])
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(settings["batch_size"]),
        shuffle=True,
        num_workers=number_of_workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(number_of_workers > 0),
    )
    batch_iterator = infinite_batches(data_loader)

    training_steps = int(settings["training_steps"])
    learning_rate = float(settings["learning_rate"])
    decoder = build_decoder(FEATURE_SHAPE[0], int(settings["width"])).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training_steps, eta_min=learning_rate * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lpips_network = build_lpips_network("vgg", device)

    checkpoint_path = decoder_checkpoint_path(config)
    log_path = os.path.join(output_directory, "training_log.csv")
    start_step = 0
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        same_encoder = checkpoint["candidate_name"] == selection["candidate_name"]
        same_width = checkpoint["width"] == int(settings["width"])
        if same_encoder and same_width:
            decoder.load_state_dict(checkpoint["decoder_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            if use_amp and len(checkpoint["scaler_state"]) > 0:
                scaler.load_state_dict(checkpoint["scaler_state"])
            start_step = checkpoint["step"]
            print("Resuming decoder training from step", start_step)
        else:
            print("The saved checkpoint is for another encoder or width, training from scratch")
    if start_step >= training_steps:
        print("Decoder already trained for", training_steps, "steps")
        return

    preview_images = load_reference_batch(validation_paths[:4]).to(device)
    l1_weight = float(settings["l1_weight"])
    lpips_weight = float(settings["lpips_weight"])
    feature_loss_weight = float(settings["feature_loss_weight"])
    log_interval = int(settings["log_interval"])
    checkpoint_interval = int(settings["checkpoint_interval"])
    start_time = time.time()
    decoder.train()

    for step in range(start_step, training_steps):
        images = next(batch_iterator).to(device, non_blocking=True)
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                features = feature_encoder(images)
            features = round_to_float16(features)
        decoder_input = (features - input_mean) / input_std

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            reconstructions = decoder(decoder_input)
            lpips_value = lpips_network(reconstructions, images, normalize=True).mean()
        reconstructions = reconstructions.float()
        l1_value = (reconstructions - images).abs().mean()
        loss = l1_weight * l1_value + lpips_weight * lpips_value.float()

        feature_error_value = 0.0
        if feature_loss_weight > 0:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                predicted_features = feature_encoder(reconstructions)
            feature_error = relative_feature_error(predicted_features, features).pow(2).mean()
            loss = loss + feature_loss_weight * feature_error
            feature_error_value = float(feature_error)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        completed_steps = step + 1
        if completed_steps % log_interval == 0 or completed_steps == training_steps:
            elapsed_seconds = time.time() - start_time
            remaining_seconds = elapsed_seconds / (completed_steps - start_step) * (training_steps - completed_steps)
            print(f"Step {completed_steps}/{training_steps} | loss {loss.item():.4f} | L1 {l1_value.item():.4f} "
                  f"| LPIPS {lpips_value.item():.4f} | remaining {format_duration(remaining_seconds)}")
            row = [completed_steps, round(loss.item(), 5), round(l1_value.item(), 5), round(lpips_value.item(), 5),
                   round(feature_error_value, 5), scheduler.get_last_lr()[0], round(elapsed_seconds, 1)]
            header = ["step", "loss", "l1", "lpips", "feature_error", "learning_rate", "elapsed_seconds"]
            append_csv_rows(log_path, header, [row])

        if completed_steps % checkpoint_interval == 0 or completed_steps == training_steps:
            save_checkpoint(checkpoint_path, decoder, optimizer, scheduler, scaler, completed_steps,
                            settings, selection, input_mean, input_std)
            with torch.no_grad():
                preview_features = round_to_float16(feature_encoder(preview_images))
                preview_reconstructions = decoder((preview_features - input_mean) / input_std).float()
            save_image_grid([preview_images, preview_reconstructions],
                            os.path.join(output_directory, "preview_latest.png"))
            print("Checkpoint saved at step", completed_steps)

    print("Decoder training finished. Checkpoint:", checkpoint_path)
