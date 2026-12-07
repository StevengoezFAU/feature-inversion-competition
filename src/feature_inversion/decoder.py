"""Learned decoder: a CNN trained on reference images to map features back to images.

It is trained in the channel order of the base encoder (the surrogate when there is no exact match). When
the hidden encoder is unknown, part of the training batches come from other public encoders whose channels
were aligned to the surrogate with the same method used for the competition features. The decoder then
learns to read aligned features of an encoder it does not know, which is the situation at test time. Random
noise and channel dropout on its input add more robustness. Its output is the starting point of the per image
optimization, which then refines it.
"""

import os
import random
import time

import torch
from torch import nn

from feature_inversion.data import (FEATURE_SHAPE, ReferenceImageDataset, load_reference_batch,
                                    read_reference_split, round_to_float16)
from feature_inversion.alignment import align_foreign_encoders
from feature_inversion.encoders import load_selected_encoder, to_base_space
from feature_inversion.inversion import relative_feature_error
from feature_inversion.metrics import build_lpips_network
from feature_inversion.paths import decoder_checkpoint_path, decoder_directory, environment_path
from feature_inversion.utils import (append_csv_rows, ensure_directory, format_duration, get_device,
                                     record_environment, save_image_grid, set_seed)

STATISTIC_IMAGE_COUNT = 64
STATISTIC_BATCH_SIZE = 16
MINIMUM_INPUT_STD = 1e-2
INPUT_LIMIT = 10.0
GRADIENT_CLIP_NORM = 1.0
MAXIMUM_CONSECUTIVE_SKIPS = 50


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


def compute_input_statistics(feature_encoder, image_paths, device):
    # Per channel mean and std of the base encoder features, used to normalize the decoder input
    images = load_reference_batch(image_paths)
    feature_batches = []
    with torch.no_grad():
        for start_position in range(0, images.shape[0], STATISTIC_BATCH_SIZE):
            batch = images[start_position:start_position + STATISTIC_BATCH_SIZE].to(device)
            feature_batches.append(round_to_float16(feature_encoder(batch)))
    features = torch.cat(feature_batches)
    input_mean = features.mean(dim=(0, 2, 3)).view(1, -1, 1, 1)
    input_std = features.std(dim=(0, 2, 3)).clamp_min(MINIMUM_INPUT_STD).view(1, -1, 1, 1)
    return input_mean, input_std


def normalize_decoder_input(features, input_mean, input_std):
    # A channel that was almost always zero in the statistics can give huge values later, which overflow in
    # half precision. Normalized inputs are kept finite and inside a fixed range.
    normalized = (features.float() - input_mean) / input_std.clamp_min(MINIMUM_INPUT_STD)
    normalized = torch.nan_to_num(normalized, nan=0.0, posinf=INPUT_LIMIT, neginf=-INPUT_LIMIT)
    return normalized.clamp(-INPUT_LIMIT, INPUT_LIMIT)


def parameters_are_finite(module):
    for parameter in module.parameters():
        if not bool(torch.isfinite(parameter).all()):
            return False
    return True


def state_is_finite(state):
    for value in state.values():
        if torch.is_tensor(value) and value.is_floating_point() and not bool(torch.isfinite(value).all()):
            return False
    return True


def perturb_decoder_input(decoder_input, input_noise, channel_dropout):
    # Training only: makes the decoder tolerate features that do not come from exactly the same encoder
    if input_noise > 0:
        decoder_input = decoder_input + input_noise * torch.randn_like(decoder_input)
    if channel_dropout > 0:
        keep_shape = (decoder_input.shape[0], decoder_input.shape[1], 1, 1)
        keep = (torch.rand(keep_shape, device=decoder_input.device) >= channel_dropout).float()
        decoder_input = decoder_input * keep
    return decoder_input


def decode_features(decoder_bundle, features):
    with torch.no_grad():
        decoder_input = normalize_decoder_input(features, decoder_bundle["input_mean"], decoder_bundle["input_std"])
        return decoder_bundle["decoder"](decoder_input).float()


def load_decoder_bundle(config, device, selection):
    checkpoint_path = decoder_checkpoint_path(config)
    if not config["decoder"]["enabled"] or not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["candidate_name"] != selection["candidate_name"]:
        print("The saved decoder was trained for", checkpoint["candidate_name"], "so it is not used")
        return None
    if not state_is_finite(checkpoint["decoder_state"]):
        print("The saved decoder has non finite weights, so it is not used")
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


def load_training_state(checkpoint, decoder, optimizer, scheduler, scaler, use_amp):
    decoder.load_state_dict(checkpoint["decoder_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    if use_amp and len(checkpoint["scaler_state"]) > 0:
        scaler.load_state_dict(checkpoint["scaler_state"])
    return checkpoint["step"]


def restore_last_checkpoint(checkpoint_path, decoder, optimizer, scheduler, scaler, use_amp, device):
    # Checkpoints are only saved with finite weights, so the last one is always usable
    if not os.path.exists(checkpoint_path):
        raise RuntimeError("Decoder weights became non finite before the first checkpoint. Lower the learning rate.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not state_is_finite(checkpoint["decoder_state"]):
        raise RuntimeError("The last decoder checkpoint is not finite. Delete it and train again.")
    return load_training_state(checkpoint, decoder, optimizer, scheduler, scaler, use_amp)


def load_foreign_encoders(config, base_encoder, selection, training_paths, device):
    # Only used with a surrogate. The validation proxy is never used, so the validation stays a fair test.
    settings = config["decoder"]
    if selection.get("mode") != "surrogate_alignment" or float(settings.get("foreign_probability", 0.0)) <= 0:
        return []
    proxy_name = config["validation"].get("proxy_encoder")
    foreign_names = []
    for foreign_name in settings.get("foreign_encoders", []):
        if foreign_name in [selection["candidate_name"], proxy_name]:
            print("Foreign encoder", foreign_name, "skipped, it is the surrogate or the validation proxy")
            continue
        foreign_names.append(foreign_name)
    return align_foreign_encoders(config, base_encoder, selection["candidate_name"], foreign_names, training_paths,
                                  device)


def run_decoder_training(config):
    settings = config["decoder"]
    if not settings["enabled"]:
        print("Decoder is disabled in the config, skipping training")
        return
    set_seed(config["seed"])
    device = get_device(config["device"])
    output_directory = ensure_directory(decoder_directory(config))
    record_environment(environment_path(config))

    encoders = load_selected_encoder(config, device)
    # The decoder always works in the base encoder channel order
    feature_encoder = encoders["base"]
    selection = encoders["selection"]
    use_amp = encoders["use_amp"]
    training_paths, validation_paths = read_reference_split(config)
    input_mean, input_std = compute_input_statistics(feature_encoder, training_paths[:STATISTIC_IMAGE_COUNT], device)
    print("Training images:", len(training_paths))
    foreign_encoders = load_foreign_encoders(config, feature_encoder, selection, training_paths, device)
    foreign_probability = float(settings.get("foreign_probability", 0.0))
    if len(foreign_encoders) == 0:
        foreign_probability = 0.0
    print("Foreign encoders:", len(foreign_encoders), "| share of training batches:", foreign_probability)
    batch_generator = random.Random(config["seed"])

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
        finite_weights = state_is_finite(checkpoint["decoder_state"])
        if same_encoder and same_width and finite_weights:
            start_step = load_training_state(checkpoint, decoder, optimizer, scheduler, scaler, use_amp)
            # Keep the normalization the decoder was trained with
            input_mean = torch.tensor(checkpoint["input_mean"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
            input_std = torch.tensor(checkpoint["input_std"], dtype=torch.float32, device=device).view(1, -1, 1, 1)
            print("Resuming decoder training from step", start_step)
        elif not finite_weights:
            print("The saved checkpoint has non finite weights, training from scratch")
        else:
            print("The saved checkpoint is for another encoder or width, training from scratch")
    if start_step >= training_steps:
        print("Decoder already trained for", training_steps, "steps")
        return
    if start_step == 0:
        # A finite starting point to go back to if the weights ever become non finite
        save_checkpoint(checkpoint_path, decoder, optimizer, scheduler, scaler, 0, settings, selection, input_mean,
                        input_std)

    preview_images = load_reference_batch(validation_paths[:4]).to(device)
    l1_weight = float(settings["l1_weight"])
    lpips_weight = float(settings["lpips_weight"])
    feature_loss_weight = float(settings["feature_loss_weight"])
    input_noise = float(settings.get("input_noise", 0.0))
    channel_dropout = float(settings.get("channel_dropout", 0.0))
    log_interval = int(settings["log_interval"])
    checkpoint_interval = int(settings["checkpoint_interval"])
    skipped_steps = 0
    consecutive_skips = 0
    start_time = time.time()
    decoder.train()

    for step in range(start_step, training_steps):
        images = next(batch_iterator).to(device, non_blocking=True)
        with torch.no_grad():
            if foreign_probability > 0 and batch_generator.random() < foreign_probability:
                foreign = foreign_encoders[batch_generator.randrange(len(foreign_encoders))]
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    foreign_features = foreign["encoder"](images)
                features = to_base_space(round_to_float16(foreign_features), foreign["permutation"], foreign["scale"])
            else:
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    features = feature_encoder(images)
                features = round_to_float16(features)
        decoder_input = perturb_decoder_input(normalize_decoder_input(features, input_mean, input_std), input_noise,
                                              channel_dropout)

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
        if bool(torch.isfinite(loss)):
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), GRADIENT_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            consecutive_skips = 0
        else:
            # A non finite loss never reaches the weights
            skipped_steps += 1
            consecutive_skips += 1
            if consecutive_skips >= MAXIMUM_CONSECUTIVE_SKIPS:
                restored_step = restore_last_checkpoint(checkpoint_path, decoder, optimizer, scheduler, scaler,
                                                        use_amp, device)
                print("Too many non finite steps in a row | restored the checkpoint of step", restored_step)
                consecutive_skips = 0
        scheduler.step()

        completed_steps = step + 1
        if completed_steps % log_interval == 0 or completed_steps == training_steps:
            if not parameters_are_finite(decoder):
                restored_step = restore_last_checkpoint(checkpoint_path, decoder, optimizer, scheduler, scaler,
                                                        use_amp, device)
                print("Non finite decoder weights at step", completed_steps, "| restored the checkpoint of step",
                      restored_step)
            elapsed_seconds = time.time() - start_time
            remaining_seconds = elapsed_seconds / (completed_steps - start_step) * (training_steps - completed_steps)
            print(f"Step {completed_steps}/{training_steps} | loss {loss.item():.4f} | L1 {l1_value.item():.4f} "
                  f"| LPIPS {lpips_value.item():.4f} | skipped steps {skipped_steps} "
                  f"| remaining {format_duration(remaining_seconds)}")
            row = [completed_steps, round(loss.item(), 5), round(l1_value.item(), 5), round(lpips_value.item(), 5),
                   round(feature_error_value, 5), scheduler.get_last_lr()[0], round(elapsed_seconds, 1)]
            header = ["step", "loss", "l1", "lpips", "feature_error", "learning_rate", "elapsed_seconds"]
            append_csv_rows(log_path, header, [row])

        if completed_steps % checkpoint_interval == 0 or completed_steps == training_steps:
            if not parameters_are_finite(decoder):
                restore_last_checkpoint(checkpoint_path, decoder, optimizer, scheduler, scaler, use_amp, device)
            save_checkpoint(checkpoint_path, decoder, optimizer, scheduler, scaler, completed_steps,
                            settings, selection, input_mean, input_std)
            with torch.no_grad():
                preview_features = round_to_float16(feature_encoder(preview_images))
                preview_input = normalize_decoder_input(preview_features, input_mean, input_std)
                preview_reconstructions = decoder(preview_input).float()
            save_image_grid([preview_images, preview_reconstructions],
                            os.path.join(output_directory, "preview_latest.png"))
            print("Checkpoint saved at step", completed_steps)

    print("Decoder training finished. Checkpoint:", checkpoint_path)
