"""Optimization based inversion: search for the image whose features match the target features."""

import torch


def total_variation(images):
    vertical_difference = images[:, :, 1:, :] - images[:, :, :-1, :]
    horizontal_difference = images[:, :, :, 1:] - images[:, :, :, :-1]
    return vertical_difference.pow(2).mean() + horizontal_difference.pow(2).mean()


def relative_feature_error(predicted_features, target_features):
    # Per sample ||predicted - target|| / ||target||
    difference_energy = (predicted_features.float() - target_features.float()).pow(2).flatten(1).sum(dim=1)
    target_energy = target_features.float().pow(2).flatten(1).sum(dim=1).clamp_min(1e-8)
    return (difference_energy / target_energy).sqrt()


def measure_feature_error(feature_encoder, images, target_features):
    with torch.no_grad():
        predicted_features = feature_encoder(images)
    return relative_feature_error(predicted_features, target_features)


def invert_features(feature_encoder, target_features, initial_images, settings, use_amp):
    steps = int(settings["steps"])
    learning_rate = float(settings["learning_rate"])
    final_learning_rate = learning_rate * float(settings["final_learning_rate_ratio"])
    total_variation_weight = float(settings["total_variation_weight"])
    device_type = target_features.device.type

    # The image lives in logit space, so sigmoid keeps every pixel inside [0, 1]
    clamped_images = initial_images.detach().float().clamp(0.001, 0.999)
    image_logits = torch.log(clamped_images / (1 - clamped_images))
    image_logits.requires_grad_(True)
    optimizer = torch.optim.Adam([image_logits], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=final_learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    target_energy = target_features.float().pow(2).flatten(1).sum(dim=1).clamp_min(1e-8)

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        images = torch.sigmoid(image_logits)
        with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=use_amp):
            predicted_features = feature_encoder(images)
        difference_energy = (predicted_features.float() - target_features).pow(2).flatten(1).sum(dim=1)
        feature_loss = (difference_energy / target_energy).mean()
        loss = feature_loss + total_variation_weight * total_variation(images)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

    final_images = torch.sigmoid(image_logits).detach()
    final_errors = measure_feature_error(feature_encoder, final_images, target_features)
    return final_images, final_errors
