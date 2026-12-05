"""Feature statistics used to compare each candidate encoder with the competition features."""

import torch


def summarize_features(features):
    # features: (N, C, H, W). Every channel is described over all images and positions.
    features = features.float()
    channel_count = features.shape[1]
    flat_features = features.transpose(0, 1).reshape(channel_count, -1)
    channel_mean = flat_features.mean(dim=1)
    centered = flat_features - channel_mean[:, None]
    covariance = centered @ centered.T / flat_features.shape[1]
    del centered
    channel_std = covariance.diagonal().clamp_min(0).sqrt()
    safe_std = channel_std.clamp_min(1e-8)
    correlation = covariance / (safe_std[:, None] * safe_std[None, :])
    summary = {
        "channel_mean": channel_mean,
        "channel_std": channel_std,
        "channel_correlation": correlation,
        "global_mean": float(flat_features.mean()),
        "global_std": float(flat_features.std()),
        "minimum": float(flat_features.min()),
        "maximum": float(flat_features.max()),
        "zero_fraction": float((flat_features == 0).float().mean()),
        "negative_fraction": float((flat_features < 0).float().mean()),
    }
    return summary


def summary_to_json(summary):
    json_summary = {}
    for key in summary:
        if key == "channel_correlation":
            continue
        value = summary[key]
        if torch.is_tensor(value):
            json_summary[key] = value.cpu().tolist()
        else:
            json_summary[key] = value
    return json_summary


def pearson_correlation(first_values, second_values):
    first_values = first_values.flatten().double()
    second_values = second_values.flatten().double().to(first_values.device)
    first_centered = first_values - first_values.mean()
    second_centered = second_values - second_values.mean()
    denominator = torch.sqrt((first_centered ** 2).sum() * (second_centered ** 2).sum())
    if float(denominator) == 0.0:
        return 0.0
    return float((first_centered * second_centered).sum() / denominator)


def compare_summaries(candidate_summary, target_summary):
    channel_count = target_summary["channel_mean"].shape[0]
    correlation_device = target_summary["channel_correlation"].device
    upper_indices = torch.triu_indices(channel_count, channel_count, offset=1, device=correlation_device)
    target_pairs = target_summary["channel_correlation"][upper_indices[0], upper_indices[1]]
    candidate_correlation = candidate_summary["channel_correlation"].to(correlation_device)
    candidate_pairs = candidate_correlation[upper_indices[0], upper_indices[1]]

    mean_correlation = pearson_correlation(candidate_summary["channel_mean"], target_summary["channel_mean"])
    std_correlation = pearson_correlation(candidate_summary["channel_std"], target_summary["channel_std"])
    # Channel to channel correlations do not change under a per channel scale and offset
    channel_correlation_similarity = pearson_correlation(candidate_pairs, target_pairs)
    scale_ratio = candidate_summary["global_std"] / max(target_summary["global_std"], 1e-12)
    stats_score = (mean_correlation + std_correlation + channel_correlation_similarity) / 3
    return {
        "mean_correlation": mean_correlation,
        "std_correlation": std_correlation,
        "channel_correlation_similarity": channel_correlation_similarity,
        "scale_ratio": scale_ratio,
        "zero_fraction": candidate_summary["zero_fraction"],
        "negative_fraction": candidate_summary["negative_fraction"],
        "stats_score": stats_score,
    }


def compute_calibration(candidate_summary, target_summary):
    # Per channel affine map that moves the candidate mean and std onto the target ones
    target_mean = target_summary["channel_mean"]
    target_std = target_summary["channel_std"]
    candidate_mean = candidate_summary["channel_mean"].to(target_mean.device)
    candidate_std = candidate_summary["channel_std"].to(target_mean.device)
    scale = (target_std / candidate_std.clamp_min(1e-6)).clamp(-100, 100)
    offset = target_mean - scale * candidate_mean
    return scale, offset
