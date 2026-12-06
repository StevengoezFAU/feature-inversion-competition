"""Fingerprints of a feature distribution that do not change if channels are shuffled or rescaled.

Used to compare many public encoders with the competition features without knowing the channel order:
sorted per channel zero fractions, sorted per channel variation (std / mean) and the eigenvalue spectrum
of the channel correlation matrix.
"""

import torch


def fingerprint(features):
    channel_count = features.shape[1]
    rows = features.float().transpose(0, 1).reshape(channel_count, -1)
    channel_mean = rows.mean(dim=1)
    channel_std = rows.std(dim=1)
    centered = rows - channel_mean[:, None]
    covariance = centered @ centered.T / rows.shape[1]
    del centered
    scale = covariance.diagonal().clamp_min(1e-12).sqrt()
    correlation = covariance / (scale[:, None] * scale[None, :])
    eigenvalues = torch.linalg.eigvalsh(correlation.double()).flip(0).float() / channel_count
    return {
        "zero": torch.sort((rows == 0).float().mean(dim=1)).values,
        "variation": torch.sort(channel_std / channel_mean.abs().clamp_min(1e-6)).values,
        "eigen": eigenvalues,
        "global_zero": float((rows == 0).float().mean()),
        "global_negative": float((rows < 0).float().mean()),
        "mean_over_std": float(rows.mean() / rows.std()),
    }


def compare_fingerprints(candidate_print, target_print, top_eigenvalues=32):
    # Returns total, zero, variation and eigen distances (0 means identical distributions)
    zero_distance = float((candidate_print["zero"] - target_print["zero"]).abs().mean())
    candidate_variation = candidate_print["variation"].clamp(1e-3, 1e3).log()
    target_variation = target_print["variation"].clamp(1e-3, 1e3).log()
    variation_distance = float((candidate_variation - target_variation).abs().mean())
    candidate_eigen = candidate_print["eigen"][:top_eigenvalues].clamp_min(1e-6).log()
    target_eigen = target_print["eigen"][:top_eigenvalues].clamp_min(1e-6).log()
    eigen_distance = float((candidate_eigen - target_eigen).abs().mean())
    total = zero_distance + variation_distance + eigen_distance
    return total, zero_distance, variation_distance, eigen_distance
