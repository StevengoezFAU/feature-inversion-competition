"""Image quality metrics: LPIPS (the competition metric) and PSNR."""

import torch


def build_lpips_network(network_name, device):
    import lpips

    network = lpips.LPIPS(net=network_name, verbose=False).to(device)
    network.eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return network


def lpips_distance(lpips_network, images, references):
    # Both inputs in [0, 1]; normalize=True maps them to [-1, 1] inside LPIPS
    with torch.no_grad():
        distances = lpips_network(images.float(), references.float(), normalize=True)
    return distances.flatten()


def peak_signal_to_noise_ratio(images, references):
    mean_squared_error = (images.float() - references.float()).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mean_squared_error)
