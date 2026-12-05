"""Small helpers shared by every stage: seeds, device, files, images and timing."""

import csv
import json
import os
import platform
import random
from importlib import metadata

import numpy as np
import torch
from PIL import Image


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device_name):
    if device_name == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        else:
            device_name = "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("Device:", torch.cuda.get_device_name(0))
    else:
        print("Device: cpu (no GPU found, this will be very slow)")
    return device


def ensure_directory(directory_path):
    os.makedirs(directory_path, exist_ok=True)
    return directory_path


def save_json(data, path):
    ensure_directory(os.path.dirname(path))
    temporary_path = path + ".tmp"
    with open(temporary_path, "w") as json_file:
        json.dump(data, json_file, indent=2)
    os.replace(temporary_path, path)


def load_json(path):
    with open(path, "r") as json_file:
        return json.load(json_file)


def append_csv_rows(path, header, rows):
    ensure_directory(os.path.dirname(path))
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def tensor_to_uint8_array(image_tensor):
    # (3, H, W) in [0, 1] -> (H, W, 3) uint8
    image_tensor = image_tensor.detach().float().clamp(0, 1)
    image_tensor = (image_tensor * 255).round().to(torch.uint8)
    return image_tensor.permute(1, 2, 0).cpu().numpy()


def quantize_to_uint8(images):
    # Same rounding the PNG files get, so validation scores match the submission
    return (images.clamp(0, 1) * 255).round() / 255


def save_png(image_tensor, path):
    image = Image.fromarray(tensor_to_uint8_array(image_tensor))
    temporary_path = path + ".tmp"
    image.save(temporary_path, format="PNG")
    os.replace(temporary_path, path)


def save_image_grid(image_rows, path):
    # image_rows is a list of (N, 3, H, W) tensors, one row of the grid each
    row_count = len(image_rows)
    column_count = image_rows[0].shape[0]
    height = image_rows[0].shape[2]
    width = image_rows[0].shape[3]
    canvas = Image.new("RGB", (column_count * width, row_count * height))
    for row_position in range(row_count):
        for column_position in range(min(column_count, image_rows[row_position].shape[0])):
            array = tensor_to_uint8_array(image_rows[row_position][column_position])
            canvas.paste(Image.fromarray(array), (column_position * width, row_position * height))
    ensure_directory(os.path.dirname(path))
    canvas.save(path)


def format_duration(seconds):
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remaining_seconds = seconds % 60
    return f"{hours}h {minutes:02d}m {remaining_seconds:02d}s"


def package_version(package_name):
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "not installed"


def record_environment(path):
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": None,
    }
    if torch.cuda.is_available():
        environment["gpu"] = torch.cuda.get_device_name(0)
    package_names = ["torchvision", "numpy", "pillow", "lpips", "diffusers", "timm", "kagglehub"]
    for package_name in package_names:
        environment[package_name] = package_version(package_name)
    save_json(environment, path)
    return environment
