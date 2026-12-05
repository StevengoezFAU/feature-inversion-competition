"""Reading the competition features and the reference images."""

import os
import random

import numpy as np
import torch
from PIL import Image

from feature_inversion.paths import reference_split_path
from feature_inversion.utils import load_json, save_json

FEATURE_SHAPE = (256, 64, 64)
IMAGE_SIZE = 256
FLOAT16_MAXIMUM = 65504.0
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def is_feature_file(file_name):
    return file_name.startswith("sample") and file_name.endswith(".npy")


def count_feature_files(directory_path):
    count = 0
    for file_name in os.listdir(directory_path):
        if is_feature_file(file_name):
            count += 1
    return count


def find_features_directory(root_directory):
    # The archive can unpack into nested folders, so pick the folder holding the most sample files
    if root_directory is None or not os.path.isdir(root_directory):
        return None
    best_directory = None
    best_count = 0
    for current_directory, directory_names, file_names in os.walk(root_directory):
        count = 0
        for file_name in file_names:
            if is_feature_file(file_name):
                count += 1
        if count > best_count:
            best_count = count
            best_directory = current_directory
    return best_directory


def list_feature_files(config):
    features_directory = find_features_directory(config["paths"]["features_dir"])
    if features_directory is None:
        raise FileNotFoundError(
            "No sample*.npy files under " + str(config["paths"]["features_dir"])
            + ". Run scripts/00_download_data.py first."
        )
    feature_paths = []
    for file_name in sorted(os.listdir(features_directory)):
        if is_feature_file(file_name):
            feature_paths.append(os.path.join(features_directory, file_name))
    return feature_paths


def select_submission_feature_paths(config):
    feature_paths = list_feature_files(config)
    sample_limit = config["reconstruction"].get("sample_limit")
    if sample_limit:
        feature_paths = feature_paths[:int(sample_limit)]
    return feature_paths


def sample_name_from_path(feature_path):
    return os.path.splitext(os.path.basename(feature_path))[0]


def load_feature_batch(feature_paths):
    arrays = []
    for feature_path in feature_paths:
        array = np.load(feature_path)
        if array.shape != FEATURE_SHAPE:
            raise ValueError("Unexpected shape " + str(array.shape) + " in " + feature_path)
        arrays.append(array.astype(np.float32))
    batch = torch.from_numpy(np.stack(arrays))
    non_finite_count = int((~torch.isfinite(batch)).sum())
    if non_finite_count > 0:
        print("Warning:", non_finite_count, "non finite values replaced in the loaded features")
        batch = torch.nan_to_num(batch, nan=0.0, posinf=FLOAT16_MAXIMUM, neginf=-FLOAT16_MAXIMUM)
    return batch


def round_to_float16(features):
    # The competition features were stored as float16, so our own features get the same rounding
    return features.float().clamp(-FLOAT16_MAXIMUM, FLOAT16_MAXIMUM).half().float()


def load_reference_image(image_path, image_size=IMAGE_SIZE):
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    if width != image_size or height != image_size:
        # Resize the short side to image_size, then center crop
        scale = image_size / min(width, height)
        new_width = max(image_size, round(width * scale))
        new_height = max(image_size, round(height * scale))
        image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
        left = (new_width - image_size) // 2
        top = (new_height - image_size) // 2
        image = image.crop((left, top, left + image_size, top + image_size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def load_reference_batch(image_paths, image_size=IMAGE_SIZE):
    images = []
    for image_path in image_paths:
        images.append(load_reference_image(image_path, image_size))
    return torch.stack(images)


class ReferenceImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, image_size=IMAGE_SIZE, horizontal_flip=False):
        self.image_paths = image_paths
        self.image_size = image_size
        self.horizontal_flip = horizontal_flip

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, position):
        image = load_reference_image(self.image_paths[position], self.image_size)
        if self.horizontal_flip and random.random() < 0.5:
            image = torch.flip(image, dims=[2])
        return image


def list_image_files(root_directory):
    relative_paths = []
    for current_directory, directory_names, file_names in os.walk(root_directory):
        for file_name in file_names:
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                full_path = os.path.join(current_directory, file_name)
                relative_paths.append(os.path.relpath(full_path, root_directory))
    relative_paths.sort()
    return relative_paths


def create_reference_split(config, dataset_root):
    settings = config["download"]
    validation_count = int(settings["validation_image_count"])
    training_count = int(settings["training_image_count"])
    print("Listing reference images in", dataset_root)
    relative_paths = list_image_files(dataset_root)
    print("Reference images found:", len(relative_paths))
    if len(relative_paths) < validation_count + 1:
        raise ValueError("Not enough reference images in " + dataset_root)
    # Same seed, same split, in every session
    random.Random(config["seed"]).shuffle(relative_paths)
    validation_paths = relative_paths[:validation_count]
    training_paths = relative_paths[validation_count:validation_count + training_count]
    split = {"root": dataset_root, "validation": validation_paths, "training": training_paths}
    save_json(split, reference_split_path(config))
    print("Reference split saved:", len(training_paths), "training,", len(validation_paths), "validation")
    return split


def read_reference_split(config):
    split_path = reference_split_path(config)
    if not os.path.exists(split_path):
        raise FileNotFoundError("Missing " + split_path + ". Run scripts/00_download_data.py first.")
    split = load_json(split_path)
    root = split["root"]
    if not os.path.isdir(root):
        raise FileNotFoundError(
            "Reference images are not on disk in this session (" + root
            + "). Run scripts/00_download_data.py again."
        )
    training_paths = []
    for relative_path in split["training"]:
        training_paths.append(os.path.join(root, relative_path))
    validation_paths = []
    for relative_path in split["validation"]:
        validation_paths.append(os.path.join(root, relative_path))
    return training_paths, validation_paths
