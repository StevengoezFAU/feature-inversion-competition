"""Check the reconstructed PNG files and pack them into the submission zip."""

import os
import zipfile

from PIL import Image

from feature_inversion.data import IMAGE_SIZE, sample_name_from_path, select_submission_feature_paths
from feature_inversion.paths import reconstruction_directory, submission_zip_path

SHOWN_PROBLEMS = 10


def check_png(png_path):
    try:
        with Image.open(png_path) as image:
            image.load()
            return image.size == (IMAGE_SIZE, IMAGE_SIZE) and image.mode == "RGB"
    except Exception:
        return False


def run_submission(config):
    feature_paths = select_submission_feature_paths(config)
    images_directory = reconstruction_directory(config)
    missing_names = []
    invalid_names = []
    for feature_path in feature_paths:
        sample_name = sample_name_from_path(feature_path)
        png_path = os.path.join(images_directory, sample_name + ".png")
        if not os.path.exists(png_path):
            missing_names.append(sample_name)
        elif not check_png(png_path):
            invalid_names.append(sample_name)

    print("Expected images:", len(feature_paths), "| missing:", len(missing_names), "| invalid:", len(invalid_names))
    if len(missing_names) > 0 or len(invalid_names) > 0:
        if len(missing_names) > 0:
            print("Missing (first ones):", missing_names[:SHOWN_PROBLEMS])
        if len(invalid_names) > 0:
            print("Invalid (first ones):", invalid_names[:SHOWN_PROBLEMS])
            print("Delete the invalid files before running the reconstruction again")
        print("Run scripts/04_reconstruct.py again, it only rebuilds what is missing")
        return None

    zip_path = submission_zip_path(config)
    temporary_path = zip_path + ".tmp"
    # PNG is already compressed, so the zip only stores the files
    with zipfile.ZipFile(temporary_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for feature_path in feature_paths:
            sample_name = sample_name_from_path(feature_path)
            png_path = os.path.join(images_directory, sample_name + ".png")
            archive.write(png_path, arcname="submission/" + sample_name + ".png")
    os.replace(temporary_path, zip_path)
    size_megabytes = os.path.getsize(zip_path) / 1024 ** 2
    print("Submission zip:", zip_path, "|", round(size_megabytes, 1), "MB |", len(feature_paths), "images")
    return zip_path
