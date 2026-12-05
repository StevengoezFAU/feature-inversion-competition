"""Download and unpack the competition features and the reference images."""

import os
import shutil
import subprocess
import tarfile
import zipfile
from urllib.parse import urlparse

import requests

from feature_inversion.data import count_feature_files, create_reference_split, find_features_directory
from feature_inversion.utils import ensure_directory

EXPECTED_SAMPLE_COUNT = 5000
MINIMUM_ARCHIVE_BYTES = 100 * 1024 * 1024
CHUNK_BYTES = 8 * 1024 * 1024
REPORT_EVERY_BYTES = 500 * 1024 * 1024
SEVEN_ZIP_SIGNATURE = b"7z\xbc\xaf\x27\x1c"


def build_sharepoint_download_urls(share_url):
    # Two ways of asking SharePoint for the raw file behind a sharing link
    download_urls = []
    if "?" in share_url:
        download_urls.append(share_url + "&download=1")
    else:
        download_urls.append(share_url + "?download=1")
    parsed_url = urlparse(share_url)
    path_parts = parsed_url.path.strip("/").split("/")
    if "personal" in path_parts:
        personal_position = path_parts.index("personal")
        if personal_position + 2 < len(path_parts):
            user_folder = path_parts[personal_position + 1]
            share_token = path_parts[personal_position + 2]
            download_urls.append(
                f"{parsed_url.scheme}://{parsed_url.netloc}/personal/{user_folder}"
                f"/_layouts/15/download.aspx?share={share_token}"
            )
    return download_urls


def download_file(url, destination_path):
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, stream=True, allow_redirects=True, timeout=60, headers=headers)
    if response.status_code != 200:
        print("Download failed with HTTP status", response.status_code)
        return False
    content_type = response.headers.get("Content-Type", "")
    if "text/html" in content_type:
        print("Got a web page instead of the file (probably a sign in page)")
        return False
    total_bytes = int(response.headers.get("Content-Length", 0))
    if total_bytes > 0:
        print("File size:", round(total_bytes / 1024 ** 3, 2), "GB")
    temporary_path = destination_path + ".part"
    downloaded_bytes = 0
    next_report = REPORT_EVERY_BYTES
    with open(temporary_path, "wb") as output_file:
        for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
            if chunk:
                output_file.write(chunk)
                downloaded_bytes += len(chunk)
                if downloaded_bytes >= next_report:
                    print("Downloaded", round(downloaded_bytes / 1024 ** 3, 2), "GB")
                    next_report += REPORT_EVERY_BYTES
    if total_bytes > 0 and downloaded_bytes != total_bytes:
        print("Download incomplete:", downloaded_bytes, "of", total_bytes, "bytes")
        os.remove(temporary_path)
        return False
    if downloaded_bytes < MINIMUM_ARCHIVE_BYTES:
        print("Downloaded file is too small to be the features archive:", downloaded_bytes, "bytes")
        os.remove(temporary_path)
        return False
    os.replace(temporary_path, destination_path)
    return True


def is_seven_zip(archive_path):
    with open(archive_path, "rb") as archive_file:
        return archive_file.read(6) == SEVEN_ZIP_SIGNATURE


def extract_archive(archive_path, destination_directory):
    ensure_directory(destination_directory)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(destination_directory)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as archive:
            if hasattr(tarfile, "data_filter"):
                archive.extractall(destination_directory, filter="data")
            else:
                archive.extractall(destination_directory)
    elif is_seven_zip(archive_path):
        if shutil.which("7z") is None:
            raise RuntimeError("The archive is 7z. Install 7-Zip first: apt-get install -y p7zip-full")
        subprocess.run(["7z", "x", "-y", "-o" + destination_directory, archive_path], check=True)
    else:
        raise ValueError("Unknown archive format: " + archive_path)


def print_manual_download_instructions(archive_path):
    print("")
    print("The automatic download did not work. Do this instead:")
    print("1. Open the features link from the competition page in your browser and sign in with your FAU account.")
    print("2. Download the file and upload it to Google Drive, for example MyDrive/feature_inversion/features_archive")
    print("3. Run this script again with --features-archive pointing to that file, for example:")
    print("   python scripts/00_download_data.py --config configs/colab.yaml "
          "--features-archive /content/drive/MyDrive/feature_inversion/features_archive")
    print("The archive would have been saved to:", archive_path)


def prepare_features(config, archive_path_override=None):
    features_root = config["paths"]["features_dir"]
    existing_directory = find_features_directory(features_root)
    if existing_directory is not None:
        existing_count = count_feature_files(existing_directory)
        if existing_count >= EXPECTED_SAMPLE_COUNT:
            print("Features already on disk:", existing_count, "files in", existing_directory)
            return existing_directory

    archive_path = config["paths"]["features_archive_path"]
    if archive_path_override:
        archive_path = archive_path_override
    downloaded_in_this_run = False
    if os.path.exists(archive_path) and os.path.getsize(archive_path) > MINIMUM_ARCHIVE_BYTES:
        print("Using the archive already on disk:", archive_path)
    else:
        if archive_path_override:
            raise FileNotFoundError("Archive not found: " + archive_path)
        ensure_directory(os.path.dirname(archive_path))
        success = False
        for url in build_sharepoint_download_urls(config["download"]["features_url"]):
            print("Downloading features from:", url)
            if download_file(url, archive_path):
                success = True
                break
        if not success:
            print_manual_download_instructions(archive_path)
            raise SystemExit(1)
        downloaded_in_this_run = True

    print("Extracting", archive_path, "into", features_root, "(this takes a few minutes)")
    extract_archive(archive_path, features_root)
    features_directory = find_features_directory(features_root)
    feature_count = 0
    if features_directory is not None:
        feature_count = count_feature_files(features_directory)
    print("Feature files found:", feature_count, "in", features_directory)
    if feature_count < EXPECTED_SAMPLE_COUNT:
        print("Warning: expected", EXPECTED_SAMPLE_COUNT, "feature files")
    if downloaded_in_this_run and config["download"]["delete_archive_after_extract"]:
        os.remove(archive_path)
        print("Deleted the archive to free disk space")
    return features_directory


def prepare_reference_images(config):
    import kagglehub

    dataset_handle = config["download"]["kaggle_dataset"]
    print("Downloading reference images from Kaggle:", dataset_handle)
    try:
        dataset_root = kagglehub.dataset_download(dataset_handle)
    except Exception:
        print("Kaggle download failed. If it asks for credentials, create an API token at")
        print("kaggle.com > Settings > API > Create New Token, then in Colab add the secrets")
        print("KAGGLE_USERNAME and KAGGLE_KEY (key icon on the left bar) and run again.")
        raise
    print("Reference images are in:", dataset_root)
    return create_reference_split(config, dataset_root)
