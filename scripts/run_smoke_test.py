"""Run every stage on a handful of images to catch errors in a few minutes."""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_inversion.alignment import run_alignment  # noqa: E402
from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.data import list_feature_files  # noqa: E402
from feature_inversion.decoder import run_decoder_training  # noqa: E402
from feature_inversion.download import prepare_reference_images  # noqa: E402
from feature_inversion.evaluation import run_validation  # noqa: E402
from feature_inversion.identification import run_identification  # noqa: E402
from feature_inversion.reconstruction import run_reconstruction  # noqa: E402
from feature_inversion.submission import run_submission  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Run the whole pipeline on a few images")
    parser.add_argument("--config", default="configs/default.yaml")
    arguments = parser.parse_args()
    config = load_config(arguments.config, smoke_test=True)
    output_directory = config["paths"]["output_dir"]
    # Start clean so every stage really runs (only the smoke test folder, whose name always ends in _smoke)
    if output_directory.rstrip("/").endswith("_smoke") and os.path.isdir(output_directory):
        shutil.rmtree(output_directory)
        print("Previous smoke test results removed")
    print("Smoke test results go to", output_directory)
    print("Competition feature files:", len(list_feature_files(config)))

    print("")
    print("Stage 0: reference split")
    prepare_reference_images(config)
    print("")
    print("Stage 1: identification")
    run_identification(config)
    print("")
    print("Stage 1b: channel alignment of the surrogate")
    run_alignment(config)
    print("")
    print("Stage 2: decoder training")
    run_decoder_training(config)
    print("")
    print("Stage 3: validation")
    run_validation(config)
    print("")
    print("Stage 4: reconstruction")
    run_reconstruction(config)
    print("")
    print("Stage 5: submission")
    zip_path = run_submission(config)
    if zip_path is None:
        sys.exit(1)
    print("")
    print("Smoke test passed: every stage ran. The numbers mean nothing here, only that the code works.")


if __name__ == "__main__":
    main()
