"""Step 0: download the competition features and the reference images."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.download import prepare_features, prepare_reference_images  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Download the competition features and the reference images")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--features-archive", default=None, help="Use an archive you downloaded by hand")
    parser.add_argument("--skip-features", action="store_true")
    parser.add_argument("--skip-reference", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    if not arguments.skip_features:
        prepare_features(config, arguments.features_archive)
    if not arguments.skip_reference:
        prepare_reference_images(config)
    print("Data ready")


if __name__ == "__main__":
    main()
