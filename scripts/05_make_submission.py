"""Step 5: check the PNG files and build submission.zip."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.submission import run_submission  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Check the reconstructions and build the submission zip")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config, smoke_test=arguments.smoke_test)
    zip_path = run_submission(config)
    if zip_path is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
