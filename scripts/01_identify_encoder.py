"""Step 1: find which encoder produced the competition features."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.identification import run_identification  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Identify the encoder behind the competition features")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config, smoke_test=arguments.smoke_test)
    run_identification(config)


if __name__ == "__main__":
    main()
