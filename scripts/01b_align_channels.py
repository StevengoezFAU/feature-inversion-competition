"""Step 1b: when no public encoder matches, align the closest one (the surrogate) channel by channel."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_inversion.alignment import run_alignment  # noqa: E402
from feature_inversion.config import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Align the surrogate encoder channels to the competition features")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config, smoke_test=arguments.smoke_test)
    run_alignment(config)


if __name__ == "__main__":
    main()
