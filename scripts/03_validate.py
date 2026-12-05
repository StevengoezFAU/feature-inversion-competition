"""Step 3: estimate LPIPS on held out reference images and pick the best setting."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.evaluation import run_validation  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Validate reconstruction settings on held out images")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config, smoke_test=arguments.smoke_test)
    run_validation(config)


if __name__ == "__main__":
    main()
