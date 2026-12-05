"""Step 4: rebuild the 5000 competition images. Run it again to resume."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_inversion.config import load_config  # noqa: E402
from feature_inversion.reconstruction import run_reconstruction  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Reconstruct the competition images")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--start-index", type=int, default=None, help="First sample to process")
    parser.add_argument("--end-index", type=int, default=None, help="Sample where processing stops (exclusive)")
    arguments = parser.parse_args()
    config = load_config(arguments.config, smoke_test=arguments.smoke_test)
    run_reconstruction(config, arguments.start_index, arguments.end_index)


if __name__ == "__main__":
    main()
