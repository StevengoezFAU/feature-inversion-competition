"""Configuration loading: YAML files, base config inheritance and smoke test overrides."""

import copy
import os

import yaml

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH_KEYS = ["features_dir", "features_archive_path", "output_dir"]


def merge_dictionaries(base_dictionary, override_dictionary):
    merged_dictionary = copy.deepcopy(base_dictionary)
    for key in override_dictionary:
        override_value = override_dictionary[key]
        base_value = merged_dictionary.get(key)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            merged_dictionary[key] = merge_dictionaries(base_value, override_value)
        else:
            merged_dictionary[key] = copy.deepcopy(override_value)
    return merged_dictionary


def find_config_file(config_path):
    if os.path.exists(config_path):
        return os.path.abspath(config_path)
    repository_path = os.path.join(REPOSITORY_ROOT, config_path)
    if os.path.exists(repository_path):
        return repository_path
    raise FileNotFoundError("Config file not found: " + config_path)


def read_config_file(config_path):
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)
    if config is None:
        config = {}
    if "base_config" in config:
        base_path = os.path.join(os.path.dirname(config_path), config["base_config"])
        base_config = read_config_file(base_path)
        config = merge_dictionaries(base_config, config)
        del config["base_config"]
    return config


def resolve_path(path):
    if path is None:
        return None
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path
    return os.path.join(REPOSITORY_ROOT, path)


def load_config(config_path, smoke_test=False):
    config = read_config_file(find_config_file(config_path))
    smoke_test_overrides = config.pop("smoke_test_overrides", {})
    if smoke_test:
        config = merge_dictionaries(config, smoke_test_overrides)
        # Smoke test results never mix with the real results
        config["paths"]["output_dir"] = config["paths"]["output_dir"].rstrip("/") + "_smoke"
    for key in PATH_KEYS:
        config["paths"][key] = resolve_path(config["paths"].get(key))
    config["smoke_test"] = smoke_test
    return config
