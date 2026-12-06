"""Where every stage reads and writes its files inside the output directory."""

import os


def output_directory(config):
    return config["paths"]["output_dir"]


def reference_split_path(config):
    return os.path.join(output_directory(config), "reference_split.json")


def environment_path(config):
    return os.path.join(output_directory(config), "environment.json")


def identification_directory(config):
    return os.path.join(output_directory(config), "identification")


def feature_profile_path(config):
    return os.path.join(identification_directory(config), "feature_profile.json")


def candidate_report_path(config):
    return os.path.join(identification_directory(config), "candidate_report.json")


def selected_encoder_path(config):
    return os.path.join(identification_directory(config), "selected_encoder.json")


def alignment_directory(config):
    return os.path.join(output_directory(config), "alignment")


def decoder_directory(config):
    return os.path.join(output_directory(config), "decoder")


def decoder_checkpoint_path(config):
    return os.path.join(decoder_directory(config), "decoder_checkpoint.pt")


def validation_directory(config):
    return os.path.join(output_directory(config), "validation")


def validation_report_path(config):
    return os.path.join(validation_directory(config), "validation_report.json")


def reconstruction_directory(config):
    return os.path.join(output_directory(config), "reconstructions")


def reconstruction_log_path(config):
    return os.path.join(output_directory(config), "reconstruction_log.csv")


def submission_zip_path(config):
    return os.path.join(output_directory(config), "submission.zip")
