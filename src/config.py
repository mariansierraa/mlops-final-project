import os
import yaml


def get_config():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(root, "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    for key in ["raw_path", "processed_path"]:
        if not os.path.isabs(config["data"][key]):
            config["data"][key] = os.path.join(root, config["data"][key])
    return config
