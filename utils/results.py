import dataclasses
import json
import os


def run_name(config) -> str:
    """e.g. td3bc_pu_hopper_body_mass_medium_expert_vs_random_pr0.3_lr0.01_seed0"""
    data = config.data
    return (
        f"{config.algorithm}_{config.method}_{config.env_name}_{data.shift}_"
        f"{data.positive_data_quality}_vs_{data.negative_data_quality}_"
        f"pr{data.positive_ratio}_lr{data.labeled_ratio}_seed{config.seed}"
    )


def save_result(config, name: str, result: dict) -> None:
    os.makedirs(config.result_dir, exist_ok=True)
    path = os.path.join(config.result_dir, name + ".json")
    with open(path, "w") as f:
        json.dump({"config": dataclasses.asdict(config), **result}, f, indent=2)
    print(f"saved {path}")
