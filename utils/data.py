"""Data of the target domain (positive) and the source domain (negative)."""

import os
from typing import NamedTuple

import d4rl
import gym
import h5py
import jax.numpy as jnp
import numpy as np

KEYS = ("observations", "actions", "rewards", "next_observations", "terminals")
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")


class Transition(NamedTuple):
    observations: jnp.ndarray
    actions: jnp.ndarray
    rewards: jnp.ndarray
    next_observations: jnp.ndarray
    dones: jnp.ndarray


def make_env(env_name: str, quality: str) -> gym.Env:
    """D4RL environment of the target domain, e.g. hopper-medium-expert-v2"""
    return gym.make(f"{env_name}-{quality.replace('_', '-')}-v2")


def read_hdf5(env_name: str, shift: str, quality: str) -> dict:
    with h5py.File(os.path.join(DATASET_DIR, env_name, shift, f"{quality}.hdf5"), "r") as f:
        return {k: np.array(f[k]) for k in KEYS}


def load_data(env_name: str, data, normalize=None):
    """Target-domain data (the D4RL dataset) and source-domain data of the shift, as dicts of arrays.

    body_mass: data collected with a changed body mass.
    mixture: body-mass and joint-noise data; a random subset of both, of the size of the body-mass data.
    halfcheetah_vs_walker2d: the target domain is HalfCheetah and the source domain is Walker2d (D4RL data).

    normalize (optional): applied to (positive, negative) before the mixture subset is taken, e.g. normalize_rewards.
    """
    positive = d4rl.qlearning_dataset(make_env(env_name, data.positive_data_quality))
    if data.shift == "body_mass":
        negative = read_hdf5(env_name, "body_mass", data.negative_data_quality)
    elif data.shift == "mixture":
        body_mass = read_hdf5(env_name, "body_mass", data.negative_data_quality)
        joint_noise = read_hdf5(env_name, "joint_noise", data.negative_data_quality)
        negative = {k: np.concatenate([body_mass[k], joint_noise[k]]) for k in KEYS}
    elif data.shift == "halfcheetah_vs_walker2d":
        assert env_name == "halfcheetah", "the target domain of halfcheetah_vs_walker2d is halfcheetah"
        negative = d4rl.qlearning_dataset(make_env("walker2d", data.negative_data_quality))
    else:
        raise ValueError(f"unknown shift: {data.shift}")
    if normalize is not None:
        positive, negative = normalize(positive, negative)
    if data.shift == "mixture":
        negative = shuffle(negative)
        negative = {k: v[: len(body_mass["observations"])] for k, v in negative.items()}
    return positive, negative


def shuffle(data: dict) -> dict:
    """the transitions in random order (numpy's global random state)"""
    indices = np.arange(len(data["observations"]))
    np.random.shuffle(indices)
    return {k: np.array(v)[indices] for k, v in data.items() if k in KEYS}


def sample(positive: dict, negative: dict, data):
    """size * positive_ratio target-domain transitions and the rest source-domain transitions, chosen at random"""
    positive, negative = shuffle(positive), shuffle(negative)
    n_positive = int(data.size * data.positive_ratio)
    n_negative = data.size - n_positive
    return {k: v[:n_positive] for k, v in positive.items()}, {k: v[:n_negative] for k, v in negative.items()}


def concat(*datasets: dict) -> dict:
    return {k: np.concatenate([d[k] for d in datasets]) for k in KEYS}


def clip_actions(data: dict, eps: float = 1e-5) -> dict:
    lim = 1 - eps
    data["actions"] = np.clip(data["actions"], -lim, lim)
    return data


def episode_ends(data: dict) -> np.ndarray:
    """True at the last transition of each episode: a terminal transition, or one that the next transition does not
    continue"""
    gaps = np.linalg.norm(data["observations"][1:] - data["next_observations"][:-1], axis=1) > 1e-6
    ends = gaps | (data["terminals"][:-1] == 1.0)
    return np.append(ends, True)


def episode_returns(data: dict, is_target=None) -> list:
    """Returns of the episodes of data. With is_target (an array of bools, one per transition), only the episodes most
    of whose transitions are True."""
    if is_target is None:
        is_target = np.ones(len(data["rewards"]), dtype=bool)
    returns = []
    ret, n, n_target = 0, 0, 0
    for r, end, target in zip(data["rewards"], episode_ends(data), is_target):
        ret += r
        n += 1
        n_target += int(target)
        if end:
            if 2 * n_target > n:
                returns.append(ret)
            ret, n, n_target = 0, 0, 0
    return returns


def normalize_rewards(positive: dict, negative: dict, target_only: bool = False, classify=None):
    """Reward normalization of IQL. The actions are clipped to [-1 + 1e-5, 1 - 1e-5], and the rewards of both datasets
    are divided by (max - min) / 1000 of the returns of the episodes
    - of the target-domain data if target_only (methods that train on target-domain data only),
    - that the PU classifier assigns to the target domain if classify (data -> array of bools, True = target domain),
    - of both datasets otherwise.
    """
    clip_actions(positive)
    clip_actions(negative)
    if target_only:
        returns = episode_returns(positive)
    elif classify is not None:
        returns = episode_returns(positive, classify(positive)) + episode_returns(negative, classify(negative))
    else:
        returns = episode_returns(positive) + episode_returns(negative)
    scale = (max(returns) - min(returns)) / 1000
    for d in (positive, negative):
        d["rewards"] = np.array(d["rewards"]) / scale
    return positive, negative
