"""Offline RL on data of which only part of the target-domain transitions is labeled.

Methods:
- pu (ours): the labeled data and the unlabeled transitions that the PU classifier (src/puorl/classifier) assigns to
  the target domain
- only_p (OLP): the labeled data only
- sharing_all: all data
- oracle: the target-domain data, with the true domains

python -m src.puorl.offlinerl.train --config_path=config/td3bc.yaml --method=pu --env_name=hopper \
    --data.shift=body_mass --data.positive_data_quality=medium_expert --data.negative_data_quality=random
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pyrallis
import torch
from tqdm import tqdm

from utils.config import TrainConfig
from utils.data import Transition, concat, load_data, make_env, normalize_rewards, sample, shuffle
from utils.evaluate import make_evaluation
from utils.results import run_name, save_result

from ..classifier.model import Classifier, classifier_path, classify
from .iql import IQL, create_iql_train_state
from .td3bc import TD3BC, create_td3bc_train_state

METHODS = ("pu", "only_p", "sharing_all", "oracle")


def select_data(positive: dict, negative: dict, config, classifier) -> dict:
    """Training data of the method. positive and negative are the target- and source-domain transitions; the first
    size * labeled_ratio target-domain transitions are labeled."""
    n_labeled = int(config.data.size * config.data.labeled_ratio)
    if config.method == "sharing_all":
        return concat(positive, negative)
    if config.method == "oracle":
        return positive
    labeled = {k: v[:n_labeled] for k, v in positive.items()}
    if config.method == "only_p":
        return labeled
    unlabeled = concat({k: v[n_labeled:] for k, v in positive.items()}, negative)
    is_target = classify(classifier, unlabeled)
    return shuffle(concat(labeled, {k: v[is_target] for k, v in unlabeled.items()}))


def to_transitions(data: dict, seed: int, normalize_state: bool):
    """Transition arrays in random order, with the actions clipped and, for TD3+BC, the observations normalized"""
    lim = 1 - 1e-5
    dataset = Transition(
        observations=jnp.array(data["observations"], dtype=jnp.float32),
        actions=jnp.array(np.clip(data["actions"], -lim, lim), dtype=jnp.float32),
        rewards=jnp.array(data["rewards"], dtype=jnp.float32),
        next_observations=jnp.array(data["next_observations"], dtype=jnp.float32),
        dones=jnp.array(data["terminals"], dtype=jnp.float32),
    )
    obs_mean, obs_std = 0, 1
    if normalize_state:
        obs_mean = dataset.observations.mean(0)
        obs_std = dataset.observations.std(0)
        dataset = dataset._replace(
            observations=(dataset.observations - obs_mean) / (obs_std + 1e-5),
            next_observations=(dataset.next_observations - obs_mean) / (obs_std + 1e-5),
        )
    _, rng_permute, _ = jax.random.split(jax.random.PRNGKey(seed), 3)
    perm = jax.random.permutation(rng_permute, len(dataset.observations))
    return jax.tree_util.tree_map(lambda x: x[perm], dataset), obs_mean, obs_std


@pyrallis.wrap()
def main(config: TrainConfig):
    assert config.method in METHODS, f"method must be one of {METHODS}"
    np.random.seed(config.seed)
    env = make_env(config.env_name, config.data.positive_data_quality)
    if config.algorithm == "td3bc":
        algo, create_train_state, algo_config = TD3BC, create_td3bc_train_state, config.td3bc
    else:
        algo, create_train_state, algo_config = IQL, create_iql_train_state, config.iql

    classifier = None
    if config.method == "pu":
        input_dim = env.observation_space.shape[0] * 2 + env.action_space.shape[0]
        classifier = Classifier(input_dim, config.classifier_hidden_dims)
        classifier.load_state_dict(torch.load(classifier_path(config.env_name, config.data), weights_only=True))

    normalize = None
    if algo_config.normalize_reward:
        normalize = partial(
            normalize_rewards,
            target_only=config.method in ("only_p", "oracle"),
            classify=partial(classify, classifier, batch_size=100000) if config.method == "pu" else None,
        )
    positive, negative = load_data(config.env_name, config.data, normalize)
    positive, negative = sample(positive, negative, config.data)
    data = select_data(positive, negative, config, classifier)
    dataset, obs_mean, obs_std = to_transitions(data, config.seed, algo_config.normalize_state)
    print(f"{config.method}: {len(dataset.observations)} transitions")
    evaluate = make_evaluation(env, config, obs_mean, obs_std, algo.get_action)

    rng = jax.random.PRNGKey(config.seed)
    rng, subkey = jax.random.split(rng)
    rngs = jax.random.split(subkey, config.n_seeds)
    example = jax.tree_util.tree_map(lambda x: x[0], dataset)
    train_state = jax.vmap(create_train_state, in_axes=(0, None, None, None))(
        rngs, example.observations, example.actions, algo_config
    )
    update = jax.jit(jax.vmap(algo.update_n_times, in_axes=(0, None, 0, None)), static_argnums=(3,))

    num_steps = config.max_steps // algo_config.n_jitted_updates
    eval_interval = config.eval_interval // algo_config.n_jitted_updates
    eval_returns = []
    for step in tqdm(range(num_steps)):
        rng, subkey = jax.random.split(rng)
        rngs = jax.random.split(subkey, config.n_seeds)
        train_state, _ = update(train_state, dataset, rngs, algo_config)
        if step % eval_interval == 0:
            eval_returns.append(evaluate(train_state))
            print(f"step {step * algo_config.n_jitted_updates}: normalized return {eval_returns[-1]}")
    final_return = evaluate(train_state)
    print(f"final normalized return {final_return}, mean {np.mean(final_return):.2f}")
    save_result(
        config,
        run_name(config),
        {
            "eval_steps": [i * config.eval_interval for i in range(len(eval_returns))],
            "normalized_eval_returns": eval_returns,
            "normalized_final_return": final_return,
        },
    )


if __name__ == "__main__":
    main()
