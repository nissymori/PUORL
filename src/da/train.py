"""Domain adaptation baselines (DARA, IGDF): the labeled data is used as target-domain data and the unlabeled data
as source-domain data.

python -m src.da.train --config_path=config/td3bc.yaml --method=dara --env_name=hopper \
    --data.shift=body_mass --data.positive_data_quality=medium_expert --data.negative_data_quality=random
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pyrallis
from tqdm import tqdm

from utils.config import TrainConfig
from utils.data import concat, load_data, make_env, normalize_rewards, sample
from utils.evaluate import make_evaluation
from utils.results import run_name, save_result

from .dara import IQLDARA, TD3BCDARA, classifier_accuracy, update_classifier_n_times
from .igdf import IQLIGDF, TD3BCIGDF, update_info_n_times

ALGOS = {("td3bc", "dara"): TD3BCDARA, ("iql", "dara"): IQLDARA, ("td3bc", "igdf"): TD3BCIGDF, ("iql", "igdf"): IQLIGDF}


class LabeledTransition(NamedTuple):
    observations: jnp.ndarray
    actions: jnp.ndarray
    rewards: jnp.ndarray
    next_observations: jnp.ndarray
    dones: jnp.ndarray
    labels: jnp.ndarray  # true domain: 1 = target, 0 = source (used only to evaluate the classifiers)


def make_datasets(positive: dict, negative: dict, config, normalize_state: bool):
    """Labeled data (the first size * labeled_ratio target-domain transitions) and unlabeled data (the others, in
    random order), with the observations normalized over both for TD3+BC"""
    n_labeled = int(config.data.size * config.data.labeled_ratio)
    labeled = {k: v[:n_labeled] for k, v in positive.items()}
    labeled["labels"] = np.ones(n_labeled)
    unlabeled = concat(negative, {k: v[n_labeled:] for k, v in positive.items()})
    unlabeled["labels"] = np.concatenate([np.zeros(len(negative["observations"])), np.ones(len(positive["observations"]) - n_labeled)])
    perm = np.random.RandomState(config.seed).permutation(len(unlabeled["labels"]))
    unlabeled = {k: v[perm] for k, v in unlabeled.items()}
    obs_mean, obs_std = 0, 1
    if normalize_state:
        all_obs = np.concatenate([labeled["observations"], unlabeled["observations"]])
        obs_mean, obs_std = all_obs.mean(0), all_obs.std(0)
        for d in (labeled, unlabeled):
            d["observations"] = (d["observations"] - obs_mean) / obs_std
            d["next_observations"] = (d["next_observations"] - obs_mean) / obs_std
    lim = 1 - 1e-5
    datasets = [
        LabeledTransition(
            observations=d["observations"],
            actions=np.clip(d["actions"], -lim, lim),
            rewards=d["rewards"],
            next_observations=d["next_observations"],
            dones=d["terminals"],
            labels=d["labels"],
        )
        for d in (labeled, unlabeled)
    ]
    return jax.device_put(datasets[0]), jax.device_put(datasets[1]), obs_mean, obs_std


def train_classifier(train_state, labeled, unlabeled, rng, config, algo_config):
    """DARA: domain classifiers trained on the labeled data (target) and 80% of the unlabeled data (source); their
    accuracy on the other 20% of the unlabeled data, with the true domains"""
    n_train = int(unlabeled.labels.shape[0] * 0.8)
    train_unlabeled = jax.tree_util.tree_map(lambda x: x[:n_train], unlabeled)
    eval_unlabeled = jax.tree_util.tree_map(lambda x: x[n_train:], unlabeled)
    update = jax.jit(jax.vmap(update_classifier_n_times, in_axes=(0, None, None, 0, None)), static_argnums=(4,))
    accuracy = jax.jit(jax.vmap(classifier_accuracy, in_axes=(0, None)))
    for step in tqdm(range(config.dara.classifier_steps // algo_config.n_jitted_updates)):
        rng, subkey = jax.random.split(rng)
        rngs = jax.random.split(subkey, config.n_seeds)
        train_state, loss = update(train_state, train_unlabeled, labeled, rngs, algo_config)
        if step % 100 == 0:
            rng, _ = jax.random.split(rng)
            batch = jax.tree_util.tree_map(lambda x: x[: algo_config.batch_size], eval_unlabeled)
            sa_accuracy, sas_accuracy = accuracy(train_state, batch)
            print(f"step {step}: loss {loss}, accuracy (s, a) {sa_accuracy}, (s, a, s') {sas_accuracy}")
    n_batches = len(eval_unlabeled.observations) // algo_config.batch_size
    sa_accuracy, sas_accuracy = np.zeros(config.n_seeds), np.zeros(config.n_seeds)
    for i in range(n_batches):
        batch = jax.tree_util.tree_map(
            lambda x: x[i * algo_config.batch_size : (i + 1) * algo_config.batch_size], eval_unlabeled
        )
        sa, sas = accuracy(train_state, batch)
        sa_accuracy, sas_accuracy = sa_accuracy + sa, sas_accuracy + sas
    result = {"classifier_accuracy_sa": (sa_accuracy / n_batches).tolist(), "classifier_accuracy_sas": (sas_accuracy / n_batches).tolist()}
    print(result)
    return train_state, rng, result


def train_info(train_state, labeled, unlabeled, rng, config, algo_config):
    """IGDF: contrastive model trained on the labeled data (target) and 80% of the unlabeled data (source)"""
    n_train = int(unlabeled.labels.shape[0] * 0.8)
    train_unlabeled = jax.tree_util.tree_map(lambda x: x[:n_train], unlabeled)
    update = jax.jit(jax.vmap(update_info_n_times, in_axes=(0, None, None, 0, None, None)), static_argnums=(4, 5))
    for step in tqdm(range(config.igdf.info_steps // algo_config.n_jitted_updates)):
        rng, subkey = jax.random.split(rng)
        rngs = jax.random.split(subkey, config.n_seeds)
        train_state, loss = update(train_state, train_unlabeled, labeled, rngs, algo_config, config.igdf)
        if step % 100 == 0:
            print(f"step {step}: loss {loss}")
    return train_state, rng, {}


@pyrallis.wrap()
def main(config: TrainConfig):
    assert config.method in ("dara", "igdf"), "method must be dara or igdf"
    np.random.seed(config.seed)
    env = make_env(config.env_name, config.data.positive_data_quality)
    algo = ALGOS[(config.algorithm, config.method)]
    algo_config = config.td3bc if config.algorithm == "td3bc" else config.iql
    da_config = config.dara if config.method == "dara" else config.igdf

    positive, negative = load_data(config.env_name, config.data, normalize_rewards if algo_config.normalize_reward else None)
    positive, negative = sample(positive, negative, config.data)
    labeled, unlabeled, obs_mean, obs_std = make_datasets(positive, negative, config, algo_config.normalize_state)
    print(f"labeled: {len(labeled.observations)} transitions, unlabeled: {len(unlabeled.observations)} transitions")
    evaluate = make_evaluation(env, config, obs_mean, obs_std, algo.get_action)

    rng = jax.random.PRNGKey(config.seed)
    rng, subkey = jax.random.split(rng)
    rngs = jax.random.split(subkey, config.n_seeds)
    example = jax.tree_util.tree_map(lambda x: x[0], labeled)
    train_state = jax.vmap(algo.create_train_state, in_axes=(0, None, None, None, None))(
        rngs, example.observations, example.actions, algo_config, da_config
    )
    pretrain = train_classifier if config.method == "dara" else train_info
    train_state, rng, result = pretrain(train_state, labeled, unlabeled, rng, config, algo_config)

    update = jax.jit(jax.vmap(algo.update_n_times, in_axes=(0, None, None, 0, None, None)), static_argnums=(4, 5))
    num_steps = config.max_steps // algo_config.n_jitted_updates
    eval_interval = config.eval_interval // algo_config.n_jitted_updates
    eval_returns = []
    for step in tqdm(range(num_steps)):
        rng, subkey = jax.random.split(rng)
        rngs = jax.random.split(subkey, config.n_seeds)
        train_state, _ = update(train_state, unlabeled, labeled, rngs, algo_config, da_config)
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
            **result,
        },
    )


if __name__ == "__main__":
    main()
