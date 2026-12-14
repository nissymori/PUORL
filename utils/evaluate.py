from typing import Callable

import jax
import numpy as np


def make_evaluation(env, config, obs_mean, obs_std, get_action: Callable) -> Callable:
    """Evaluation of the config.n_seeds agents in env: the D4RL normalized score (x 100) of each agent, averaged over
    config.eval_episodes episodes."""
    get_action = jax.jit(get_action)

    def evaluate(train_state) -> list:
        scores = []
        for i in range(config.n_seeds):
            actor_params = jax.tree_util.tree_map(lambda x: x[i], train_state.actor.params)
            ts = train_state._replace(actor=train_state.actor.replace(params=actor_params))
            episode_returns = []
            for _ in range(config.eval_episodes):
                obs = env.reset()
                done = False
                episode_return = 0
                while not done:
                    obs = (obs - obs_mean) / obs_std
                    action = get_action(ts, obs)
                    obs, reward, done, _ = env.step(action)
                    episode_return += reward
                episode_returns.append(episode_return)
            scores.append(round(float(env.get_normalized_score(np.mean(episode_returns))) * 100, 2))
        return scores

    return evaluate
