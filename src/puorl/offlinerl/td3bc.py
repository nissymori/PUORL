# TD3+BC (https://arxiv.org/abs/2106.06860), from JAX-CORL (https://github.com/nissymori/JAX-CORL)
import os
from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence, Tuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from utils.data import Transition

os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=True"


def default_init(scale: Optional[float] = jnp.sqrt(2)):
    return nn.initializers.orthogonal(scale)


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    activate_final: bool = False
    kernel_init: Callable[[Any, Sequence[int], Any], jnp.ndarray] = default_init()
    add_layer_norm: bool = False
    layer_norm_final: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        for i, hidden_dim in enumerate(self.hidden_dims):
            x = nn.Dense(hidden_dim, kernel_init=self.kernel_init)(x)
            if self.add_layer_norm:  # layer norm before the activation
                if self.layer_norm_final or i + 1 < len(self.hidden_dims):
                    x = nn.LayerNorm()(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
        return x


class DoubleCritic(nn.Module):
    hidden_dims: Sequence[int]

    @nn.compact
    def __call__(self, observation: jnp.ndarray, action: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x = jnp.concatenate([observation, action], axis=-1)
        q1 = MLP((*self.hidden_dims, 1), add_layer_norm=True)(x)
        q2 = MLP((*self.hidden_dims, 1), add_layer_norm=True)(x)
        return q1, q2


class TD3Actor(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    max_action: float = 1.0  # D4RL actions are in [-1, 1]

    @nn.compact
    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        action = MLP((*self.hidden_dims, self.action_dim))(observation)
        return self.max_action * jnp.tanh(action)


def target_update(model: TrainState, target_model: TrainState, tau: float) -> TrainState:
    new_target_params = jax.tree_util.tree_map(
        lambda p, tp: p * tau + tp * (1 - tau), model.params, target_model.params
    )
    return target_model.replace(params=new_target_params)


def update_by_loss_grad(train_state: TrainState, loss_fn: Callable) -> Tuple[TrainState, jnp.ndarray]:
    loss, grad = jax.value_and_grad(loss_fn)(train_state.params)
    return train_state.apply_gradients(grads=grad), loss


def sample_batch(data, rng: jax.random.PRNGKey, batch_size: int):
    batch_idx = jax.random.randint(rng, (batch_size,), 0, len(data.observations))
    return jax.tree_util.tree_map(lambda x: x[batch_idx], data)


class TD3BCTrainState(NamedTuple):
    actor: TrainState
    critic: TrainState
    target_actor: TrainState
    target_critic: TrainState
    max_action: float = 1.0


class TD3BC(object):
    @classmethod
    def update_actor(cls, train_state, batch: Transition, rng: jax.random.PRNGKey, config):
        def actor_loss_fn(actor_params: flax.core.FrozenDict[str, Any]) -> jnp.ndarray:
            predicted_action = train_state.actor.apply_fn(actor_params, batch.observations)
            critic_params = jax.lax.stop_gradient(train_state.critic.params)
            q_value, _ = train_state.critic.apply_fn(critic_params, batch.observations, predicted_action)
            mean_abs_q = jax.lax.stop_gradient(jnp.abs(q_value).mean())
            loss_lambda = config.alpha / mean_abs_q
            bc_loss = jnp.square(predicted_action - batch.actions).mean()
            return -1.0 * q_value.mean() * loss_lambda + bc_loss

        new_actor, actor_loss = update_by_loss_grad(train_state.actor, actor_loss_fn)
        return train_state._replace(actor=new_actor), actor_loss

    @classmethod
    def update_critic(cls, train_state, batch: Transition, rng: jax.random.PRNGKey, config, weights=None):
        """weights (optional, shape (batch, 1)): weights of the squared errors of the samples"""

        def critic_loss_fn(critic_params: flax.core.FrozenDict[str, Any]) -> jnp.ndarray:
            q_pred_1, q_pred_2 = train_state.critic.apply_fn(critic_params, batch.observations, batch.actions)
            target_next_action = train_state.target_actor.apply_fn(
                train_state.target_actor.params, batch.next_observations
            )
            policy_noise = (
                config.policy_noise_std * train_state.max_action * jax.random.normal(rng, batch.actions.shape)
            )
            target_next_action = target_next_action + policy_noise.clip(
                -config.policy_noise_clip, config.policy_noise_clip
            )
            target_next_action = target_next_action.clip(-train_state.max_action, train_state.max_action)
            q_next_1, q_next_2 = train_state.target_critic.apply_fn(
                train_state.target_critic.params, batch.next_observations, target_next_action
            )
            target = batch.rewards[..., None] + config.discount * jnp.minimum(q_next_1, q_next_2) * (
                1 - batch.dones[..., None]
            )
            target = jax.lax.stop_gradient(target)
            value_loss_1 = jnp.square(q_pred_1 - target)
            value_loss_2 = jnp.square(q_pred_2 - target)
            if weights is not None:
                value_loss_1 = value_loss_1 * weights
                value_loss_2 = value_loss_2 * weights
            return (value_loss_1 + value_loss_2).mean()

        new_critic, critic_loss = update_by_loss_grad(train_state.critic, critic_loss_fn)
        return train_state._replace(critic=new_critic), critic_loss

    @classmethod
    def update_targets(cls, train_state, config):
        return train_state._replace(
            target_critic=target_update(train_state.critic, train_state.target_critic, config.tau),
            target_actor=target_update(train_state.actor, train_state.target_actor, config.tau),
        )

    @classmethod
    def train_step(cls, train_state, data: Transition, rng: jax.random.PRNGKey, config):
        for _ in range(config.policy_freq):
            rng, batch_rng = jax.random.split(rng)
            batch = sample_batch(data, batch_rng, config.batch_size)
            rng, critic_rng = jax.random.split(rng)
            train_state, critic_loss = cls.update_critic(train_state, batch, critic_rng, config)
        rng, actor_rng = jax.random.split(rng)
        train_state, actor_loss = cls.update_actor(train_state, batch, actor_rng, config)
        return cls.update_targets(train_state, config), critic_loss, actor_loss

    @classmethod
    def update_n_times(cls, train_state, data: Transition, rng: jax.random.PRNGKey, config):
        def loop_fn(carry, _):
            train_state, rng = carry
            rng, key = jax.random.split(rng)
            train_state, critic_loss, actor_loss = cls.train_step(train_state, data, key, config)
            return (train_state, rng), {"critic_loss": critic_loss, "actor_loss": actor_loss}

        (train_state, _), losses = jax.lax.scan(
            loop_fn, (train_state, rng), None, length=config.n_jitted_updates // config.policy_freq
        )
        return train_state, losses

    @classmethod
    def get_action(cls, train_state, obs: jnp.ndarray, max_action: float = 1.0) -> jnp.ndarray:
        action = train_state.actor.apply_fn(train_state.actor.params, obs)
        return action.clip(-max_action, max_action)


def create_td3bc_networks(critic_rng, actor_rng, observations: jnp.ndarray, actions: jnp.ndarray, config) -> Dict:
    """actor, critic and their target networks (initialized like the networks)"""
    critic_model = DoubleCritic(hidden_dims=config.hidden_dims)
    actor_model = TD3Actor(action_dim=actions.shape[-1], hidden_dims=config.hidden_dims)

    def critic():
        return TrainState.create(
            apply_fn=critic_model.apply,
            params=critic_model.init(critic_rng, observations, actions),
            tx=optax.adam(config.critic_lr),
        )

    def actor():
        return TrainState.create(
            apply_fn=actor_model.apply, params=actor_model.init(actor_rng, observations), tx=optax.adam(config.actor_lr)
        )

    return dict(actor=actor(), critic=critic(), target_actor=actor(), target_critic=critic())


def create_td3bc_train_state(rng, observations: jnp.ndarray, actions: jnp.ndarray, config) -> TD3BCTrainState:
    rng, critic_rng, actor_rng = jax.random.split(rng, 3)
    return TD3BCTrainState(**create_td3bc_networks(critic_rng, actor_rng, observations, actions, config))
