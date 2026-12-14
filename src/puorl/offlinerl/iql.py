# IQL (https://arxiv.org/abs/2110.06169), from JAX-CORL (https://github.com/nissymori/JAX-CORL)
import os
from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence

import distrax
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from utils.data import Transition

from .td3bc import sample_batch, target_update, update_by_loss_grad

os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=True"


def default_init(scale: Optional[float] = jnp.sqrt(2)):
    return nn.initializers.orthogonal(scale)


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    activate_final: bool = False
    kernel_init: Callable[[Any, Sequence[int], Any], jnp.ndarray] = default_init()
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        for i, hidden_dim in enumerate(self.hidden_dims):
            x = nn.Dense(hidden_dim, kernel_init=self.kernel_init)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                if self.layer_norm:  # layer norm before the activation
                    x = nn.LayerNorm()(x)
                x = self.activations(x)
        return x


class Critic(nn.Module):
    hidden_dims: Sequence[int]
    activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu

    @nn.compact
    def __call__(self, observations: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        inputs = jnp.concatenate([observations, actions], -1)
        critic = MLP((*self.hidden_dims, 1), activations=self.activations)(inputs)
        return jnp.squeeze(critic, -1)


def ensemblize(cls, num_qs, out_axes=0, **kwargs):
    split_rngs = kwargs.pop("split_rngs", {})
    return nn.vmap(
        cls,
        variable_axes={"params": 0},
        split_rngs={**split_rngs, "params": True},
        in_axes=None,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class ValueCritic(nn.Module):
    hidden_dims: Sequence[int]
    layer_norm: bool = False

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        critic = MLP((*self.hidden_dims, 1), layer_norm=self.layer_norm)(observations)
        return jnp.squeeze(critic, -1)


class GaussianPolicy(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    log_std_min: Optional[float] = -5.0
    log_std_max: Optional[float] = 2

    @nn.compact
    def __call__(self, observations: jnp.ndarray, temperature: float = 1.0) -> distrax.Distribution:
        outputs = MLP(self.hidden_dims, activate_final=True)(observations)
        means = nn.Dense(self.action_dim, kernel_init=default_init())(outputs)
        log_stds = self.param("log_stds", nn.initializers.zeros, (self.action_dim,))
        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)
        return distrax.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds) * temperature)


def expectile_loss(diff, expectile=0.8) -> jnp.ndarray:
    weight = jnp.where(diff > 0, expectile, (1 - expectile))
    return weight * (diff**2)


class IQLTrainState(NamedTuple):
    rng: jax.random.PRNGKey
    critic: TrainState
    target_critic: TrainState
    value: TrainState
    actor: TrainState


class IQL(object):
    @classmethod
    def update_critic(cls, train_state, batch: Transition, config, weights=None):
        """weights (optional, shape (batch,)): weights of the squared errors of the samples"""
        next_v = train_state.value.apply_fn(train_state.value.params, batch.next_observations)
        target_q = batch.rewards + config.discount * (1 - batch.dones) * next_v

        def critic_loss_fn(critic_params: flax.core.FrozenDict[str, Any]) -> jnp.ndarray:
            q1, q2 = train_state.critic.apply_fn(critic_params, batch.observations, batch.actions)
            if weights is None:
                return ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()
            return (weights * (q1 - target_q) ** 2 + weights * (q2 - target_q) ** 2).mean()

        new_critic, critic_loss = update_by_loss_grad(train_state.critic, critic_loss_fn)
        return train_state._replace(critic=new_critic), critic_loss

    @classmethod
    def update_value(cls, train_state, batch: Transition, config):
        q1, q2 = train_state.target_critic.apply_fn(train_state.target_critic.params, batch.observations, batch.actions)
        q = jax.lax.stop_gradient(jnp.minimum(q1, q2))

        def value_loss_fn(value_params: flax.core.FrozenDict[str, Any]) -> jnp.ndarray:
            v = train_state.value.apply_fn(value_params, batch.observations)
            return expectile_loss(q - v, config.expectile).mean()

        new_value, value_loss = update_by_loss_grad(train_state.value, value_loss_fn)
        return train_state._replace(value=new_value), value_loss

    @classmethod
    def update_actor(cls, train_state, batch: Transition, config):
        v = train_state.value.apply_fn(train_state.value.params, batch.observations)
        q1, q2 = train_state.critic.apply_fn(train_state.target_critic.params, batch.observations, batch.actions)
        q = jnp.minimum(q1, q2)
        exp_a = jnp.exp((q - v) * config.beta)
        exp_a = jnp.minimum(exp_a, 100.0)

        def actor_loss_fn(actor_params: flax.core.FrozenDict[str, Any]) -> jnp.ndarray:
            dist = train_state.actor.apply_fn(actor_params, batch.observations)
            log_probs = dist.log_prob(batch.actions)
            return -(exp_a * log_probs).mean()

        new_actor, actor_loss = update_by_loss_grad(train_state.actor, actor_loss_fn)
        return train_state._replace(actor=new_actor), actor_loss

    @classmethod
    def update(cls, train_state, batch: Transition, config, weights=None):
        """one update of the value, the actor, the critic and the target critic"""
        train_state, value_loss = cls.update_value(train_state, batch, config)
        train_state, actor_loss = cls.update_actor(train_state, batch, config)
        train_state, critic_loss = cls.update_critic(train_state, batch, config, weights)
        new_target_critic = target_update(train_state.critic, train_state.target_critic, config.tau)
        train_state = train_state._replace(target_critic=new_target_critic)
        return train_state, {"value_loss": value_loss, "actor_loss": actor_loss, "critic_loss": critic_loss}

    @classmethod
    def update_n_times(cls, train_state, data: Transition, rng: jax.random.PRNGKey, config):
        for _ in range(config.n_jitted_updates):
            rng, subkey = jax.random.split(rng)
            batch = sample_batch(data, subkey, config.batch_size)
            train_state, losses = cls.update(train_state, batch, config)
        return train_state, losses

    @classmethod
    def get_action(
        cls, train_state, observations: np.ndarray, seed: int = 0, temperature: float = 0.0, max_action: float = 1.0
    ) -> jnp.ndarray:
        rng = jax.random.PRNGKey(seed)
        actions = train_state.actor.apply_fn(train_state.actor.params, observations, temperature=temperature).sample(
            seed=rng
        )
        return jnp.clip(actions, -max_action, max_action)


def create_iql_networks(actor_rng, critic_rng, value_rng, observations: jnp.ndarray, actions: jnp.ndarray, config) -> Dict:
    """actor, critic, target critic (initialized like the critic) and value network"""
    actor_model = GaussianPolicy(config.hidden_dims, action_dim=actions.shape[-1], log_std_min=-5.0)
    if config.opt_decay_schedule:
        schedule_fn = optax.cosine_decay_schedule(-config.actor_lr, config.max_steps)
        actor_tx = optax.chain(optax.scale_by_adam(), optax.scale_by_schedule(schedule_fn))
    else:
        actor_tx = optax.adam(learning_rate=config.actor_lr)
    actor = TrainState.create(apply_fn=actor_model.apply, params=actor_model.init(actor_rng, observations), tx=actor_tx)
    critic_model = ensemblize(Critic, num_qs=2)(config.hidden_dims)

    def critic():
        return TrainState.create(
            apply_fn=critic_model.apply,
            params=critic_model.init(critic_rng, observations, actions),
            tx=optax.adam(learning_rate=config.critic_lr),
        )

    value_model = ValueCritic(config.hidden_dims, layer_norm=config.layer_norm)
    value = TrainState.create(
        apply_fn=value_model.apply,
        params=value_model.init(value_rng, observations),
        tx=optax.adam(learning_rate=config.value_lr),
    )
    return dict(critic=critic(), target_critic=critic(), value=value, actor=actor)


def create_iql_train_state(rng, observations: jnp.ndarray, actions: jnp.ndarray, config) -> IQLTrainState:
    rng, actor_rng, critic_rng, value_rng = jax.random.split(rng, 4)
    return IQLTrainState(rng, **create_iql_networks(actor_rng, critic_rng, value_rng, observations, actions, config))
