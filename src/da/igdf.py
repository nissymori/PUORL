"""IGDF (Wen et al., ICML 2024) with TD3+BC and IQL, with the settings of the IGDF paper. A contrastive model of
(s, a) and s' is trained before RL with InfoNCE on target-domain data. In each RL update, batch_size / (2 xi)
source-domain samples are drawn and ranked by their score; the batch_size / 2 with the highest scores (a fraction xi)
are kept, with batch_size / 2 target-domain samples, and their critic losses are weighted by exp(score)."""

from typing import NamedTuple, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from optax.losses import softmax_cross_entropy_with_integer_labels

from src.puorl.offlinerl.iql import IQL, create_iql_networks
from src.puorl.offlinerl.td3bc import MLP, TD3BC, create_td3bc_networks, sample_batch, update_by_loss_grad
from utils.data import Transition

from .dara import concat_batches


class ContrastiveInfo(nn.Module):
    """unit-norm representations of (s, a) and s'; the score of a pair is the inner product of the two"""

    repr_dim: int = 64
    hidden_dims: Sequence[int] = (256, 256)

    def encode(self, obs: jnp.ndarray, action: jnp.ndarray, ss: jnp.ndarray):
        sa_repr = MLP((*self.hidden_dims, self.repr_dim))(jnp.concatenate([obs, action], axis=-1))
        ss_repr = MLP((*self.hidden_dims, self.repr_dim))(ss)
        sa_repr /= jnp.linalg.norm(sa_repr, axis=-1, keepdims=True)
        ss_repr /= jnp.linalg.norm(ss_repr, axis=-1, keepdims=True)
        return sa_repr, ss_repr

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray, ss: jnp.ndarray, train: bool = True):
        """scores of all pairs: (e, i, j) for batches of shape (e, n, dim) if train, else (i, j)"""
        sa_repr, ss_repr = self.encode(obs, action, ss)
        if train:
            return jnp.einsum("eiz,ejz->eij", sa_repr, ss_repr)
        return jnp.einsum("iz,jz->ij", sa_repr, ss_repr)


def update_info(train_state, src_batch, tgt_batch):
    """InfoNCE: for each target-domain (s, a), its own s' among it and the s' of the source-domain samples"""
    n_info = tgt_batch.observations.shape[0]
    tgt_state = jnp.expand_dims(tgt_batch.observations, axis=1)  # (n, 1, state_dim)
    tgt_action = jnp.expand_dims(tgt_batch.actions, axis=1)  # (n, 1, action_dim)
    tgt_next_state = jnp.expand_dims(tgt_batch.next_observations, axis=1)  # (n, 1, state_dim)
    src_next_state = jnp.tile(jnp.expand_dims(src_batch.next_observations, axis=0), (n_info, 1, 1))  # (n, n - 1, .)
    next_state = jnp.concatenate([tgt_next_state, src_next_state], axis=1)  # (n, n, state_dim), own s' first

    def info_loss_fn(info_params):
        logits = train_state.info.apply_fn(info_params, tgt_state, tgt_action, next_state, train=True)
        logits = jnp.squeeze(logits, axis=1)  # (n, n)
        return softmax_cross_entropy_with_integer_labels(logits, jnp.zeros(n_info, dtype=jnp.int32)).mean()

    new_info, info_loss = update_by_loss_grad(train_state.info, info_loss_fn)
    return train_state._replace(info=new_info), info_loss


def update_info_n_times(train_state, src_data, tgt_data, rng, config, igdf):
    for _ in range(config.n_jitted_updates):
        rng, src_rng, tgt_rng = jax.random.split(rng, 3)
        src_batch = sample_batch(src_data, src_rng, igdf.info_batch_size - 1)
        tgt_batch = sample_batch(tgt_data, tgt_rng, igdf.info_batch_size)
        train_state, info_loss = update_info(train_state, src_batch, tgt_batch)
    return train_state, info_loss


def rl_batch_sizes(config, igdf):
    """source samples drawn, source samples kept, and target samples per RL update (IGDF paper, Algorithm 1)"""
    half = config.batch_size // 2
    return int(round(config.batch_size / (2 * float(igdf.xi)))), half, half


def filter_data(train_state, src_batch, config, igdf):
    """the source samples with the highest scores, and the weights of the critic losses of the batch (kept source
    samples first, then the target samples)"""
    logits = train_state.info.apply_fn(
        train_state.info.params, src_batch.observations, src_batch.actions, src_batch.next_observations, train=False
    )
    src_info = jnp.diag(logits).reshape(-1, 1)
    _, n_keep, n_tgt = rl_batch_sizes(config, igdf)
    top_indices = jnp.argsort(src_info[:, 0])[-n_keep:]
    kept = Transition(
        observations=src_batch.observations[top_indices],
        actions=src_batch.actions[top_indices],
        rewards=src_batch.rewards[top_indices],
        next_observations=src_batch.next_observations[top_indices],
        dones=src_batch.dones[top_indices],
    )
    weights = jnp.ones((n_keep + n_tgt, 1)).at[:n_keep].set(jnp.exp(src_info[top_indices] * igdf.importance_weight))
    return kept, weights


def sample_rl_batch(train_state, src_data, tgt_data, rng, config, igdf):
    rng, src_rng, tgt_rng = jax.random.split(rng, 3)
    n_src, _, n_tgt = rl_batch_sizes(config, igdf)
    src_batch = sample_batch(src_data, src_rng, n_src)
    tgt_batch = sample_batch(tgt_data, tgt_rng, n_tgt)
    src_batch, weights = filter_data(train_state, src_batch, config, igdf)
    return rng, concat_batches(src_batch, tgt_batch), weights


class TD3BCIGDFTrainState(NamedTuple):
    actor: TrainState
    critic: TrainState
    target_actor: TrainState
    target_critic: TrainState
    info: TrainState
    max_action: float = 1.0


class IQLIGDFTrainState(NamedTuple):
    rng: jax.random.PRNGKey
    critic: TrainState
    target_critic: TrainState
    value: TrainState
    actor: TrainState
    info: TrainState


def create_info(rng, observations, actions, config, igdf) -> TrainState:
    model = ContrastiveInfo(repr_dim=igdf.repr_dim, hidden_dims=config.hidden_dims)
    params = model.init(rng, observations.reshape(1, 1, -1), actions.reshape(1, 1, -1), observations.reshape(1, 1, -1))
    return TrainState.create(apply_fn=model.apply, params=params, tx=optax.adam(igdf.info_lr))


class TD3BCIGDF(object):
    @classmethod
    def train_step(cls, train_state, src_data, tgt_data, rng, config, igdf):
        for _ in range(config.policy_freq):
            rng, batch, weights = sample_rl_batch(train_state, src_data, tgt_data, rng, config, igdf)
            rng, critic_rng = jax.random.split(rng)
            train_state, critic_loss = TD3BC.update_critic(train_state, batch, critic_rng, config, weights)
        rng, actor_rng = jax.random.split(rng)
        train_state, actor_loss = TD3BC.update_actor(train_state, batch, actor_rng, config)
        return TD3BC.update_targets(train_state, config), critic_loss, actor_loss

    @classmethod
    def update_n_times(cls, train_state, src_data, tgt_data, rng, config, igdf):
        def loop_fn(carry, _):
            train_state, rng = carry
            rng, key = jax.random.split(rng)
            train_state, critic_loss, actor_loss = cls.train_step(train_state, src_data, tgt_data, key, config, igdf)
            return (train_state, rng), {"critic_loss": critic_loss, "actor_loss": actor_loss}

        (train_state, _), losses = jax.lax.scan(
            loop_fn, (train_state, rng), None, length=config.n_jitted_updates // config.policy_freq
        )
        return train_state, losses

    get_action = TD3BC.get_action

    @staticmethod
    def create_train_state(rng, observations, actions, config, igdf) -> TD3BCIGDFTrainState:
        rng, critic_rng, actor_rng = jax.random.split(rng, 3)
        networks = create_td3bc_networks(critic_rng, actor_rng, observations, actions, config)
        return TD3BCIGDFTrainState(**networks, info=create_info(rng, observations, actions, config, igdf))


class IQLIGDF(object):
    @classmethod
    def update_n_times(cls, train_state, src_data, tgt_data, rng, config, igdf):
        for _ in range(config.n_jitted_updates):
            rng, batch, weights = sample_rl_batch(train_state, src_data, tgt_data, rng, config, igdf)
            train_state, losses = IQL.update(train_state, batch, config, weights[:, 0])
        return train_state, losses

    get_action = IQL.get_action

    @staticmethod
    def create_train_state(rng, observations, actions, config, igdf) -> IQLIGDFTrainState:
        rng, actor_rng, critic_rng, value_rng = jax.random.split(rng, 4)
        networks = create_iql_networks(actor_rng, critic_rng, value_rng, observations, actions, config)
        return IQLIGDFTrainState(rng, **networks, info=create_info(rng, observations, actions, config, igdf))
