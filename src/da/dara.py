"""DARA (Liu et al., ICLR 2022) with TD3+BC and IQL. The rewards of the source-domain data are penalized by
eta * delta, delta = log p(source | s, a, s') / p(target | s, a, s') - log p(source | s, a) / p(target | s, a),
with domain classifiers trained before RL as in the official DARA code (network, RMSprop at 3e-4)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
from flax.training.train_state import TrainState
from optax.losses import softmax_cross_entropy_with_integer_labels

from src.puorl.offlinerl.iql import IQL, create_iql_networks
from src.puorl.offlinerl.td3bc import TD3BC, create_td3bc_networks, sample_batch, update_by_loss_grad
from utils.data import Transition


class DARADiscriminator(nn.Module):
    """3 ReLU layers, xavier-uniform weights and zero biases; output 2 tanh(.) for the two domains"""

    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        init = nn.initializers.xavier_uniform()
        for _ in range(3):
            x = nn.relu(nn.Dense(self.hidden_dim, kernel_init=init, bias_init=nn.initializers.zeros)(x))
        return 2 * jnp.tanh(nn.Dense(2, kernel_init=init, bias_init=nn.initializers.zeros)(x))


class Classifier(nn.Module):
    """Logits of the source domain (class 0) and the target domain (class 1) from (s, a, s') and from (s, a). The
    (s, a, s') logits are the output of their network plus the (s, a) logits (without their gradient)."""

    hidden_dim: int = 256

    @nn.compact
    def __call__(self, observation: jnp.ndarray, action: jnp.ndarray, next_observation: jnp.ndarray):
        sas = jnp.concatenate([observation, action, next_observation], axis=-1)
        sa = jnp.concatenate([observation, action], axis=-1)
        sa_logits = DARADiscriminator(self.hidden_dim)(sa)
        sas_logits = DARADiscriminator(self.hidden_dim)(sas) + jax.lax.stop_gradient(sa_logits)
        return sas_logits, sa_logits


def rmsprop(lr, alpha=0.99, eps=1e-8):
    """torch.optim.RMSprop with its defaults: v <- alpha v + (1 - alpha) g^2, p <- p - lr g / (sqrt(v) + eps)"""

    def init_fn(params):
        return optax.ScaleByRmsState(nu=jax.tree_util.tree_map(jnp.zeros_like, params))

    def update_fn(updates, state, params=None):
        nu = jax.tree_util.tree_map(lambda g, v: alpha * v + (1 - alpha) * jnp.square(g), updates, state.nu)
        updates = jax.tree_util.tree_map(lambda g, v: -lr * g / (jnp.sqrt(v) + eps), updates, nu)
        return updates, optax.ScaleByRmsState(nu=nu)

    return optax.GradientTransformation(init_fn, update_fn)


def concat_batches(src_batch, tgt_batch) -> Transition:
    return Transition(
        observations=jnp.concatenate([src_batch.observations, tgt_batch.observations], axis=0),
        actions=jnp.concatenate([src_batch.actions, tgt_batch.actions], axis=0),
        rewards=jnp.concatenate([src_batch.rewards, tgt_batch.rewards], axis=0),
        next_observations=jnp.concatenate([src_batch.next_observations, tgt_batch.next_observations], axis=0),
        dones=jnp.concatenate([src_batch.dones, tgt_batch.dones], axis=0),
    )


def update_classifier(train_state, src_batch, tgt_batch):
    state = jnp.concatenate([src_batch.observations, tgt_batch.observations], axis=0)
    action = jnp.concatenate([src_batch.actions, tgt_batch.actions], axis=0)
    next_state = jnp.concatenate([src_batch.next_observations, tgt_batch.next_observations], axis=0)
    label = jnp.concatenate(
        [jnp.zeros(len(src_batch.observations)), jnp.ones(len(tgt_batch.observations))], axis=0
    ).astype(jnp.int32)

    def classifier_loss_fn(params):
        sas_logits, sa_logits = train_state.classifier.apply_fn(params, state, action, next_state)
        sas_loss = softmax_cross_entropy_with_integer_labels(sas_logits, label).mean()
        sa_loss = softmax_cross_entropy_with_integer_labels(sa_logits, label).mean()
        return sas_loss + sa_loss

    new_classifier, classifier_loss = update_by_loss_grad(train_state.classifier, classifier_loss_fn)
    return train_state._replace(classifier=new_classifier), classifier_loss


def update_classifier_n_times(train_state, src_data, tgt_data, rng, config):
    """config.n_jitted_updates classifier updates on config.batch_size samples of each domain"""
    for _ in range(config.n_jitted_updates):
        rng, src_rng, tgt_rng = jax.random.split(rng, 3)
        src_batch = sample_batch(src_data, src_rng, config.batch_size)
        tgt_batch = sample_batch(tgt_data, tgt_rng, config.batch_size)
        train_state, classifier_loss = update_classifier(train_state, src_batch, tgt_batch)
    return train_state, classifier_loss


def classifier_accuracy(train_state, batch):
    """accuracy of the (s, a) and (s, a, s') classifiers; batch.labels: 1 = target domain, 0 = source domain"""
    sas_logits, sa_logits = train_state.classifier.apply_fn(
        train_state.classifier.params, batch.observations, batch.actions, batch.next_observations
    )
    sa_accuracy = jnp.mean(jnp.equal(jnp.argmax(sa_logits, axis=-1), batch.labels))
    sas_accuracy = jnp.mean(jnp.equal(jnp.argmax(sas_logits, axis=-1), batch.labels))
    return sa_accuracy, sas_accuracy


def modify_reward(train_state, batch, eta: float):
    sas_logits, sa_logits = train_state.classifier.apply_fn(
        train_state.classifier.params, batch.observations, batch.actions, batch.next_observations
    )
    sas_log_probs = jnp.log(jax.nn.softmax(sas_logits, axis=-1) + 1e-10)
    sa_log_probs = jnp.log(jax.nn.softmax(sa_logits, axis=-1) + 1e-10)
    reward_penalty = sas_log_probs[:, 0] - sa_log_probs[:, 0] - sas_log_probs[:, 1] + sa_log_probs[:, 1]
    reward_penalty = reward_penalty.clip(-10, 10)
    return batch._replace(rewards=batch.rewards - reward_penalty * eta)


class TD3BCDARATrainState(NamedTuple):
    actor: TrainState
    critic: TrainState
    target_actor: TrainState
    target_critic: TrainState
    classifier: TrainState
    max_action: float = 1.0


class IQLDARATrainState(NamedTuple):
    rng: jax.random.PRNGKey
    critic: TrainState
    target_critic: TrainState
    value: TrainState
    actor: TrainState
    classifier: TrainState


def create_classifier(rng, observations, actions, dara) -> TrainState:
    model = Classifier(dara.classifier_hidden_dim)
    return TrainState.create(
        apply_fn=model.apply, params=model.init(rng, observations, actions, observations), tx=rmsprop(dara.classifier_lr)
    )


class TD3BCDARA(object):
    @classmethod
    def train_step(cls, train_state, src_data, tgt_data, rng, config, dara):
        for _ in range(config.policy_freq):
            rng, _, src_rng, _, tgt_rng, _ = jax.random.split(rng, 6)
            src_batch = sample_batch(src_data, src_rng, dara.rl_batch_size)
            tgt_batch = sample_batch(tgt_data, tgt_rng, dara.rl_batch_size)
            batch = concat_batches(modify_reward(train_state, src_batch, dara.eta), tgt_batch)
            rng, critic_rng = jax.random.split(rng)
            train_state, critic_loss = TD3BC.update_critic(train_state, batch, critic_rng, config)
        rng, actor_rng = jax.random.split(rng)
        train_state, actor_loss = TD3BC.update_actor(train_state, batch, actor_rng, config)
        return TD3BC.update_targets(train_state, config), critic_loss, actor_loss

    @classmethod
    def update_n_times(cls, train_state, src_data, tgt_data, rng, config, dara):
        def loop_fn(carry, _):
            train_state, rng = carry
            rng, key = jax.random.split(rng)
            train_state, critic_loss, actor_loss = cls.train_step(train_state, src_data, tgt_data, key, config, dara)
            return (train_state, rng), {"critic_loss": critic_loss, "actor_loss": actor_loss}

        (train_state, _), losses = jax.lax.scan(
            loop_fn, (train_state, rng), None, length=config.n_jitted_updates // config.policy_freq
        )
        return train_state, losses

    get_action = TD3BC.get_action

    @staticmethod
    def create_train_state(rng, observations, actions, config, dara) -> TD3BCDARATrainState:
        rng, critic_rng, actor_rng = jax.random.split(rng, 3)
        networks = create_td3bc_networks(critic_rng, actor_rng, observations, actions, config)
        rng, classifier_rng = jax.random.split(rng)
        return TD3BCDARATrainState(**networks, classifier=create_classifier(classifier_rng, observations, actions, dara))


class IQLDARA(object):
    @classmethod
    def update_n_times(cls, train_state, src_data, tgt_data, rng, config, dara):
        for _ in range(config.n_jitted_updates):
            rng, _, _, src_rng, tgt_rng = jax.random.split(rng, 5)
            src_batch = sample_batch(src_data, src_rng, dara.rl_batch_size)
            tgt_batch = sample_batch(tgt_data, tgt_rng, dara.rl_batch_size)
            batch = concat_batches(modify_reward(train_state, src_batch, dara.eta), tgt_batch)
            train_state, losses = IQL.update(train_state, batch, config)
        return train_state, losses

    get_action = IQL.get_action

    @staticmethod
    def create_train_state(rng, observations, actions, config, dara) -> IQLDARATrainState:
        rng, actor_rng, critic_rng, value_rng, classifier_rng = jax.random.split(rng, 5)
        networks = create_iql_networks(actor_rng, critic_rng, value_rng, observations, actions, config)
        return IQLDARATrainState(
            rng, **networks, classifier=create_classifier(classifier_rng, observations, actions, dara)
        )
