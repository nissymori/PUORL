"""Configurations. The defaults are the settings of the experiments in the paper."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class DataConfig:
    # body_mass, mixture (body mass and joint noise) or halfcheetah_vs_walker2d (entire body)
    shift: str = "body_mass"
    positive_data_quality: str = "medium_expert"  # target domain: the D4RL data of the evaluation environment
    negative_data_quality: str = "random"  # source domain: data collected with the shifted dynamics
    positive_ratio: float = 0.3  # fraction of target-domain transitions in the data
    labeled_ratio: float = 0.01  # fraction of the data that is labeled as target domain
    size: int = 1000000  # number of transitions


@dataclass(frozen=True)
class TD3BCConfig:
    batch_size: int = 256
    n_jitted_updates: int = 8  # gradient steps per jitted call
    normalize_reward: bool = False
    normalize_state: bool = True
    hidden_dims: Tuple[int, int] = (256, 256)
    critic_lr: float = 1e-3
    actor_lr: float = 1e-3
    policy_freq: int = 2  # the actor is updated every policy_freq critic updates
    alpha: float = 2.5  # weight of the Q term relative to the behavior cloning term
    policy_noise_std: float = 0.2
    policy_noise_clip: float = 0.5
    tau: float = 0.005
    discount: float = 0.99


@dataclass(frozen=True)
class IQLConfig:
    max_steps: int = 1000000  # length of the cosine schedule of the actor learning rate
    batch_size: int = 256
    n_jitted_updates: int = 8  # gradient steps per jitted call
    normalize_reward: bool = True
    normalize_state: bool = False
    hidden_dims: Tuple[int, int] = (256, 256)
    actor_lr: float = 3e-4
    value_lr: float = 3e-4
    critic_lr: float = 3e-4
    layer_norm: bool = True
    opt_decay_schedule: bool = True
    expectile: float = 0.7
    beta: float = 3.0
    tau: float = 0.005
    discount: float = 0.99


@dataclass(frozen=True)
class DARAConfig:
    eta: float = 0.1  # weight of the reward penalty
    classifier_steps: int = 5000  # training steps of the domain classifiers, before RL
    classifier_lr: float = 3e-4  # RMSprop
    classifier_hidden_dim: int = 256
    rl_batch_size: int = 128  # samples of each domain per RL update


@dataclass(frozen=True)
class IGDFConfig:
    info_steps: int = 7000  # training steps of the contrastive model, before RL
    info_lr: float = 3e-4
    info_batch_size: int = 128
    repr_dim: int = 64
    xi: float = 0.25  # fraction of source samples kept: 0.25 for Hopper and HalfCheetah, 0.75 for Walker2d
    importance_weight: float = 1.0


@dataclass
class TrainConfig:
    env_name: str = "hopper"  # hopper, halfcheetah or walker2d
    seed: int = 0
    n_seeds: int = 10  # agents trained in parallel on the same data
    algorithm: str = "td3bc"  # td3bc or iql
    # src/puorl: pu (ours), only_p (OLP: labeled target-domain data only), sharing_all, oracle (true target-domain data)
    # src/da: dara or igdf
    method: str = "pu"
    data: DataConfig = field(default_factory=DataConfig)
    td3bc: TD3BCConfig = field(default_factory=TD3BCConfig)
    iql: IQLConfig = field(default_factory=IQLConfig)
    dara: DARAConfig = field(default_factory=DARAConfig)
    igdf: IGDFConfig = field(default_factory=IGDFConfig)
    max_steps: int = 1000000
    eval_interval: int = 100000
    eval_episodes: int = 10
    classifier_hidden_dims: Tuple[int, int] = (256, 256)  # PU classifier (method pu)
    result_dir: str = "results/runs"


@dataclass
class ClassifierConfig:
    env_name: str = "hopper"
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    hidden_dims: Tuple[int, int] = (256, 256)
    lr: float = 1e-3
    wd: float = 5e-4
    warm_start_epochs: int = 10
    epochs: int = 100
    batch_size: int = 256
    save_model: bool = True
    result_dir: str = "results/runs/classifier"
