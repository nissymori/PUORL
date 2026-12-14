# Offline Reinforcement Learning with Domain-Unlabeled Data

Code for [Offline Reinforcement Learning with Domain-Unlabeled Data](https://arxiv.org/abs/2404.07465) (Reinforcement Learning Journal, 2025).

The data contains transitions from a target domain and from a source domain with different dynamics. Only a small part of the target-domain transitions is labeled. A positive-unlabeled (PU) classifier is trained on the labeled transitions and the unlabeled ones, and it selects the unlabeled transitions from the target domain. An offline RL algorithm (TD3+BC or IQL) is then trained on the labeled transitions and the selected ones.

## Code

| Folder | Contents |
|---|---|
| `src/puorl/classifier` | PU classifier (PyTorch) |
| `src/puorl/offlinerl` | TD3+BC and IQL (JAX) with the methods `pu` (Ours), `only_p` (OLP: labeled data only), `sharing_all` (all data) and `oracle` (all target-domain data) |
| `src/da` | Baselines DARA and IGDF with TD3+BC and IQL |
| `utils` | Configuration, data loading, evaluation and result files, shared by `src/puorl` and `src/da` |
| `config` | Hyperparameters |
| `sh` | Scripts for the experiments |
| `results` | Results of the experiments |

## Installation

Install Python 3.10 and [uv](https://docs.astral.sh/uv/), then run:

```
uv sync
source .venv/bin/activate
```

mujoco-py needs MuJoCo 2.1.0 in `~/.mujoco/mujoco210` ([instructions](https://github.com/openai/mujoco-py#install-mujoco)). The agents are trained with JAX on a GPU (CUDA 12). The PU classifier is trained with PyTorch on the CPU.

## Data

```
sh/download_data.sh
```

This downloads the source-domain data of DARA (Liu et al., 2022) into `dataset/`. These are data collected with a changed body mass and with joint noise. The target-domain data are the D4RL datasets, which d4rl downloads at the first run.

## Experiments

```
sh/classifier.sh  # PU classifiers, saved in params/classifier/
sh/puorl.sh       # Ours, OLP, Sharing-All and Oracle
sh/da.sh          # DARA and IGDF
```

To run a single setting:

```
python -m src.puorl.offlinerl.train --config_path=config/td3bc.yaml --method=pu --env_name=hopper \
    --data.shift=body_mass --data.positive_data_quality=medium_expert --data.negative_data_quality=random \
    --data.labeled_ratio=0.01
```

The data settings are listed in `sh/settings.sh`:

- Shift (`data.shift`): `body_mass`, `mixture` (body mass and joint noise data) and `halfcheetah_vs_walker2d` (target HalfCheetah, source Walker2d).
- Quality of the target-domain and source-domain data (`data.positive_data_quality`, `data.negative_data_quality`): medium-expert/random, medium-expert/medium-expert, medium/medium and medium/random.
- Data size: 1M transitions, 30% of them from the target domain (`data.positive_ratio`).
- Labeled data: 1% or 3% of the 1M transitions (`data.labeled_ratio`) are labeled target-domain transitions. TD3+BC uses 1% and 3%, IQL uses 1%.

Each run trains 10 agents with different seeds on the same data. It writes `results/runs/<run>.json`, which holds the normalized return of each agent during training and at the end of training.

## Results

- `results/scores.csv`: normalized return of each agent at the end of training.
- `results/scores_original.csv`: normalized return of each agent in the runs of the published paper (evaluation after 900k steps), in the same format.
- `results/classifier.csv`: test accuracy of the PU classifiers, 5 seeds per setting. Ours uses the classifiers of seed 0.
- `results/tables.md`: mean and 95% confidence interval of each method in each setting (`python results/make_tables.py`).

## Acknowledgements

The offline RL code is based on [JAX-CORL](https://github.com/nissymori/JAX-CORL). The PU classifier is based on [PU_learning](https://github.com/acmi-lab/PU_learning). The baselines DARA and IGDF are based on [ODRL](https://github.com/OffDynamicsRL/off-dynamics-rl).

## Citation

```bibtex
@article{nishimori2025offline,
    title={Offline Reinforcement Learning with Domain-Unlabeled Data},
    author={Nishimori, Soichiro and Cai, Xin-Qiang and Ackermann, Johannes and Sugiyama, Masashi},
    journal={Reinforcement Learning Journal},
    volume={6},
    pages={1773--1793},
    year={2025}
}
```

## License

MIT License (`LICENSE`). `src/puorl/classifier/algorithm.py` and `src/puorl/classifier/estimator.py` are modified from PU_learning and are licensed under the Apache License 2.0 (`licenses/PU_learning.txt`). The license of ODRL is in `licenses/ODRL.txt`.
