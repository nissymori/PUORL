"""Training of the PU classifier that separates target-domain from source-domain transitions.

python -m src.puorl.classifier.train --config_path=config/classifier.yaml --env_name=hopper --data.shift=body_mass \
    --data.positive_data_quality=medium_expert --data.negative_data_quality=random --data.labeled_ratio=0.01
"""

import os

import numpy as np
import pyrallis
import torch
import torch.nn as nn
import torch.optim as optim

from utils.config import ClassifierConfig
from utils.results import save_result

from .algorithm import rank_inputs, test, train_PU_discard, train_PvU, validate
from .data import make_pu_loaders
from .estimator import BBE_estimator, p_probs, u_probs
from .model import Classifier, classifier_path


def estimate_alpha(net, p_loader, u_loader) -> float:
    """estimate of the fraction of target-domain samples in the unlabeled data"""
    pos_probs = p_probs(net, p_loader)
    unlabeled_probs, unlabeled_targets = u_probs(net, u_loader)
    return BBE_estimator(pos_probs, unlabeled_probs, unlabeled_targets)


@pyrallis.wrap()
def main(config: ClassifierConfig):
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    data = config.data
    positive_num = int(data.size * data.positive_ratio)
    negative_num = int(data.size * (1 - data.positive_ratio))
    unlabeled_num = int(data.size * (1 - data.labeled_ratio))
    alpha = (unlabeled_num - negative_num) / unlabeled_num  # fraction of target-domain samples in the unlabeled data
    beta = (positive_num + negative_num - unlabeled_num) / (positive_num + negative_num)  # fraction of labeled samples
    p_train, u_train, p_valid, u_valid, p_test, u_test = make_pu_loaders(
        config, alpha, beta, pos_size=positive_num + negative_num - unlabeled_num
    )

    net = Classifier(p_train.dataset.data.shape[-1], config.hidden_dims)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=config.lr, weight_decay=config.wd)

    # warm start: labeled vs unlabeled
    for epoch in range(config.warm_start_epochs):
        train_acc = train_PvU(net, p_train, u_train, optimizer, criterion)
        valid_acc = validate(net, u_valid)
        alpha_estimate = estimate_alpha(net, p_valid, u_valid)
        print(f"warm start epoch {epoch}: train acc {train_acc:.2f}, valid acc {valid_acc:.2f}, alpha {alpha_estimate:.4f}")

    # (TED)^n: the unlabeled samples most likely from the target domain are left out, then labeled vs unlabeled
    for epoch in range(config.epochs):
        keep_samples = rank_inputs(net, u_train, alpha_estimate, len(u_train.dataset))
        train_acc = train_PU_discard(net, p_train, u_train, optimizer, criterion, keep_samples)
        valid_acc = validate(net, u_valid)
        alpha_estimate = estimate_alpha(net, p_valid, u_valid)
        print(f"epoch {epoch}: train acc {train_acc:.2f}, valid acc {valid_acc:.2f}, alpha {alpha_estimate:.4f}")

    test_acc, target_test_acc, source_test_acc = test(net, u_test)
    print(f"test accuracy {test_acc:.2f} (target domain {target_test_acc:.2f}, source domain {source_test_acc:.2f})")
    name = (
        f"classifier_{config.env_name}_{data.shift}_{data.positive_data_quality}_vs_{data.negative_data_quality}_"
        f"pr{data.positive_ratio}_lr{data.labeled_ratio}_seed{config.seed}"
    )
    save_result(
        config,
        name,
        {
            "test_accuracy": float(test_acc),
            "test_accuracy_target": float(target_test_acc),
            "test_accuracy_source": float(source_test_acc),
        },
    )
    if config.save_model:
        path = classifier_path(config.env_name, data)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(net.state_dict(), path)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
