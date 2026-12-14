"""Labeled (positive) and unlabeled data for PU learning, split into training, validation and test data."""

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from utils.data import load_data, shuffle

from .model import to_sas


class PositiveData(torch.utils.data.Dataset):
    """labeled target-domain data; items: (index, input, label 0)"""

    def __init__(self, data):
        self.data = data
        self.index = np.arange(len(data))
        self.labels = np.zeros(len(data), dtype=np.int_)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.index[idx], self.data[idx], self.labels[idx]


class UnlabeledData(torch.utils.data.Dataset):
    """unlabeled data; items: (index, input, label 1, true label: 0 = target domain, 1 = source domain)"""

    def __init__(self, pos_data, neg_data):
        self.data = np.concatenate((pos_data, neg_data), axis=0)
        self.index = np.arange(len(self.data))
        self.true_labels = np.concatenate(
            (np.zeros(pos_data.shape[0], dtype=np.int_), np.ones(neg_data.shape[0], dtype=np.int_)), axis=0
        )
        self.labels = np.ones_like(self.true_labels, dtype=np.int_)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.index[idx], self.data[idx], self.labels[idx], self.true_labels[idx]


def pu_split(p_data, n_data, pos_size: int, alpha: float, beta: float):
    """pos_size labeled target-domain samples, and unlabeled samples of which a fraction alpha is from the target
    domain; beta is the fraction of labeled samples"""
    unlabel_size = int((1 - beta) * pos_size / beta)
    assert pos_size + int(unlabel_size * alpha) <= len(p_data) + 1
    assert int(unlabel_size * (1 - alpha)) <= len(n_data) + 1
    pos_data = p_data[:pos_size]
    unlabel_pos_data = p_data[pos_size : pos_size + int(unlabel_size * alpha)]
    unlabel_neg_data = n_data[: int(unlabel_size * (1 - alpha))]
    return PositiveData(pos_data), UnlabeledData(unlabel_pos_data, unlabel_neg_data)


def make_pu_loaders(config, alpha: float, beta: float, pos_size: int):
    """data loaders of the labeled and unlabeled data: training (80%), validation (10%) and test (10%)"""
    positive, negative = load_data(config.env_name, config.data)
    positive_data = to_sas(shuffle(positive))
    negative_data = to_sas(shuffle(negative))

    train_pos, val_test_pos = train_test_split(positive_data, test_size=0.2, random_state=42)
    val_pos, test_pos = train_test_split(val_test_pos, test_size=0.5, random_state=42)
    train_neg, val_test_neg = train_test_split(negative_data, test_size=0.2, random_state=42)
    val_neg, test_neg = train_test_split(val_test_neg, test_size=0.5, random_state=43)

    loaders = []
    for p_data, n_data, size in [
        (train_pos, train_neg, int(pos_size * 0.8)),
        (val_pos, val_neg, int(pos_size * 0.1)),
        (test_pos, test_neg, int(pos_size * 0.1)),
    ]:
        for dataset in pu_split(p_data, n_data, size, alpha, beta):
            loaders.append(torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True))
    return loaders  # p_train, u_train, p_valid, u_valid, p_test, u_test
