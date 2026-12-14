import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PARAMS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "params")


class Classifier(nn.Module):
    """MLP on (s, a, s'). Output: logits of the target domain (class 0) and the source domain (class 1)."""

    def __init__(self, input_dim: int, hidden_dims=(256, 256)):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc3 = nn.Linear(hidden_dims[1], 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def classifier_path(env_name: str, data) -> str:
    """where train.py saves the classifier of the data setting and offlinerl/train.py loads it from"""
    return os.path.join(
        PARAMS_DIR,
        "classifier",
        env_name,
        data.shift,
        f"{data.positive_data_quality}_vs_{data.negative_data_quality}",
        f"pr{data.positive_ratio}_lr{data.labeled_ratio}.pt",
    )


def to_sas(data: dict) -> np.ndarray:
    """classifier input: (s, a, s')"""
    return np.concatenate([data["observations"], data["actions"], data["next_observations"]], axis=1)


def classify(net: nn.Module, data: dict, batch_size=None) -> np.ndarray:
    """True for the transitions that the classifier assigns to the target domain"""
    x = to_sas(data).astype(np.float32)
    net.eval()
    with torch.no_grad():
        if batch_size is None:
            logits = net(torch.from_numpy(x)).numpy()
        else:
            logits = np.concatenate(
                [net(torch.from_numpy(x[i : i + batch_size])).numpy() for i in range(0, len(x), batch_size)]
            )
    return np.argmax(logits, axis=1) == 0
