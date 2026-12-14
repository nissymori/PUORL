"""PU learning with (TED)^n (https://arxiv.org/abs/2111.00980), modified from https://github.com/acmi-lab/PU_learning.
Label 0: target domain (positive). Label 1: unlabeled, or source domain (negative)."""

import numpy as np
import torch


def predict(net, inputs):
    return torch.nn.functional.softmax(net(inputs.to(torch.float32)), dim=-1).argmax(1)


def validate(net, u_loader):
    """accuracy (%) on unlabeled data with its true labels"""
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for _, inputs, _, true_targets in u_loader:
            correct += np.sum(predict(net, inputs).eq(true_targets).numpy())
            total += true_targets.size(0)
    return 100.0 * correct / total


def test(net, u_loader):
    """accuracy (%) on unlabeled data with its true labels: all samples, target-domain samples, source-domain samples"""
    net.eval()
    correct, positive_correct, negative_correct = 0, 0, 0
    total, positive, negative = 0, 0, 0
    with torch.no_grad():
        for _, inputs, _, true_targets in u_loader:
            correct_preds = predict(net, inputs).eq(true_targets)
            total += true_targets.size(0)
            positive += (true_targets == 0).sum().item()
            negative += (true_targets == 1).sum().item()
            correct += np.sum(correct_preds.numpy())
            positive_correct += np.sum(correct_preds[(true_targets == 0).numpy()].numpy())
            negative_correct += np.sum(correct_preds[(true_targets == 1).numpy()].numpy())
    return 100.0 * correct / total, 100.0 * positive_correct / positive, 100.0 * negative_correct / negative


def train_step(net, optimizer, criterion, p_inputs, p_targets, u_inputs, u_targets):
    optimizer.zero_grad()
    inputs = torch.cat((p_inputs, u_inputs), dim=0).to(torch.float32)
    targets = torch.cat((p_targets, u_targets), dim=0)
    outputs = net(inputs)
    p_loss = criterion(outputs[: len(p_targets)], p_targets)
    u_loss = criterion(outputs[len(p_targets) :], u_targets)
    loss = (p_loss + u_loss) / 2.0
    loss.backward()
    optimizer.step()
    _, predicted = outputs.max(1)
    return np.sum(predicted.eq(targets).numpy()), targets.size(0)


def train_PvU(net, p_loader, u_loader, optimizer, criterion):
    """one epoch of labeled (0) vs unlabeled (1) classification; returns the training accuracy (%)"""
    net.train()
    correct, total = 0, 0
    for (_, p_inputs, p_targets), (_, u_inputs, u_targets, _) in zip(p_loader, u_loader):
        c, t = train_step(net, optimizer, criterion, p_inputs, p_targets, u_inputs, u_targets)
        correct, total = correct + c, total + t
    return 100.0 * correct / total


def train_PU_discard(net, p_loader, u_loader, optimizer, criterion, keep_samples):
    """one epoch of labeled (0) vs unlabeled (1) classification without the unlabeled samples that rank_inputs
    discards; returns the training accuracy (%)"""
    net.train()
    correct, total = 0, 0
    for (_, p_inputs, p_targets), (u_index, u_inputs, u_targets, _) in zip(p_loader, u_loader):
        optimizer.zero_grad()
        u_idx = np.where(keep_samples[u_index.numpy()] == 1)[0]
        if len(u_idx) < 1:
            continue
        c, t = train_step(net, optimizer, criterion, p_inputs, p_targets, u_inputs[u_idx], u_targets[u_idx])
        correct, total = correct + c, total + t
    return 100.0 * correct / total


def rank_inputs(net, u_loader, alpha: float, u_size: int):
    """keep_samples: 0 for the fraction alpha of the unlabeled samples with the highest target-domain probability,
    1 for the others"""
    net.eval()
    output_probs = np.zeros(u_size)
    keep_samples = np.ones_like(output_probs)
    with torch.no_grad():
        for idx, inputs, _, _ in u_loader:
            probs = torch.nn.functional.softmax(net(inputs.to(torch.float32)), dim=-1)[:, 0]
            output_probs[idx.numpy()] = probs.numpy().squeeze()
    sorted_idx = np.argsort(output_probs)
    keep_samples[sorted_idx[u_size - int(alpha * u_size) :]] = 0
    return keep_samples
