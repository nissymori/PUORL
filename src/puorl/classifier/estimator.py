"""BBE estimator of the mixture proportion (https://arxiv.org/abs/2111.00980), modified from
https://github.com/acmi-lab/PU_learning"""

import numpy as np
import torch


def p_probs(net, p_loader) -> np.ndarray:
    """target-domain probabilities of the labeled samples"""
    net.eval()
    pp_probs = None
    with torch.no_grad():
        for _, inputs, _ in p_loader:
            probs = torch.nn.functional.softmax(net(inputs.to(torch.float32)), dim=-1)[:, 0].numpy().squeeze()
            pp_probs = probs if pp_probs is None else np.concatenate((pp_probs, probs), axis=0)
    return pp_probs


def u_probs(net, u_loader):
    """class probabilities and true labels of the unlabeled samples"""
    net.eval()
    pu_probs, pu_targets = None, None
    with torch.no_grad():
        for _, inputs, _, targets in u_loader:
            probs = torch.nn.functional.softmax(net(inputs.to(torch.float32)), dim=-1).numpy().squeeze()
            if pu_probs is None:
                pu_probs, pu_targets = probs, targets.numpy().squeeze()
            else:
                pu_probs = np.concatenate((pu_probs, probs))
                pu_targets = np.concatenate((pu_targets, targets.numpy().squeeze()))
    return pu_probs, pu_targets


def DKW_bound(x, y, t, m, n, delta=0.1, gamma=0.01):
    temp = np.sqrt(np.log(1 / delta) / 2 / n) + np.sqrt(np.log(1 / delta) / 2 / m)
    bound = temp * (1 + gamma) / (y / n)
    return t, t - bound, t + bound


def BBE_estimator(pdata_probs, udata_probs, udata_targets):
    """estimate of the fraction of target-domain samples in the unlabeled data"""
    p_indices = np.argsort(pdata_probs)
    sorted_p_probs = pdata_probs[p_indices]
    u_indices = np.argsort(udata_probs[:, 0])
    sorted_u_probs = udata_probs[:, 0][u_indices]

    sorted_u_probs = sorted_u_probs[::-1]
    sorted_p_probs = sorted_p_probs[::-1]
    num = len(sorted_u_probs)

    estimate_arr, upper_cfb, lower_cfb = [], [], []
    i, j = 0, 0
    while i < num:
        start_interval = sorted_u_probs[i]
        if i < num - 1 and start_interval > sorted_u_probs[i + 1]:
            pass
        else:
            i += 1
            continue
        while j < len(sorted_p_probs) and sorted_p_probs[j] >= start_interval:
            j += 1
        if j > 1 and i > 1:
            t = (i) * 1.0 * len(sorted_p_probs) / j / len(sorted_u_probs)
            estimate, lower, upper = DKW_bound(i, j, t, len(sorted_u_probs), len(sorted_p_probs))
            estimate_arr.append(estimate)
            upper_cfb.append(upper)
            lower_cfb.append(lower)
        i += 1

    if len(upper_cfb) != 0:
        return estimate_arr[np.argmin(upper_cfb)]
    return 0.0
