"""Discrete controls and reproducibility utilities."""

import random

import numpy as np
import torch
import torch.nn.functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def onehot_from_logits(logits):
    # Ties map to a single deterministic action (the first argmax).
    return F.one_hot(logits.argmax(-1), logits.shape[-1]).to(logits.dtype)


def gumbel_softmax(logits, temperature=1.0, hard=False):
    return F.gumbel_softmax(logits, tau=temperature, hard=hard, dim=-1)


@torch.no_grad()
def soft_update(target, online, tau):
    for x, y in zip(target.parameters(), online.parameters()):
        x.lerp_(y, tau)
