"""Control-NODE: shape-aware whole-body control policy trained through the Shape-NODE (Sec. II-C).

The policy maps the current actions q, the backbone shape predicted by the Shape-NODE for them (downsampled),
the measured tip position x and the target g to the next actions, bounded with Tanh:

    q_k = c + r * tanh( pi([q_{k-1}, P(q_{k-1}), x_{k-1}, g_k]) )

It is trained in an MPC fashion: from random initial actions, the policy is rolled out for M steps through
the Shape-NODE along random target paths, and the loss (12) adds the tip error, the change of the actions,
the change of the shape and a terminal tip error. An optional obstacle term keeps the whole body away from
an obstacle.
"""
import torch
import torch.nn as nn

from . import config
from .shape_node import mlp


def downsample(P, m=10):
    idx = torch.linspace(0, P.shape[1] - 1, m + 1, device=P.device).round().long()[1:]
    return P[:, idx]


class ControlNODE(nn.Module):
    def __init__(self, segments=3, n_shape=10, hidden=256):
        super().__init__()
        self.segments, self.n_shape = segments, n_shape
        lo, hi = config.action_bounds(segments)
        self.register_buffer("center", torch.tensor((hi + lo) / 2, dtype=torch.float32))
        self.register_buffer("range", torch.tensor((hi - lo) / 2, dtype=torch.float32))
        self.net = mlp(3 * segments + 3 * n_shape + 3 + 3, 3 * segments, hidden, zero_last=False)

    def forward(self, q, shape, x, g):
        """q (n, 3S); shape (n, n_shape, 3) downsampled backbone; x, g (n, 3)."""
        z = torch.cat([(q - self.center) / self.range, shape.flatten(1) / 0.1, x / 0.1, (g - x) / 0.01], 1)
        return self.center + self.range * torch.tanh(self.net(z))


WEIGHTS = dict(alpha=5000.0, beta=100.0, gamma=200.0, lam=1000.0)   # Table I


def rollout_loss(policy, shape_node, q0, targets, noise=0.00033, obstacle=None, r_safe=0.015, w_obs=1e5,
                 weights=WEIGHTS):
    """Loss (12) for M-step rollouts. q0 (n, 3S); targets (n, M, 3); obstacle (3,) or None."""
    q = q0
    P = shape_node(q)
    tip_err = obs = 0.0
    loss = 0.0
    M = targets.shape[1]
    for k in range(M):
        x = P[:, -1] + noise * torch.randn_like(P[:, -1])
        q_new = policy(q, downsample(P, policy.n_shape), x, targets[:, k])
        P_new = shape_node(q_new)
        e = ((P_new[:, -1] - targets[:, k]) ** 2).sum(-1).mean()
        loss = loss + weights["alpha"] * e + weights["beta"] * ((q_new - q) ** 2).sum(-1).mean() \
            + weights["gamma"] * ((P_new - P) ** 2).sum(-1).mean()
        if obstacle is not None:
            d = torch.linalg.norm(P_new - obstacle, dim=-1)
            pen = (torch.relu(r_safe - d) ** 2).sum(-1).mean()
            loss = loss + w_obs * pen
            obs = obs + pen
        tip_err = tip_err + e
        q, P = q_new, P_new
    loss = loss + weights["lam"] * ((P[:, -1] - targets[:, -1]) ** 2).sum(-1).mean()
    return loss, (tip_err / M) ** 0.5, obs
