"""Shape models the Shape-NODE is compared with (Sec. V): all map the actions q to the same backbone points."""
import torch
import torch.nn as nn

from . import config
from .shape_node import mlp


class EndToEnd(nn.Module):
    """MLP from the actions straight to the backbone points."""

    def __init__(self, segments=3, hidden=256, pps=config.POINTS_PER_SEGMENT):
        super().__init__()
        self.segments, self.n = segments, segments * pps
        self.net = mlp(3 * segments, 3 * self.n, hidden, layers=3, zero_last=False)

    def forward(self, q):
        out = 0.1 * self.net(q / 0.01).view(-1, self.n, 3)
        return torch.cat([out.new_zeros(out.shape[0], 1, 3), out], 1)


class NeuralODE(nn.Module):
    """Neural ODE without the rod model: p' = f(p, a, q_j), with augmented states a for the orientation."""

    def __init__(self, segments=3, n_aug=6, hidden=256, length=config.SEGMENT_LENGTH, pps=config.POINTS_PER_SEGMENT):
        super().__init__()
        self.segments, self.n_aug, self.pps, self.length = segments, n_aug, pps, length
        self.f = mlp(3 + n_aug + 3, 3 + n_aug, hidden, zero_last=False)

    def _rhs(self, y, qj):
        return self.f(torch.cat([y[:, :3] / 0.1, y[:, 3:], qj / 0.01], 1))

    def forward(self, q):
        n = q.shape[0]
        qs = q.view(n, self.segments, 3)
        y = q.new_zeros(n, 3 + self.n_aug)
        pts, h = [y[:, :3]], 1.0 / self.pps
        for j in range(self.segments):
            l = (self.length + qs[:, j, 0])[:, None]
            for _ in range(self.pps):
                k1 = self._rhs(y, qs[:, j])
                k2 = self._rhs(y + 0.5 * h * l * k1, qs[:, j])
                k3 = self._rhs(y + 0.5 * h * l * k2, qs[:, j])
                k4 = self._rhs(y + h * l * k3, qs[:, j])
                y = y + h / 6.0 * l * (k1 + 2 * k2 + 2 * k3 + k4)
                pts.append(y[:, :3])
        return torch.stack(pts, 1)


class RNN(nn.Module):
    """GRU along the backbone: one step per point, input the actions of the segment, output the step."""

    def __init__(self, segments=3, hidden=256, pps=config.POINTS_PER_SEGMENT):
        super().__init__()
        self.segments, self.pps = segments, pps
        self.gru = nn.GRU(3 + segments, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, 3)

    def forward(self, q):
        n = q.shape[0]
        qs = q.view(n, self.segments, 1, 3).expand(n, self.segments, self.pps, 3) / 0.01
        seg = torch.eye(self.segments, device=q.device).view(1, self.segments, 1, self.segments)
        seg = seg.expand(n, self.segments, self.pps, self.segments)
        x = torch.cat([qs, seg], -1).reshape(n, self.segments * self.pps, -1)
        steps = 0.01 * self.out(self.gru(x)[0])
        pts = torch.cumsum(steps, 1)
        return torch.cat([pts.new_zeros(n, 1, 3), pts], 1)


class Prior(nn.Module):
    """Cosserat model of the unloaded design (constant curvature): the untrained Shape-NODE."""

    def __init__(self, segments=3):
        super().__init__()
        from .shape_node import ShapeNODE
        self.model = ShapeNODE(segments)

    def forward(self, q):
        return self.model(q)


MODELS = {"shape_node": None, "end_to_end": EndToEnd, "neural_ode": NeuralODE, "rnn": RNN}
