"""Shape-NODE: continuous shape estimator built on the Cosserat rod (Sec. II-B).

Along the arc length of each segment the backbone frame follows the rod kinematics, eq. (2):

    p' = R e3,      R' = R [u]x,      u' = h(s, u, q)

and the unknown parts of the rod model are learned:

* h is an MLP of the frame R, the curvature u, the augmented states a and the remaining length of the
  robot (the internal force of the external loads grows with it);
* the curvature at the base of each segment is the constant-curvature value of the design plus an MLP
  correction from all the actions.

The last layer of both MLPs starts at zero, so before training the Shape-NODE is exactly the Cosserat model
of the unloaded design (constant curvature); training learns the mismatch from shape data, eq. (10).
Each segment is integrated in normalised arc length sigma in [0, 1] (ds = l dsigma) with fixed-step RK4,
so a batch with different segment lengths shares the same steps; the backbone points are the RK4 nodes.
"""
import torch
import torch.nn as nn

from . import config


def mlp(n_in, n_out, hidden=256, layers=2, zero_last=True):
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.LeakyReLU()]
        d = hidden
    last = nn.Linear(d, n_out)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return nn.Sequential(*mods, last)


def hat(u):
    """[u]x for u = (ux, uy, 0), batched: (n, 2) -> (n, 3, 3)."""
    z = torch.zeros_like(u[:, 0])
    return torch.stack([torch.stack([z, z, u[:, 1]], -1),
                        torch.stack([z, z, -u[:, 0]], -1),
                        torch.stack([-u[:, 1], u[:, 0], z], -1)], 1)


class ShapeNODE(nn.Module):
    U_SCALE = 20.0       # [1/m]   curvature scale of the inputs
    DU_SCALE = 100.0     # [1/m^2] scale of the learned curvature rate
    DU0_SCALE = 10.0     # [1/m]   scale of the base-curvature correction

    def __init__(self, segments=3, n_aug=2, hidden=256, delta=config.DELTA_NOMINAL, length=config.SEGMENT_LENGTH,
                 pps=config.POINTS_PER_SEGMENT):
        super().__init__()
        self.segments, self.n_aug, self.pps = segments, n_aug, pps
        self.delta, self.length = delta, length
        self.f = mlp(9 + 2 + n_aug + 1, 2 + n_aug, hidden)            # h(s, u, q): u' and a'
        self.base = mlp(3 * segments, 2 * segments + n_aug, hidden)   # base curvature correction, a(0)

    # ---------------------------------------------------------------------------------------------------
    def prior_curvature(self, q):
        """Constant-curvature base curvature of every segment for the design cable offset: (n, S, 2)."""
        q = q.view(-1, self.segments, 3)
        l = self.length + q[..., 0]
        return torch.stack([-q[..., 2] / (self.delta * l), q[..., 1] / (self.delta * l)], -1)

    def _rhs(self, R, u, a, rem):
        n = R.shape[0]
        x = torch.cat([R.reshape(n, 9), u / self.U_SCALE, a, rem[:, None] / (self.length * self.segments)], 1)
        out = self.f(x)
        dp = R[:, :, 2]
        dR = R @ hat(u)
        return dp, dR, self.DU_SCALE * out[:, :2], out[:, 2:]

    def forward(self, q, frames=False):
        """Backbone points (n, S * pps + 1, 3) for actions q (n, 3 S); with frames=True also R at the tip."""
        n = q.shape[0]
        qs = q.view(n, self.segments, 3)
        lengths = self.length + qs[..., 0]
        total = lengths.sum(1)
        corr = self.base(q / 0.01)
        u0 = self.prior_curvature(q) + self.DU0_SCALE * corr[:, :2 * self.segments].view(n, self.segments, 2)
        p = q.new_zeros(n, 3)
        R = torch.eye(3, device=q.device, dtype=q.dtype).expand(n, 3, 3)
        a = corr[:, 2 * self.segments:]
        pts, s = [p], q.new_zeros(n)
        h = 1.0 / self.pps
        for j in range(self.segments):
            l = lengths[:, j]
            lc, lc3 = l[:, None], l[:, None, None]
            u = u0[:, j]
            for _ in range(self.pps):
                k1 = self._rhs(R, u, a, total - s)
                y2 = (p + 0.5 * h * lc * k1[0], R + 0.5 * h * lc3 * k1[1], u + 0.5 * h * lc * k1[2], a + 0.5 * h * lc * k1[3])
                k2 = self._rhs(y2[1], y2[2], y2[3], total - s - 0.5 * h * l)
                y3 = (p + 0.5 * h * lc * k2[0], R + 0.5 * h * lc3 * k2[1], u + 0.5 * h * lc * k2[2], a + 0.5 * h * lc * k2[3])
                k3 = self._rhs(y3[1], y3[2], y3[3], total - s - 0.5 * h * l)
                y4 = (p + h * lc * k3[0], R + h * lc3 * k3[1], u + h * lc * k3[2], a + h * lc * k3[3])
                k4 = self._rhs(y4[1], y4[2], y4[3], total - s - h * l)
                w = h / 6.0
                p = p + w * lc * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                R = R + w * lc3 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                u = u + w * lc * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
                a = a + w * lc * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
                s = s + h * l
                pts.append(p)
        P = torch.stack(pts, 1)
        return (P, R) if frames else P
