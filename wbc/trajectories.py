"""Reference tip trajectories of Sec. III (T = 100 samples), centred above the robot base."""
import numpy as np

Z0 = 0.12   # height of the planar trajectories [m]


def circle(t, T=100, r=0.05):
    w = 2 * np.pi * t / T
    return np.stack([r * np.cos(w), r * np.sin(w), Z0 + 0 * t], -1)


def square(t, T=100, side=0.06):
    h = side / 2
    corners = np.array([[h, h], [-h, h], [-h, -h], [h, -h], [h, h]])
    u = 4 * (t % T) / T
    k = np.minimum(u.astype(int), 3)
    xy = corners[k] + (u - k)[:, None] * (corners[k + 1] - corners[k])
    return np.concatenate([xy, np.full((len(t), 1), Z0)], 1)


def s_shape(t, T=100, a=0.03, b=0.05):
    return np.stack([a * np.cos(2 * np.pi * t / T), b * np.sin(4 * np.pi * t / T), Z0 + 0 * t], -1)


def ellipse(t, T=100, a=0.05, b=0.03):
    w = 2 * np.pi * t / T
    return np.stack([a * np.cos(w), b * np.sin(w), Z0 + 0.01 * np.sin(2 * w)], -1)


def helix(t, T=100, r=0.03, turns=2, z=(0.09, 0.13)):
    w = 2 * np.pi * turns * t / T
    return np.stack([r * np.cos(w), r * np.sin(w), z[0] + (z[1] - z[0]) * t / T], -1)


TRAJECTORIES = {"circle": circle, "square": square, "s_shape": s_shape, "ellipse": ellipse, "helix": helix}


def reference(name, T=100):
    t = np.arange(T + 1, dtype=float)
    return TRAJECTORIES[name](t, T)
