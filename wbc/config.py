"""Robot, actions and sampling shared by the models, the training scripts and the evaluation."""
import numpy as np

SEGMENT_LENGTH = 0.05          # rest length of a segment [m]
EI = 300e3 * 7.363e-9          # bending stiffness [N m^2]
GJ = 70e3 * 1.4726e-8          # torsional stiffness [N m^2]
DELTA_NOMINAL = 7.5e-3         # cable offset of the design [m]: used by the Cosserat prior of the Shape-NODE
POINTS_PER_SEGMENT = 10        # backbone points per segment (equal arc length)

# The robot the models are trained and tested on: Cosserat rod under its own weight and a payload,
# with a cable offset that differs from the design value.
REAL = dict(delta=7.0e-3, tip_load=(0.0, 0.0, -0.005 * 9.81), distributed_load=(0.0, 0.0, -1.0))

# Action of a segment: [extension, pull of cable 1, pull of cable 2] [m]
ACTION_LOW = np.array([-0.015, -0.012, -0.012])
ACTION_HIGH = np.array([0.015, 0.012, 0.012])
# Smaller box used to test generalisation (train inside, test outside)
TRAIN_BOX = np.array([0.015, 0.008, 0.008])


def action_bounds(segments):
    return np.tile(ACTION_LOW, segments), np.tile(ACTION_HIGH, segments)


def sample_actions(rng, n, segments, box=None):
    hi = np.tile(ACTION_HIGH if box is None else box, segments)
    return rng.uniform(-hi, hi, size=(n, 3 * segments))


def sample_outside(rng, n, segments, inner=TRAIN_BOX):
    """Actions inside the full range with at least one cable pull outside the training box."""
    out = []
    while len(out) < n:
        a = sample_actions(rng, 4 * n, segments)
        pulls = np.abs(a.reshape(-1, segments, 3)[:, :, 1:])
        keep = (pulls > inner[1]).any(axis=(1, 2))
        out.extend(a[keep])
    return np.array(out[:n])
