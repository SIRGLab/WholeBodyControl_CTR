import ctypes
import os

import numpy as np
import pytest
import torch

from wbc import config
from wbc.baselines import EndToEnd, NeuralODE, RNN
from wbc.control_node import ControlNODE, downsample, rollout_loss
from wbc.cosserat import CosseratRobot
from wbc.shape_node import ShapeNODE
from wbc.trajectories import TRAJECTORIES, reference

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_prior_shape_node_is_the_unloaded_cosserat_model():
    rng = np.random.default_rng(0)
    q = config.sample_actions(rng, 50, 3)
    cc = CosseratRobot(3).shape(q)
    P = ShapeNODE(3).double()(torch.tensor(q)).detach().numpy()
    assert np.abs(P - cc).max() < 1e-5


def test_real_robot_differs_from_the_prior():
    q = config.sample_actions(np.random.default_rng(1), 50, 3)
    err = np.linalg.norm(CosseratRobot.real(3).shape(q)[:, -1] - CosseratRobot(3).shape(q)[:, -1], axis=1)
    assert err.mean() > 3e-3


def test_warm_start_gives_the_same_shape():
    robot = CosseratRobot.real(3)
    q = config.sample_actions(np.random.default_rng(2), 1, 3)
    a = robot.shape(q)
    b = robot.shape(q * 1.01, warm=True)
    c = CosseratRobot.real(3).shape(q * 1.01)
    assert np.abs(b - c).max() < 1e-9 and np.abs(a - b).max() > 0


@pytest.mark.parametrize("cls", [ShapeNODE, EndToEnd, NeuralODE, RNN])
def test_shape_models_output_layout(cls):
    m = cls(2)
    P = m(torch.zeros(4, 6))
    assert P.shape == (4, 21, 3)
    assert torch.allclose(P[:, 0], torch.zeros(4, 3))


def test_policy_actions_stay_in_bounds():
    pi = ControlNODE(3)
    with torch.no_grad():
        for p in pi.parameters():
            p.mul_(50)
        q = pi(torch.zeros(64, 9), torch.zeros(64, 10, 3), torch.rand(64, 3), torch.rand(64, 3))
    lo, hi = config.action_bounds(3)
    assert (q.numpy() >= lo - 1e-6).all() and (q.numpy() <= hi + 1e-6).all()


def test_rollout_loss_backpropagates_to_the_policy():
    sn = ShapeNODE(3)
    pi = ControlNODE(3)
    loss, tip, _ = rollout_loss(pi, sn, torch.zeros(8, 9), torch.full((8, 3, 3), 0.1),
                                obstacle=torch.tensor([0.0, 0.0, 0.1]))
    loss.backward()
    assert all(p.grad is not None for p in pi.parameters())


def test_downsample_indices():
    P = torch.arange(31.0).view(1, 31, 1).expand(1, 31, 3)
    assert downsample(P)[0, :, 0].tolist() == [3.0 * k for k in range(1, 11)]


def test_trajectories_close():
    for name in ["circle", "square", "s_shape", "ellipse"]:
        g = reference(name)
        assert np.allclose(g[0], g[-1], atol=1e-12), name
    assert set(TRAJECTORIES) >= {"circle", "square", "s_shape", "ellipse", "helix"}


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "trainedModel", "wbc_models.bin")),
                    reason="exported models not found")
def test_cpp_runtime_matches_pytorch():
    lib = ctypes.CDLL(os.path.join(ROOT, "cpp", "build", "libwbc.so"))
    lib.wbc_models_load.restype = ctypes.c_void_p
    lib.wbc_models_load.argtypes = [ctypes.c_char_p]
    h = lib.wbc_models_load(os.path.join(ROOT, "trainedModel", "wbc_models.bin").encode())
    assert h
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    sn = ShapeNODE(3).double()
    sn.load_state_dict(torch.load(os.path.join(ROOT, "trainedModel", "shape_node_S3_full.pt"), map_location="cpu"))
    ck = torch.load(os.path.join(ROOT, "trainedModel", "control_node.pt"), map_location="cpu")
    pi = ControlNODE(3)
    pi.load_state_dict(ck["state_dict"])
    pi = pi.double()
    q = config.sample_actions(np.random.default_rng(3), 5, 3)
    out = np.zeros((5, 31, 3))
    lib.wbc_shape_node(ctypes.c_void_p(h), 5, ptr(np.ascontiguousarray(q)), ptr(out))
    with torch.no_grad():
        P = sn(torch.tensor(q))
        assert np.abs(P.numpy() - out).max() < 1e-9
        shape = downsample(P)
        x, g = P[:, -1].numpy(), P[:, -1].numpy() + 0.003
        qn = pi(torch.tensor(q), shape, torch.tensor(x), torch.tensor(g)).numpy()
    for i in range(5):
        y = np.zeros(9)
        lib.wbc_policy(ctypes.c_void_p(h), ptr(np.ascontiguousarray(q[i])), ptr(np.ascontiguousarray(shape[i].numpy())),
                       ptr(np.ascontiguousarray(x[i])), ptr(np.ascontiguousarray(g[i])), ptr(y))
        assert np.abs(y - qn[i]).max() < 1e-9
    lib.wbc_models_free(ctypes.c_void_p(h))
