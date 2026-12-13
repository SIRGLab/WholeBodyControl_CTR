"""Closed-loop tests on the Cosserat robot (Secs. III-IV): trajectory tracking, open loop against closed loop,
payloads and obstacle avoidance.

    python3 scripts/evaluate_control.py

Every sample the Shape-NODE predicts the backbone for the current actions, the policy reads it with the
measured tip (Gaussian noise of 0.33 mm) and the next target, and the new actions are applied to the robot.
The robot starts straight; the 20 samples that bring the tip to the first point are not counted.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wbc import config  # noqa: E402
from wbc.control_node import ControlNODE, downsample  # noqa: E402
from wbc.cosserat import CosseratRobot  # noqa: E402
from wbc.shape_node import ShapeNODE  # noqa: E402
from wbc.trajectories import reference  # noqa: E402

DEV = "cpu"
APPROACH = 20
NOISE = 0.00033
RUNS = 5
TRAJ = ["circle", "square", "s_shape", "ellipse"]
OBSTACLE_FILE = "trainedModel/obstacle.json"


def load_shape(path, S=3):
    sn = ShapeNODE(S).double()
    if path != "prior":
        sn.load_state_dict(torch.load(path, map_location=DEV))
    return sn.eval()


def load_policy(path):
    ck = torch.load(path, map_location=DEV)
    pi = ControlNODE(ck["segments"])
    pi.load_state_dict(ck["state_dict"])
    return pi.double().eval(), ck


def goals_for(ref, start):
    a = np.arange(1, APPROACH + 1)[:, None] / APPROACH
    return np.concatenate([start + a * (ref[0] - start), ref[1:]])


def closed_loop(policy, sn, ref, robot, seed=0, noise=NOISE):
    rng = np.random.default_rng(seed)
    S = sn.segments
    q = np.zeros(3 * S)
    body = robot.shape(q)[0]
    goals = goals_for(ref, body[-1])
    tips, bodies, actions = [], [], []
    with torch.no_grad():
        for g in goals:
            qt = torch.tensor(q[None])
            P = sn(qt)
            x = body[-1] + noise * rng.standard_normal(3)
            q = policy(qt, downsample(P, policy.n_shape), torch.tensor(x[None]), torch.tensor(g[None]))[0].numpy()
            body = robot.shape(q, warm=True)[0]
            tips.append(body[-1]), bodies.append(body), actions.append(q)
    return goals, np.array(tips), np.array(bodies), np.array(actions)


def jacobian_open_loop(sn, ref, robot, damping=1e-6):
    """Open loop, q' = J^+ x' with the Jacobian of the Shape-NODE (Sec. IV-C), after a Shape-NODE inverse
    kinematics solve for the first point."""
    S = sn.segments
    lo, hi = config.action_bounds(S)

    def tip_and_J(q):
        qt = torch.tensor(q, requires_grad=True)
        J = torch.autograd.functional.jacobian(lambda z: sn(z[None])[0, -1], qt)
        with torch.no_grad():
            return sn(qt[None])[0, -1].numpy(), J.numpy()

    q = np.zeros(3 * S)
    start = robot.shape(q)[0, -1]
    for g in goals_for(ref, start)[:APPROACH]:          # model-based approach, open loop
        for _ in range(3):
            x, J = tip_and_J(q)
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), g - x), lo, hi)
    tips, bodies = [], []
    goals = goals_for(ref, start)
    for k, g in enumerate(goals):
        if k >= APPROACH:
            _, J = tip_and_J(q)
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), g - goals[k - 1]), lo, hi)
        body = robot.shape(q, warm=True)[0]
        tips.append(body[-1]), bodies.append(body)
    return goals, np.array(tips), np.array(bodies), None


def errors(goals, tips):
    e = (tips - goals)[APPROACH:]
    return np.sqrt((e ** 2).mean(0)), np.linalg.norm(e, axis=1)


def summarise(runs):
    rm = np.array([r[0] for r in runs])
    en = np.concatenate([r[1] for r in runs])
    return {"rmse_mm": (1e3 * rm.mean(0)).tolist(), "std_mm": (1e3 * rm.std(0)).tolist(),
            "error_mm": float(1e3 * en.mean()), "error_std_mm": float(1e3 * en.std())}


def min_distance(bodies, o):
    return float(np.linalg.norm(bodies[APPROACH:] - o, axis=-1).min())


def main():
    sn = load_shape("trainedModel/shape_node_S3_full.pt")
    prior = load_shape("prior")
    ours, _ = load_policy("trainedModel/control_node.pt")
    cc_policy, _ = load_policy("trainedModel/control_cc.pt")
    robot = CosseratRobot.real(3)
    res, traces = {"tracking": {}, "payload": {}, "obstacle": {}}, {}

    for name in TRAJ:
        ref = reference(name)
        out = {}
        for method, fn in [("closed_loop", lambda s: closed_loop(ours, sn, ref, robot, s)),
                           ("cc_policy", lambda s: closed_loop(cc_policy, prior, ref, robot, s))]:
            runs = []
            for seed in range(RUNS):
                g, tips, bodies, _ = fn(seed)
                runs.append(errors(g, tips))
                if seed == 0:
                    traces[f"{name}_{method}_tip"], traces[f"{name}_{method}_body"] = tips, bodies[::5]
                    traces[f"{name}_goal"] = g
            out[method] = summarise(runs)
        g, tips, bodies, _ = jacobian_open_loop(sn, ref, robot)
        out["open_loop"] = summarise([errors(g, tips)])
        traces[f"{name}_open_loop_tip"] = tips
        res["tracking"][name] = out
        print(name, {m: round(v["error_mm"], 2) for m, v in out.items()}, flush=True)

    ref = reference("helix")
    for grams in [0, 5, 10, 20]:
        robot_p = CosseratRobot.real(3, tip_load=(0, 0, -(0.005 + grams / 1000) * 9.81))
        runs = []
        for seed in range(RUNS):
            g, tips, bodies, _ = closed_loop(ours, sn, ref, robot_p, seed)
            runs.append(errors(g, tips))
            if seed == 0:
                traces[f"helix_{grams}g_tip"], traces["helix_goal"] = tips, g
        g, tips, _, _ = jacobian_open_loop(sn, ref, robot_p)
        res["payload"][str(grams)] = {"closed_loop": summarise(runs), "open_loop": summarise([errors(g, tips)])}
        print("payload", grams, "g", round(res["payload"][str(grams)]["closed_loop"]["error_mm"], 2), flush=True)

    if os.path.exists("trainedModel/control_obstacle.pt"):
        avoid, ck = load_policy("trainedModel/control_obstacle.pt")
        o = np.array(ck["obstacle"])
        res["obstacle"]["position"] = o.tolist()
        for name in ["circle", "square"]:
            ref = reference(name)
            out = {}
            for method, pol in [("without_obstacle_term", ours), ("with_obstacle_term", avoid)]:
                g, tips, bodies, _ = closed_loop(pol, sn, ref, robot, 0)
                rm, en = errors(g, tips)
                out[method] = {"rmse_mm": (1e3 * rm).tolist(), "error_mm": float(1e3 * en.mean()),
                               "min_distance_mm": 1e3 * min_distance(bodies, o)}
                traces[f"obstacle_{name}_{method}_tip"] = tips
                traces[f"obstacle_{name}_{method}_body"] = bodies[::4]
                traces[f"obstacle_{name}_goal"] = g
            res["obstacle"][name] = out
            print("obstacle", name, {m: (round(v["error_mm"], 2), round(v["min_distance_mm"], 1))
                                     for m, v in out.items()}, flush=True)

    os.makedirs("results/control", exist_ok=True)
    json.dump(res, open("results/control/evaluation.json", "w"), indent=1)
    np.savez_compressed("results/control/traces.npz", **traces)


if __name__ == "__main__":
    main()
