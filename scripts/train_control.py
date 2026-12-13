"""Train the Control-NODE through a trained Shape-NODE, loss (12).

    python3 scripts/train_control.py                                   # shape-aware policy
    python3 scripts/train_control.py --obstacle 0.03 0 0.07            # with an obstacle at that point
    python3 scripts/train_control.py --shape prior --name control_cc   # policy on the constant-curvature model
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wbc import config  # noqa: E402
from wbc.control_node import ControlNODE, rollout_loss  # noqa: E402
from wbc.shape_node import ShapeNODE  # noqa: E402


def load_shape_node(path, segments, device):
    sn = ShapeNODE(segments).to(device)
    if path != "prior":
        sn.load_state_dict(torch.load(path, map_location=device))
    for p in sn.parameters():
        p.requires_grad_(False)
    return sn.eval()


def sample_batch(sn, n, segments, horizon, device, gen):
    lo, hi = (torch.tensor(b, dtype=torch.float32, device=device) for b in config.action_bounds(segments))
    q0 = lo + (hi - lo) * torch.rand(n, 3 * segments, device=device, generator=gen)
    q0 = 0.9 * q0
    with torch.no_grad():
        x0 = sn(q0)[:, -1]
    offset = 0.005 * (2 * torch.rand(n, 3, device=device, generator=gen) - 1)
    v = torch.randn(n, 3, device=device, generator=gen)
    v = v / v.norm(dim=1, keepdim=True) * 0.004 * torch.rand(n, 1, device=device, generator=gen)
    k = torch.arange(1, horizon + 1, device=device, dtype=torch.float32)
    targets = x0[:, None] + offset[:, None] + k[None, :, None] * v[:, None]
    return q0, targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="trainedModel/shape_node_S3_full.pt", help="Shape-NODE weights or 'prior'")
    ap.add_argument("--segments", type=int, default=3)
    ap.add_argument("--obstacle", type=float, nargs=3, default=None)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true", help="torch.compile the Shape-NODE (faster on GPU)")
    args = ap.parse_args()
    name = args.name or ("control_obstacle" if args.obstacle else "control_node")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=device).manual_seed(args.seed)
    sn = load_shape_node(args.shape, args.segments, device)
    policy = ControlNODE(args.segments).to(device)
    sn_train = torch.compile(sn) if args.compile else sn
    obstacle = None if args.obstacle is None else torch.tensor(args.obstacle, device=device)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=1e-5)
    log, t0 = [], time.time()
    for it in range(args.iters + 1):
        q0, targets = sample_batch(sn, args.batch, args.segments, args.horizon, device, gen)
        loss, tip_rmse, obs = rollout_loss(policy, sn_train, q0, targets, obstacle=obstacle)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 100 == 0:
            log.append([it, loss.item(), 1e3 * tip_rmse.item()])
            print(f"{name} it {it:5d} loss {loss.item():.4e} tip rmse {1e3 * tip_rmse.item():.2f} mm "
                  f"obstacle {float(obs):.2e} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs("trainedModel", exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "shape": args.shape, "obstacle": args.obstacle,
                "segments": args.segments}, f"trainedModel/{name}.pt")
    os.makedirs("results/control", exist_ok=True)
    json.dump({"name": name, "log": log, "train_time_s": time.time() - t0, "obstacle": args.obstacle},
              open(f"results/control/train_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
