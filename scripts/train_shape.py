"""Train a shape model on shapes of the Cosserat robot, loss (10), and evaluate it.

    python3 scripts/train_shape.py --model shape_node --segments 3              # full action range
    python3 scripts/train_shape.py --model rnn --segments 3 --box train         # generalisation study

--box train trains on the smaller action box (config.TRAIN_BOX) and also tests outside it.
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
from wbc.baselines import NeuralODE, RNN, EndToEnd  # noqa: E402
from wbc.cosserat import CosseratRobot  # noqa: E402
from wbc.shape_node import ShapeNODE  # noqa: E402

MODELS = {"shape_node": ShapeNODE, "end_to_end": EndToEnd, "neural_ode": NeuralODE, "rnn": RNN}


def dataset(segments, box, n_train, n_test, seed=0):
    path = f"data/shapes_S{segments}_{box}.npz"
    if os.path.exists(path):
        d = np.load(path)
        if len(d["q_train"]) >= n_train:
            return {k: d[k] for k in d.files}
    rng = np.random.default_rng(seed + segments)
    robot = CosseratRobot.real(segments)
    inner = config.TRAIN_BOX if box == "train" else None
    d = {"q_train": config.sample_actions(rng, n_train, segments, inner),
         "q_test": config.sample_actions(rng, n_test, segments, inner)}
    if box == "train":
        d["q_ood"] = config.sample_outside(rng, n_test, segments)
    for k in list(d):
        d["p" + k[1:]] = robot.shape(d[k])
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(path, **d)
    return d


def errors(model, q, p, device):
    with torch.no_grad():
        pred = torch.cat([model(torch.tensor(q[i:i + 1000], dtype=torch.float32, device=device)).cpu()
                          for i in range(0, len(q), 1000)]).numpy()
    e = (pred - p)[:, 1:]          # all backbone points except the fixed base
    tip = np.linalg.norm(pred[:, -1] - p[:, -1], axis=1)
    return {"rmse_mm": (1e3 * np.sqrt((e ** 2).mean(axis=(0, 1)))).tolist(),
            "std_mm": (1e3 * e.reshape(-1, 3).std(0)).tolist(),
            "tip_mm": float(1e3 * tip.mean()), "tip_max_mm": float(1e3 * tip.max())}, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="shape_node", choices=list(MODELS))
    ap.add_argument("--segments", type=int, default=3)
    ap.add_argument("--box", default="full", choices=["full", "train"])
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = dataset(args.segments, args.box, args.n_train, 2000)
    model = MODELS[args.model](args.segments).to(device)
    q = torch.tensor(d["q_train"], dtype=torch.float32, device=device)
    p = torch.tensor(d["p_train"], dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=1e-5)
    name = f"{args.model}_S{args.segments}_{args.box}"
    log, t0 = [], time.time()
    for it in range(args.iters + 1):
        idx = torch.randint(0, len(q), (args.batch,), device=device)
        loss = ((model(q[idx]) - p[idx]) ** 2).sum(-1).mean()           # eq. (10), all backbone points
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 250 == 0:
            log.append([it, float(loss)])
            print(f"{name} it {it:6d}  loss {loss.item():.3e}  ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs("trainedModel", exist_ok=True)
    torch.save(model.state_dict(), f"trainedModel/{name}.pt")
    res = {"model": args.model, "segments": args.segments, "box": args.box, "train_time_s": time.time() - t0,
           "loss": log}
    res["test"], pred = errors(model, d["q_test"], d["p_test"], device)
    out = {"q": d["q_test"][:20], "p": d["p_test"][:20], "pred": pred[:20]}
    if "q_ood" in d:
        res["ood"], pred_ood = errors(model, d["q_ood"], d["p_ood"], device)
        out.update(q_ood=d["q_ood"][:20], p_ood=d["p_ood"][:20], pred_ood=pred_ood[:20])
    os.makedirs("results/shape", exist_ok=True)
    json.dump(res, open(f"results/shape/{name}.json", "w"), indent=1)
    np.savez_compressed(f"results/shape/{name}_samples.npz", **out)
    print(name, json.dumps({k: res[k] for k in res if k in ("test", "ood")}))


if __name__ == "__main__":
    main()
