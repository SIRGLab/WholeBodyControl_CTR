"""Export a trained Shape-NODE and Control-NODE for the C++ runtime (cpp/include/wbc/nn.hpp).

    python3 scripts/export_models.py --shape trainedModel/shape_node_S3_full.pt \
        --policy trainedModel/control_node.pt --out trainedModel/wbc_models.bin
"""
import argparse
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from wbc.control_node import ControlNODE  # noqa: E402
from wbc.shape_node import ShapeNODE  # noqa: E402


def write(path, tensors):
    with open(path, "wb") as f:
        f.write(b"WBC1")
        for name, v in tensors.items():
            v = np.ascontiguousarray(np.asarray(v, dtype=np.float64).ravel())
            b = name.encode()
            f.write(struct.pack("<i", len(b)) + b + struct.pack("<q", v.size))
            f.write(v.tobytes())


def export(shape_path, policy_path, out, segments=3):
    sn = ShapeNODE(segments)
    sn.load_state_dict(torch.load(shape_path, map_location="cpu"))
    ck = torch.load(policy_path, map_location="cpu")
    pi = ControlNODE(ck.get("segments", segments))
    pi.load_state_dict(ck["state_dict"])
    t = {}
    for k, v in sn.state_dict().items():
        t["shape." + k] = v.numpy()
    for k, v in pi.state_dict().items():
        t["policy." + k] = v.numpy()
    t.update({"shape.segments": [sn.segments], "shape.n_aug": [sn.n_aug], "shape.pps": [sn.pps],
              "shape.delta": [sn.delta], "shape.length": [sn.length], "shape.u_scale": [sn.U_SCALE],
              "shape.du_scale": [sn.DU_SCALE], "shape.du0_scale": [sn.DU0_SCALE],
              "policy.segments": [pi.segments], "policy.n_shape": [pi.n_shape]})
    write(out, t)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="trainedModel/shape_node_S3_full.pt")
    ap.add_argument("--policy", default="trainedModel/control_node.pt")
    ap.add_argument("--out", default="trainedModel/wbc_models.bin")
    a = ap.parse_args()
    print("wrote", export(a.shape, a.policy, a.out))
