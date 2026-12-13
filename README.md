# Synergistic Shape Estimation and Shape-Aware Whole-Body Control for Continuum Robots

<div align="center">
  <img src="readme_assets/ctr_obs.gif" alt="Whole-body control with obstacle avoidance" width="800">
</div>

<p align="center">
  <a href="https://arxiv.org/abs/2501.03859"><b>Paper (ICRA 2025)</b></a> &nbsp;·&nbsp;
  <a href="https://youtu.be/SIR7hVi_Bd0"><b>Video</b></a> &nbsp;·&nbsp;
  <a href="https://youtu.be/aZWfDQK9hpI"><b>Experiments</b></a>
</p>

This repository implements a framework for learning shape estimation and a shape-aware whole-body control policy for
tendon-driven continuum robots. It is built from two Augmented Neural ODEs (ANODEs):

- **Shape-NODE** estimates the continuous backbone shape. It is built on the Cosserat rod model, so it starts from
  the physics and learns only the mismatch between the model and the robot.
- **Control-NODE** uses that shape to learn a whole-body control policy. The policy is trained in a Model Predictive
  Control (MPC) fashion through the Shape-NODE, and it can also learn to keep the whole body away from obstacles.

![Framework](readme_assets/framework.png)

The repository has three parts:

| Part | Contents |
|---|---|
| `wbc/` | PyTorch implementation of the Shape-NODE, the Control-NODE and the loss (12). Also includes the baselines (end-to-end, Neural ODE, RNN) and the reference trajectories. |
| `cpp/` | C++17 library. It contains the Cosserat rod model of the robot under loads with its shooting solvers, plus a real-time runtime for the trained Shape-NODE and Control-NODE (about 0.65 ms per control step on one CPU core). |
| `scripts/` | Data generation and training, closed-loop evaluation, export to C++, and figures. |

---

## Method

### Shape-NODE

The backbone frame $T(s)=(R,\,p)$ follows the Cosserat rod kinematics, eq. (2):

$$
p' = R\,e_3,\qquad R' = R\,[u]_\times,\qquad u' = h(s,\,u,\,q).
$$

The rod kinematics are kept exact, and the unknown parts are learned from shape data:

- $h$ is an MLP of the frame, the curvature, the augmented states and the remaining robot length. The internal force
  of the external loads depends on that length.
- The curvature at the base of each segment is the constant-curvature value of the design, plus an MLP correction
  computed from all the actions.

Both MLPs start with a zero last layer, so the untrained Shape-NODE **is** the Cosserat model of the unloaded
robot. Training learns the mismatch with the loss $\lVert\hat p(S_k)-p(S_k)\rVert$ (eq. 10) over the whole
backbone. Each segment is integrated with fixed-step RK4 in normalised arc length. This lets a whole batch, with
different segment lengths, share the same steps without masking.

### Control-NODE

The policy reads the current actions $q$, the backbone predicted by the Shape-NODE (10 points), the measured tip
$x$ and the target $g$. Its output is the next actions, bounded by Tanh to the actuator limits. The policy is rolled
out for $M=5$ steps through the Shape-NODE along random target paths, and trained with eq. (12):

$$
\mathcal L = \sum_{k=1}^{M} \alpha\lVert \hat x(t_k)-g(t_k)\rVert^2 + \beta\lVert \hat q(t_k)-q(t_{k-1})\rVert^2
+ \gamma\lVert \hat p(S_k)-p(S_{k-1})\rVert^2 + \lambda\lVert \hat x(t_M)-g(t_M)\rVert^2 ,
$$

The weights are $\alpha,\beta,\gamma,\lambda = 5000, 100, 200, 1000$ (Table I). Gaussian noise
$\mathcal N(0, 0.00033^2)$ is added to the observed tip. For obstacle avoidance, a smooth penalty is added on every
backbone point that comes within 15 mm of the obstacle.

### Robot

The simulated robot has three 50 mm segments, each driven by two cables. The action of a segment is
`[extension, pull 1, pull 2]`. Shapes come from the Cosserat rod model under the robot's own weight (1 N/m) and a
5 g payload, with a 7.0 mm cable offset against the design value of 7.5 mm. The Shape-NODE prior knows only the
unloaded design, which puts it about 10 mm off at the tip before training.

## Results

### Shape estimation

Each Shape-NODE was trained on 20 000 shapes for 10 000 iterations and tested on 2000 unseen actions.

![Shape prediction](results/figures/shape_prediction.png)

| Robot | RMSE x / y / z (mm) | STD x / y / z (mm) | Mean tip error (mm) |
|---|---|---|---:|
| One segment | 0.004 / 0.004 / 0.005 | 0.004 / 0.004 / 0.005 | 0.013 |
| Two segments | 0.028 / 0.028 / 0.031 | 0.028 / 0.028 / 0.031 | 0.087 |
| Three segments | 0.064 / 0.064 / 0.070 | 0.064 / 0.064 / 0.070 | 0.19 |
| Four segments | 0.123 / 0.124 / 0.131 | 0.123 / 0.124 / 0.131 | 0.37 |

**Comparison and generalisation.** All four models were trained on the same data, with cable pulls of at most
8 mm. They were then tested inside that range and outside it, with pulls of up to 12 mm.

![Shape comparison](results/figures/shape_comparison.png)

| Model | RMSE inside the training range | RMSE outside the training range | Tip error outside |
|---|---:|---:|---:|
| **Shape-NODE (ours)** | **0.06 mm** | **0.13 mm** | **0.35 mm** |
| RNN | 0.24 mm | 2.15 mm | 6.8 mm |
| End-to-end | 0.67 mm | 3.84 mm | 9.5 mm |
| Neural ODE | 0.73 mm | 4.32 mm | 13.2 mm |

### Trajectory tracking

The Control-NODE drives the loaded Cosserat robot in closed loop. The paths are a circle (radius 50 mm), a square
(side 60 mm), an S-shape ($a=30$ mm, $b=50$ mm) and an ellipse, each 100 samples long. Results are averaged over 5
runs with measurement noise.

![Tracking](results/figures/tracking.png)

| Trajectory | RMSE x / y / z (mm) | Mean tip error (mm) |
|---|---|---:|
| Circle | 0.37 / 0.44 / 0.41 | 0.65 ± 0.27 |
| Square | 0.44 / 0.37 / 0.42 | 0.66 ± 0.27 |
| S-shape | 0.44 / 0.45 / 0.54 | 0.75 ± 0.34 |
| Ellipse | 0.41 / 0.41 / 0.42 | 0.66 ± 0.27 |

**Open loop and closed loop.** The open-loop controller follows the reference with $\dot q = J^+\dot x$, using the
Jacobian of the Shape-NODE. The closed-loop Control-NODE stays below 1 mm on every path. It also beats the same
policy trained on the constant-curvature model, which shows the value of the learned shape.

![Tracking comparison](results/figures/tracking_comparison.png)

| Trajectory | Control-NODE, closed loop (ours) | Shape-NODE Jacobian, open loop | Policy on constant curvature |
|---|---:|---:|---:|
| Circle | **0.65 mm** | 2.37 mm | 1.38 mm |
| Square | **0.66 mm** | 1.45 mm | 1.08 mm |
| S-shape | **0.75 mm** | 5.87 mm | 1.30 mm |
| Ellipse | **0.66 mm** | 1.97 mm | 1.14 mm |

### Payloads

The robot follows a helix while 0–20 g are added to its tip. The policy was trained without these payloads, but the
closed-loop error stays at 0.86 mm.

![Payload](results/figures/payload.png)

### Obstacle avoidance

An obstacle sits where the body of the robot passes during the circle, at (24, 0, 85) mm. The obstacle-aware
policy keeps the whole body away from it, while the tip error stays below 1 mm.

![Obstacle](results/figures/obstacle.png)

| Trajectory | Policy | Closest body distance | Tip error |
|---|---|---:|---:|
| Circle | standard | 1.3 mm | 0.68 mm |
| Circle | obstacle-aware | **18.8 mm** | 0.85 mm |
| Square | standard | 14.6 mm | 0.70 mm |
| Square | obstacle-aware | **29.3 mm** | 0.77 mm |

### Real robot (from the paper)

The robot has a flexible backbone with spacers. A camera at the base tracks an ArUco marker on the tip.

| Trajectory | RMSE x / y / z (mm) |
|---|---|
| Circle | 3.11 / 3.41 / 3.23 |
| Square | 5.04 / 4.31 / 4.81 |
| S-shape | 2.12 / 2.22 / 1.83 |
| Ellipse | 3.16 / 3.82 / 2.18 |

Closed loop reached 2.65 ± 1.74 mm, against 9.27 ± 1.06 mm in open loop. The other approaches scored 4.65 mm (RNN),
6.60 mm (end-to-end) and 3.05 mm (Neural ODE).

<p align="center">
  <img src="readme_assets/real_robot_tracking.png" width="45%">
  <img src="readme_assets/real_robot_payload.png" width="42%">
</p>

---

## Installation

```bash
git clone https://github.com/SIRGLab/WholeBodyControl_CTR.git
cd WholeBodyControl_CTR
pip install -r requirements.txt
./cpp/build.sh          # Cosserat robot and C++ runtime; uses $CXX, c++, clang++ or `pip install ziglang`
```

CMake also works: `cmake -S cpp -B cpp/build && cmake --build cpp/build`.

## Usage

Trained models are in `trainedModel/`:

| File | Contents |
|---|---|
| `shape_node_S{1..4}_full.pt` | Shape-NODEs for one to four segments. |
| `control_node.pt` | The shape-aware Control-NODE. |
| `control_obstacle.pt` | The obstacle-aware Control-NODE. |
| `control_cc.pt` | The policy trained on constant curvature. |
| `wbc_models.bin` | Shape-NODE and Control-NODE exported for C++. |

```python
import numpy as np, torch
from wbc.shape_node import ShapeNODE
from wbc.control_node import ControlNODE, downsample

sn = ShapeNODE(3); sn.load_state_dict(torch.load("trainedModel/shape_node_S3_full.pt"))
ck = torch.load("trainedModel/control_node.pt")
policy = ControlNODE(3); policy.load_state_dict(ck["state_dict"])

q = torch.zeros(1, 9)                         # [extension, pull 1, pull 2] per segment [m]
P = sn(q)                                     # backbone: (1, 31, 3)
x, g = P[:, -1], torch.tensor([[0.03, 0.0, 0.12]])
q_next = policy(q, downsample(P), x, g)       # next actions towards g
```

### Reproducing the results

```bash
python3 scripts/train_shape.py --model shape_node --segments 3              # Table II (also --segments 1, 2, 4)
python3 scripts/train_shape.py --model rnn --segments 3 --box train         # comparison: shape_node, end_to_end, neural_ode, rnn
python3 scripts/train_control.py --compile                                  # Control-NODE
python3 scripts/train_control.py --compile --obstacle 0.024 0 0.085         # obstacle-aware policy
python3 scripts/train_control.py --compile --shape prior --name control_cc  # policy on constant curvature
python3 scripts/evaluate_control.py                                         # closed-loop tests
python3 scripts/export_models.py && ./cpp/build/wbc_closed_loop trainedModel/wbc_models.bin results/control
python3 scripts/plot_results.py
./cpp/build/wbc_tests && python3 -m pytest tests
```

The training scripts generate their shape data with the C++ Cosserat model and use a GPU when one is available.
`--compile` uses `torch.compile` and needs a C compiler.

## Citation

```bibtex
@inproceedings{kasaei2025synergistic,
  title     = {A Synergistic Framework for Learning Shape Estimation and Shape-Aware Whole-Body Control Policy for Continuum Robots},
  author    = {Kasaei, Mohammadreza and Alambeigi, Farshid and Khadem, Mohsen},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2501.03859}
}
```

## License

MIT License.

## Acknowledgments

This work is supported by the Medical Research Council [MR/T023252/1].
