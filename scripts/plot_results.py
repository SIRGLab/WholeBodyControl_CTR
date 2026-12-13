"""Figures for the README from results/shape and results/control.

    python3 scripts/plot_results.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                                            "#008a17", "#6a4ce2", "#ec4647")
SEG = [INK, "#b23a3a", "#1f3f9a", GREEN]
plt.rcParams.update({
    "font.size": 12, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 160,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def ax3d(fig, pos, title, lim=0.1, zlim=(0.0, 0.2)):
    ax = fig.add_subplot(*pos, projection="3d")
    ax.set_title(title, pad=0)
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_zlim(*zlim)
    ax.set_xticks([-lim / 2, 0, lim / 2]), ax.set_yticks([-lim / 2, 0, lim / 2])
    ax.set_box_aspect((1, 1, (zlim[1] - zlim[0]) / (2 * lim)))
    ax.view_init(22, -55)
    ax.tick_params(labelsize=9)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((0.97, 0.97, 0.97))
    return ax


def body(ax, P, S, alpha=1.0, lw=3.0, color=None):
    pps = (len(P) - 1) // S
    for j in range(S):
        seg = P[j * pps: (j + 1) * pps + 1]
        ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color or SEG[j], lw=lw, alpha=alpha, solid_capstyle="round")


# ------------------------------------------------------------------ 1. shape prediction, 1-4 segments
fig = plt.figure(figsize=(16, 4.6))
rows = []
for S in range(1, 5):
    f = f"results/shape/shape_node_S{S}_full"
    if not os.path.exists(f + ".json"):
        continue
    r = json.load(open(f + ".json"))
    d = np.load(f + "_samples.npz")
    lim = {1: 0.05, 2: 0.08, 3: 0.12, 4: 0.15}[S]
    ax = ax3d(fig, (1, 4, S), f"{S} segment{'s' if S > 1 else ''}", lim, (-0.03 * S, 0.055 * S))
    for i in range(5):
        body(ax, d["pred"][i], S, alpha=0.45, lw=7.0, color=BLUE)
        body(ax, d["p"][i], S, lw=2.4)
    ax.text2D(0.03, 0.9, f"RMSE {np.mean(r['test']['rmse_mm']):.3f} mm", transform=ax.transAxes, color=INK,
              fontsize=11)
    rows.append((S, r))
fig.text(0.5, 0.0, "Solid: Cosserat robot (ground truth)   ·   wide blue: Shape-NODE prediction", ha="center",
         color=INK2)
fig.savefig(f"{OUT}/shape_prediction.png")
plt.close(fig)

# ------------------------------------------------------------------ 2. comparison and generalisation
NAMES = {"shape_node": "Shape-NODE (ours)", "neural_ode": "Neural ODE", "rnn": "RNN", "end_to_end": "End-to-end"}
COL = {"shape_node": BLUE, "neural_ode": AQUA, "rnn": ORANGE, "end_to_end": MAGENTA}
models = [m for m in NAMES if os.path.exists(f"results/shape/{m}_S3_train.json")]
if models:
    R = {m: json.load(open(f"results/shape/{m}_S3_train.json")) for m in models}
    fig = plt.figure(figsize=(15, 4.8))
    ax = fig.add_subplot(1, 2, 1)
    x = np.arange(2)
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        v = [np.mean(R[m]["test"]["rmse_mm"]), np.mean(R[m]["ood"]["rmse_mm"])]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, v, w * 0.92, color=COL[m], label=NAMES[m])
        for b_, vv in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, vv * 1.12, f"{vv:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["inside the training range", "outside the training range"])
    ax.set_ylabel("backbone RMSE [mm]")
    ax.set_title("Shape estimation, three segments")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax2 = ax3d(fig, (1, 2, 2), "Unseen actions: ground truth (black) and predictions", 0.12, (-0.05, 0.17))
    d = {m: np.load(f"results/shape/{m}_S3_train_samples.npz") for m in models}
    for i in range(3):
        body(ax2, d[models[0]]["p_ood"][i], 3, lw=3.5, color=INK)
        for m in models:
            body(ax2, d[m]["pred_ood"][i], 3, lw=2.0, alpha=0.9, color=COL[m])
    fig.savefig(f"{OUT}/shape_comparison.png")
    plt.close(fig)

# ------------------------------------------------------------------ 3. trajectory tracking
if os.path.exists("results/control/evaluation.json"):
    E = json.load(open("results/control/evaluation.json"))
    T = np.load("results/control/traces.npz")
    TITLES = {"circle": "Circle", "square": "Square", "s_shape": "S-shape", "ellipse": "Ellipse"}
    fig = plt.figure(figsize=(16, 4.8))
    for i, name in enumerate(TITLES):
        ax = ax3d(fig, (1, 4, i + 1), TITLES[name], 0.08, (0.0, 0.16))
        g = T[f"{name}_goal"][20:]
        for B in T[f"{name}_closed_loop_body"][4::3]:
            body(ax, B, 3, alpha=0.35, lw=2.2)
        ax.plot(g[:, 0], g[:, 1], g[:, 2], "o", color=RED, ms=3, label="reference")
        tip = T[f"{name}_closed_loop_tip"][20:]
        ax.plot(tip[:, 0], tip[:, 1], tip[:, 2], color=BLUE, lw=2.5, label="robot tip")
        ax.text2D(0.03, 0.9, f"error {E['tracking'][name]['closed_loop']['error_mm']:.2f} mm",
                  transform=ax.transAxes, fontsize=11)
    h, l_ = ax.get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=2, fontsize=11)
    fig.savefig(f"{OUT}/tracking.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    methods = [("closed_loop", "Control-NODE, closed loop (ours)", BLUE),
               ("open_loop", "Shape-NODE Jacobian, open loop", AQUA),
               ("cc_policy", "Policy on constant curvature", MAGENTA)]
    x = np.arange(len(TITLES))
    for i, (m, lab, c) in enumerate(methods):
        v = [E["tracking"][n][m]["error_mm"] for n in TITLES]
        s = [E["tracking"][n][m]["error_std_mm"] for n in TITLES]
        bars = ax.bar(x + (i - 1) * 0.27, v, 0.25, color=c, label=lab, yerr=s, capsize=3, ecolor=INK2)
        for b_, vv in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, vv + 0.4, f"{vv:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(TITLES.values())
    ax.set_ylabel("tip error [mm]")
    ax.set_title("Tracking on the loaded Cosserat robot")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    g = T["square_goal"][20:]
    ax.plot(1e3 * g[:, 0], 1e3 * g[:, 1], "o", color=RED, ms=3.5, label="reference")
    for m, lab, c in methods:
        tip = T[f"square_{m}_tip"][20:]
        ax.plot(1e3 * tip[:, 0], 1e3 * tip[:, 1], color=c, lw=2.4, label=lab.split(",")[0])
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]"), ax.set_ylabel("y [mm]")
    ax.set_title("Square, top view")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/tracking_comparison.png")
    plt.close(fig)

    # payload
    fig = plt.figure(figsize=(14, 5))
    ax = ax3d(fig, (1, 2, 1), "Helix with added payloads", 0.06, (0.06, 0.15))
    g = T["helix_goal"][20:]
    ax.plot(g[:, 0], g[:, 1], g[:, 2], "o", color=RED, ms=2.5, label="reference")
    pc = {0: BLUE, 5: AQUA, 10: ORANGE, 20: VIOLET}
    for grams, c in pc.items():
        tip = T[f"helix_{grams}g_tip"][20:]
        ax.plot(tip[:, 0], tip[:, 1], tip[:, 2], color=c, lw=2, label=f"+{grams} g")
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax = fig.add_subplot(1, 2, 2)
    gr = [0, 5, 10, 20]
    cl = [E["payload"][str(k)]["closed_loop"]["error_mm"] for k in gr]
    ol = [E["payload"][str(k)]["open_loop"]["error_mm"] for k in gr]
    ax.plot(gr, ol, "s--", color=AQUA, lw=2.5, ms=8, label="Shape-NODE Jacobian, open loop")
    ax.plot(gr, cl, "o-", color=BLUE, lw=2.5, ms=8, label="Control-NODE, closed loop (ours)")
    for k, v in zip(gr, cl):
        ax.text(k, v + 0.35, f"{v:.2f}", ha="center", fontsize=10, color=BLUE)
    ax.set_xlabel("added payload [g]")
    ax.set_ylabel("tip error [mm]")
    ax.set_ylim(0, max(ol) * 1.2)
    ax.set_xticks(gr)
    ax.set_title("Robustness to payloads")
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/payload.png")
    plt.close(fig)

    # obstacle
    if E["obstacle"]:
        o = np.array(E["obstacle"]["position"])
        fig = plt.figure(figsize=(16, 5))
        u, v = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
        k = 1
        for name in ["circle", "square"]:
            for m, lab in [("without_obstacle_term", "standard policy"), ("with_obstacle_term", "obstacle-aware policy")]:
                ax = ax3d(fig, (1, 4, k), f"{name.capitalize()}, {lab}", 0.08, (0.0, 0.16))
                k += 1
                r = 0.008
                ax.plot_surface(o[0] + r * np.cos(u) * np.sin(v), o[1] + r * np.sin(u) * np.sin(v),
                                o[2] + r * np.cos(v), color=GREEN, alpha=0.9, linewidth=0)
                for B in T[f"obstacle_{name}_{m}_body"][5::2]:
                    body(ax, B, 3, alpha=0.3, lw=2)
                g = T[f"obstacle_{name}_goal"][20:]
                ax.plot(g[:, 0], g[:, 1], g[:, 2], "o", color=RED, ms=2.5)
                res = E["obstacle"][name][m]
                ax.text2D(0.02, 0.88, f"closest {res['min_distance_mm']:.1f} mm\nerror {res['error_mm']:.1f} mm",
                          transform=ax.transAxes, fontsize=10)
        fig.savefig(f"{OUT}/obstacle.png")
        plt.close(fig)
print("figures in", OUT)
