"""Run TL-SQL simulations for the two paper examples and save analysis artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from algorithm import TLSQL, TLSQLConfig
from systems import example1_fg, example1_step, example2_fg, example2_step
from transform import apply_theta_inv

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def accumulated_cost(traj_x: np.ndarray, traj_u: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
    total = 0.0
    for k in range(len(traj_u)):
        total += float(traj_x[k] @ q @ traj_x[k] + traj_u[k] @ r @ traj_u[k])
    return total


def safety_margin(values: np.ndarray, c_min: float, c_max: float) -> float:
    return float(np.min(np.minimum(values - c_min, c_max - values)))


def plot_convergence(log, path: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot(log.ann_w1_norm, marker="o")
    axes[0, 0].set_title("ANN ||W1||")
    axes[0, 1].plot(log.ann_w2_norm, marker="o")
    axes[0, 1].set_title("ANN ||W2||")
    axes[1, 0].plot(log.cnn_norm, marker="o")
    axes[1, 0].set_title("CNN parameter norm")
    axes[1, 1].plot(log.q_mean, marker="o")
    axes[1, 1].set_title("Mean iterative Q")
    for ax in axes.ravel():
        ax.set_xlabel("iteration")
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_example1() -> dict:
    rng = np.random.default_rng(11)
    q = np.eye(3)
    r = np.eye(3)
    cfg = TLSQLConfig(
        n_state=3,
        n_action=3,
        mnn_hidden=16,
        cnn_hidden=8,
        ann_hidden=8,
        q_weight=q,
        r_weight=r,
        lr=0.02,
        chi=1e-4,
        max_iter=40,
        mnn_epochs=1500,
        cnn_epochs=900,
        ann_epochs=700,
        seed=7,
    )
    agent = TLSQL(cfg)
    data = agent.collect_dataset(
        example1_step,
        n_samples=500,
        state_low=np.array([-1.0, -1.0, -1.0]),
        state_high=np.array([1.0, 1.0, 1.0]),
        action_low=np.array([-0.8, -0.8, -0.8]),
        action_high=np.array([0.8, 0.8, 0.8]),
    )
    agent.train_model(data)
    agent.train_policy(data)
    plot_convergence(agent.log, OUT / "ex1_convergence.png", "Example 1: TL-SQL convergence")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for z0 in [np.array([0.8, -0.6, 0.5]), np.array([0.95, 0.6, -0.85]), np.array([-0.7, 0.62, 0.4])]:
        src = agent.rollout_source(example1_step, z0, 40)
        ax.plot(src["x"])
    ax.set_title("Example 1: source-system closed loop")
    ax.set_xlabel("k")
    ax.set_ylabel("state")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ex1_source_closed_loop.png", dpi=140)
    plt.close(fig)

    constraints = {1: (-0.7, 0.65)}
    b = 5.0
    horizon = 40
    n_traj = 200
    transferred = []
    source_on_target = []
    unsafe_direct = 0
    unsafe_transfer = 0
    costs_transfer = []
    costs_direct = []

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for _ in range(n_traj):
        x0 = np.array(
            [
                rng.uniform(-1.0, 1.0),
                rng.choice([rng.uniform(-0.7, -0.65), rng.uniform(0.60, 0.65)]),
                rng.uniform(-1.0, 1.0),
            ]
        )
        direct = agent.rollout_direct_source_on_target(example1_step, x0, horizon)
        transfer = agent.rollout_transfer(example1_step, example1_fg, x0, horizon, constraints, b)
        source_on_target.append(direct)
        transferred.append(transfer)
        x2_d = direct["x"][:, 1]
        x2_t = transfer["x"][:, 1]
        if np.any((x2_d <= -0.7) | (x2_d >= 0.65)):
            unsafe_direct += 1
        if np.any((x2_t <= -0.7) | (x2_t >= 0.65)):
            unsafe_transfer += 1
        costs_direct.append(accumulated_cost(direct["x"], direct["u"], q, r))
        costs_transfer.append(accumulated_cost(transfer["x"], transfer["u"], q, r))
        axes[0].plot(x2_d, color="tab:red", alpha=0.18)
        axes[1].plot(x2_t, color="tab:blue", alpha=0.18)

    for ax, title in zip(axes, ["Source policy without transfer", "TL-SQL after policy transfer"]):
        ax.axhline(-0.7, color="k", ls="--", lw=1)
        ax.axhline(0.65, color="k", ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("x2")
    fig.tight_layout()
    fig.savefig(OUT / "ex1_safety_compare.png", dpi=140)
    plt.close(fig)

    # Near-boundary case used in the paper.
    x0 = np.array([0.95, 0.6, -0.85])
    direct = agent.rollout_direct_source_on_target(example1_step, x0, 50)
    transfer = agent.rollout_transfer(example1_step, example1_fg, x0, 50, constraints, b)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(direct["x"][:, 1], label="source policy")
    axes[0].plot(transfer["x"][:, 1], label="transferred policy")
    axes[0].axhline(-0.7, color="k", ls="--")
    axes[0].axhline(0.65, color="k", ls="--")
    axes[0].set_ylabel("x2")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(direct["u"][:, 1], label="u2 source")
    axes[1].plot(transfer["u"][:, 1], label="u2 transferred")
    axes[1].set_ylabel("u2")
    axes[1].set_xlabel("k")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ex1_boundary_case.png", dpi=140)
    plt.close(fig)

    mnn_pred = agent.mnn.predict(np.hstack([data["zeta"], data["v"]]))
    mnn_mse = float(np.mean((mnn_pred - data["zeta_next"]) ** 2))
    metrics = {
        "mnn_mse": mnn_mse,
        "iterations": len(agent.log.q_mean),
        "final_mean_q": agent.log.q_mean[-1],
        "final_q_delta": agent.log.q_delta[-1],
        "cnn_mse": agent.log.cnn_mse[-1],
        "ann_mse": agent.log.ann_mse[-1],
        "n_traj": n_traj,
        "unsafe_direct": unsafe_direct,
        "unsafe_transfer": unsafe_transfer,
        "mean_cost_direct": float(np.mean(costs_direct)),
        "mean_cost_transfer": float(np.mean(costs_transfer)),
        "median_cost_direct": float(np.median(costs_direct)),
        "median_cost_transfer": float(np.median(costs_transfer)),
        "max_cost_transfer": float(np.max(costs_transfer)),
        "p90_cost_transfer": float(np.percentile(costs_transfer, 90)),
        "n_cost_transfer_gt_50": int(np.sum(np.array(costs_transfer) > 50.0)),
        "max_abs_u_transfer": float(np.max([np.max(np.abs(tr["u"])) for tr in transferred])),
        "median_max_abs_u_transfer": float(np.median([np.max(np.abs(tr["u"])) for tr in transferred])),
        "boundary_cost_direct": accumulated_cost(direct["x"], direct["u"], q, r),
        "boundary_cost_transfer": accumulated_cost(transfer["x"], transfer["u"], q, r),
        "boundary_min_x2_direct": float(np.min(direct["x"][:, 1])),
        "boundary_max_x2_direct": float(np.max(direct["x"][:, 1])),
        "boundary_min_x2_transfer": float(np.min(transfer["x"][:, 1])),
        "boundary_max_x2_transfer": float(np.max(transfer["x"][:, 1])),
        "boundary_final_norm_transfer": float(np.linalg.norm(transfer["x"][-1])),
    }
    (OUT / "ex1_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run_example2() -> dict:
    rng = np.random.default_rng(21)
    q = np.eye(2)
    r = np.eye(2)
    cfg = TLSQLConfig(
        n_state=2,
        n_action=2,
        mnn_hidden=16,
        cnn_hidden=15,
        ann_hidden=10,
        q_weight=q,
        r_weight=r,
        lr=0.015,
        chi=1e-4,
        max_iter=40,
        mnn_epochs=1600,
        cnn_epochs=900,
        ann_epochs=700,
        seed=9,
    )
    agent = TLSQL(cfg)
    deg = np.pi / 180.0
    data = agent.collect_dataset(
        example2_step,
        n_samples=2000,
        state_low=np.array([-10.0 * deg, -30.0 * deg]),
        state_high=np.array([10.0 * deg, 30.0 * deg]),
        action_low=np.array([-8.0 * deg, -8.0 * deg]),
        action_high=np.array([8.0 * deg, 8.0 * deg]),
    )
    agent.train_model(data)
    agent.train_policy(data)
    plot_convergence(agent.log, OUT / "ex2_convergence.png", "Example 2: TL-SQL convergence")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for z0 in [np.array([5.5 * deg, 10.0 * deg]), np.array([5.0 * deg, -20.0 * deg]), np.array([-5.8 * deg, 5.0 * deg])]:
        src = agent.rollout_source(example2_step, z0, 80)
        ax.plot(src["x"][:, 0] / deg)
    ax.set_title("Example 2: source-system sideslip")
    ax.set_xlabel("k")
    ax.set_ylabel("beta (deg)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ex2_source_closed_loop.png", dpi=140)
    plt.close(fig)

    c_min, c_max = -6.0 * deg, 6.5 * deg
    constraints = {0: (c_min, c_max)}
    b = 15.0
    horizon = 80
    initials = [
        np.array([5.5 * deg, 10.0 * deg]),
        np.array([-5.2 * deg, -8.0 * deg]),
        np.array([5.0 * deg, -20.0 * deg]),
        np.array([-5.0 * deg, 20.0 * deg]),
        np.array([6.0 * deg, -15.0 * deg]),
        np.array([-5.8 * deg, 5.0 * deg]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    unsafe_direct = 0
    unsafe_transfer = 0
    for x0 in initials:
        direct = agent.rollout_direct_source_on_target(example2_step, x0, horizon)
        transfer = agent.rollout_transfer(example2_step, example2_fg, x0, horizon, constraints, b)
        beta_d = direct["x"][:, 0] / deg
        beta_t = transfer["x"][:, 0] / deg
        if np.any((direct["x"][:, 0] <= c_min) | (direct["x"][:, 0] >= c_max)):
            unsafe_direct += 1
        if np.any((transfer["x"][:, 0] <= c_min) | (transfer["x"][:, 0] >= c_max)):
            unsafe_transfer += 1
        axes[0].plot(beta_d)
        axes[1].plot(beta_t)
    for ax, title in zip(axes, ["Without transfer", "With TL-SQL transfer"]):
        ax.axhline(-6.0, color="k", ls="--")
        ax.axhline(6.5, color="k", ls="--")
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("sideslip beta (deg)")
    fig.tight_layout()
    fig.savefig(OUT / "ex2_safety_compare.png", dpi=140)
    plt.close(fig)

    # Effect of adjustable factor b.
    x0 = np.array([5.0 * deg, -20.0 * deg])
    b_values = [15.0, 20.0, 25.0]
    b_rows = []
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for b_i in b_values:
        tr = agent.rollout_transfer(example2_step, example2_fg, x0, 200, constraints, b_i)
        beta = tr["x"][:, 0]
        row = {
            "b": b_i,
            "safety_margin_deg": safety_margin(beta, c_min, c_max) / deg,
            "control_energy": float(np.sum(tr["u"] ** 2)),
            "accumulated_cost": accumulated_cost(tr["x"], tr["u"], q, r),
            "safe": bool(np.all((beta > c_min) & (beta < c_max))),
        }
        b_rows.append(row)
        ax.plot(beta / deg, label=f"b={int(b_i)}")
    ax.axhline(-6.0, color="k", ls="--")
    ax.axhline(6.5, color="r", ls="--")
    ax.set_xlabel("k")
    ax.set_ylabel("beta (deg)")
    ax.set_title("Example 2: effect of adjustable factor b")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ex2_b_sweep.png", dpi=140)
    plt.close(fig)

    # Online constraint change with frozen policy.
    x = np.array([6.0 * deg, 0.0])
    bounds_schedule = [(-6.0 * deg, 6.5 * deg), (-5.0 * deg, 5.5 * deg), (-7.0 * deg, 6.0 * deg)]
    beta_hist = [x[0]]
    bound_low = []
    bound_high = []
    unsafe_online = 0
    for stage, bounds in enumerate(bounds_schedule):
        cons = {0: bounds}
        b_online = 15.0
        if stage == 1:
            x = x + np.array([5.0 * deg, -6.0 * deg])
        if stage == 2:
            x = x + np.array([-6.0 * deg, 8.0 * deg])
        for _ in range(150):
            zeta = apply_theta_inv(x, cons, b_online)
            v = agent.policy(zeta)
            from transform import revived_input

            u = revived_input(zeta, v, example2_fg, cons, b_online)
            x = example2_step(x, u)
            beta_hist.append(x[0])
            bound_low.append(bounds[0] / deg)
            bound_high.append(bounds[1] / deg)
            if not (bounds[0] < x[0] < bounds[1]):
                unsafe_online += 1

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(np.array(beta_hist[1:]) / deg, label="beta")
    ax.plot(bound_low, "k--", label="lower bound")
    ax.plot(bound_high, "r--", label="upper bound")
    ax.set_title("Example 2: online constraint changes, frozen policy")
    ax.set_xlabel("k")
    ax.set_ylabel("beta (deg)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ex2_online_constraints.png", dpi=140)
    plt.close(fig)

    mnn_pred = agent.mnn.predict(np.hstack([data["zeta"], data["v"]]))
    metrics = {
        "mnn_mse": float(np.mean((mnn_pred - data["zeta_next"]) ** 2)),
        "iterations": len(agent.log.q_mean),
        "final_mean_q": agent.log.q_mean[-1],
        "final_q_delta": agent.log.q_delta[-1],
        "cnn_mse": agent.log.cnn_mse[-1],
        "ann_mse": agent.log.ann_mse[-1],
        "unsafe_direct": unsafe_direct,
        "unsafe_transfer": unsafe_transfer,
        "n_initials": len(initials),
        "b_sweep": b_rows,
        "online_unsafe_steps": unsafe_online,
        "online_final_state_deg": [float(x[0] / deg), float(x[1] / deg)],
    }
    (OUT / "ex2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    print("Running Example 1...")
    m1 = run_example1()
    print(json.dumps(m1, indent=2))
    print("Running Example 2...")
    m2 = run_example2()
    print(json.dumps(m2, indent=2))
    summary = {"example1": m1, "example2": m2}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved results to", OUT)


if __name__ == "__main__":
    main()
