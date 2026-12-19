"""Transfer-learning-based safe Q-learning (TL-SQL)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nn import MLP
from transform import apply_theta, apply_theta_inv, revived_input


@dataclass
class TLSQLConfig:
    n_state: int
    n_action: int
    mnn_hidden: int
    cnn_hidden: int
    ann_hidden: int
    q_weight: np.ndarray
    r_weight: np.ndarray
    lr: float
    chi: float = 1e-5
    max_iter: int = 40
    mnn_epochs: int = 800
    cnn_epochs: int = 250
    ann_epochs: int = 250
    action_opt_steps: int = 30
    action_opt_lr: float = 0.08
    seed: int = 7


@dataclass
class TrainLog:
    q_mean: list[float] = field(default_factory=list)
    q_delta: list[float] = field(default_factory=list)
    mnn_mse: list[float] = field(default_factory=list)
    cnn_mse: list[float] = field(default_factory=list)
    ann_mse: list[float] = field(default_factory=list)
    ann_w1_norm: list[float] = field(default_factory=list)
    ann_w2_norm: list[float] = field(default_factory=list)
    cnn_norm: list[float] = field(default_factory=list)


class TLSQL:
    def __init__(self, cfg: TLSQLConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        n, m = cfg.n_state, cfg.n_action
        self.mnn = MLP(n + m, cfg.mnn_hidden, n, self.rng)
        self.cnn = MLP(n + m, cfg.cnn_hidden, 1, self.rng)
        self.ann = MLP(n, cfg.ann_hidden, m, self.rng, use_output_bias=False, use_hidden_bias=False)
        self.log = TrainLog()

    def collect_dataset(
        self,
        plant_step,
        n_samples: int,
        state_low: np.ndarray,
        state_high: np.ndarray,
        action_low: np.ndarray,
        action_high: np.ndarray,
    ) -> dict[str, np.ndarray]:
        zeta = self.rng.uniform(state_low, state_high, size=(n_samples, self.cfg.n_state))
        action = self.rng.uniform(action_low, action_high, size=(n_samples, self.cfg.n_action))
        nxt = np.vstack([plant_step(zeta[i], action[i]) for i in range(n_samples)])
        return {"zeta": zeta, "v": action, "zeta_next": nxt}

    def train_model(self, data: dict[str, np.ndarray]) -> None:
        inp = np.hstack([data["zeta"], data["v"]])
        hist = self.mnn.train_mse(inp, data["zeta_next"], lr=0.01, epochs=self.cfg.mnn_epochs)
        self.log.mnn_mse = hist

    def model_step(self, zeta: np.ndarray, v: np.ndarray) -> np.ndarray:
        inp = np.concatenate([zeta, v])
        return self.mnn.predict(inp).reshape(-1)

    def model_g(self, zeta: np.ndarray, v: np.ndarray | None = None) -> np.ndarray:
        if v is None:
            v = np.zeros(self.cfg.n_action)
        jac = self.mnn.jacobian_wrt_input(np.concatenate([zeta, v]))
        return jac[:, self.cfg.n_state :]

    def q_value(self, zeta: np.ndarray, v: np.ndarray) -> float:
        return float(self.cnn.predict(np.concatenate([zeta, v])).reshape(-1)[0])

    def policy(self, zeta: np.ndarray) -> np.ndarray:
        return self.ann.predict(zeta).reshape(-1)

    def utility(self, zeta: np.ndarray, v: np.ndarray) -> float:
        return float(zeta @ self.cfg.q_weight @ zeta + v @ self.cfg.r_weight @ v)

    def greedy_action(self, zeta: np.ndarray, prev_policy) -> np.ndarray:
        v = prev_policy(zeta).copy()
        for _ in range(self.cfg.action_opt_steps):
            grad = self._action_gradient(zeta, v, prev_policy)
            v = v - self.cfg.action_opt_lr * grad
            v = np.clip(v, -2.5, 2.5)
        return v

    def _action_objective(self, zeta: np.ndarray, v: np.ndarray, prev_policy) -> float:
        zeta_next = self.model_step(zeta, v)
        v_next = prev_policy(zeta_next)
        return self.utility(zeta, v) + self.q_value(zeta_next, v_next)

    def _action_gradient(self, zeta: np.ndarray, v: np.ndarray, prev_policy) -> np.ndarray:
        zeta_next = self.model_step(zeta, v)
        v_next = prev_policy(zeta_next)
        g = self.model_g(zeta, v)
        dq_dzeta = self.cnn.gradient_wrt_input(np.concatenate([zeta_next, v_next]))[: self.cfg.n_state]
        # Ignore the weak dependence of prev_policy(zeta_next) on v; this is the
        # standard one-step greedy approximation used in actor-critic ADP.
        return 2.0 * self.cfg.r_weight @ v + g.T @ dq_dzeta

    def train_policy(self, data: dict[str, np.ndarray]) -> None:
        zeta = data["zeta"]
        n = zeta.shape[0]
        q_targets = np.zeros((n, 1))
        v_targets = np.zeros((n, self.cfg.n_action))

        def zero_policy(_z):
            return np.zeros(self.cfg.n_action)

        prev = zero_policy
        # Initial Q is treated as zero, so the first greedy action is near zero.
        for i in range(n):
            v_targets[i] = self.greedy_action(zeta[i], prev) if self.log.q_mean else np.zeros(self.cfg.n_action)
            zeta_next = self.model_step(zeta[i], v_targets[i])
            q_prev_next = 0.0 if not self.log.q_mean else self.q_value(zeta_next, prev(zeta_next))
            q_targets[i, 0] = self.utility(zeta[i], v_targets[i]) + q_prev_next

        self.log.ann_mse = self.ann.train_mse(zeta, v_targets, lr=self.cfg.lr, epochs=self.cfg.ann_epochs)
        cnn_in = np.hstack([zeta, v_targets])
        self.log.cnn_mse = self.cnn.train_mse(cnn_in, q_targets, lr=self.cfg.lr, epochs=self.cfg.cnn_epochs)
        self._record_iteration(zeta, v_targets, q_targets)

        for it in range(1, self.cfg.max_iter):
            prev_ann = self.ann.copy()

            def prev_policy(z, net=prev_ann):
                return net.predict(z).reshape(-1)

            q_old = np.array([self.q_value(zeta[i], self.policy(zeta[i])) for i in range(n)])
            for i in range(n):
                v_targets[i] = self.greedy_action(zeta[i], prev_policy)
                zeta_next = self.model_step(zeta[i], v_targets[i])
                q_targets[i, 0] = self.utility(zeta[i], v_targets[i]) + self.q_value(
                    zeta_next, prev_policy(zeta_next)
                )
            self.log.ann_mse = self.ann.train_mse(zeta, v_targets, lr=self.cfg.lr, epochs=self.cfg.ann_epochs)
            self.log.cnn_mse = self.cnn.train_mse(
                np.hstack([zeta, v_targets]), q_targets, lr=self.cfg.lr, epochs=self.cfg.cnn_epochs
            )
            q_new = q_targets.reshape(-1)
            delta = float(np.mean(np.abs(q_new - q_old)))
            self._record_iteration(zeta, v_targets, q_targets, delta)
            if delta <= self.cfg.chi:
                break

    def _record_iteration(
        self,
        zeta: np.ndarray,
        v: np.ndarray,
        q_targets: np.ndarray,
        delta: float | None = None,
    ) -> None:
        self.log.q_mean.append(float(np.mean(q_targets)))
        self.log.q_delta.append(0.0 if delta is None else delta)
        self.log.ann_w1_norm.append(float(np.linalg.norm(self.ann.w1)))
        self.log.ann_w2_norm.append(float(np.linalg.norm(self.ann.w2)))
        cnn_vec = np.concatenate([self.cnn.w1.ravel(), self.cnn.w2.ravel(), self.cnn.b1, self.cnn.b2])
        self.log.cnn_norm.append(float(np.linalg.norm(cnn_vec)))

    def rollout_source(self, plant_step, zeta0: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
        zeta = np.array(zeta0, dtype=float)
        zs, vs = [zeta.copy()], []
        for _ in range(horizon):
            v = self.policy(zeta)
            zeta = plant_step(zeta, v)
            zs.append(zeta.copy())
            vs.append(v.copy())
        return {"x": np.vstack(zs), "u": np.vstack(vs) if vs else np.zeros((0, self.cfg.n_action))}

    def rollout_transfer(
        self,
        plant_step,
        plant_fg,
        x0: np.ndarray,
        horizon: int,
        constraints: dict[int, tuple[float, float]],
        b: float,
        use_learned_g: bool = False,
    ) -> dict[str, np.ndarray]:
        x = np.array(x0, dtype=float)
        xs, us, vs = [x.copy()], [], []
        for _ in range(horizon):
            zeta = apply_theta_inv(x, constraints, b)
            v = self.policy(zeta)
            g_hat = None
            if use_learned_g:
                g_hat = self.model_g(x, v)
            u = revived_input(zeta, v, plant_fg, constraints, b, g_hat=g_hat)
            x = plant_step(x, u)
            xs.append(x.copy())
            us.append(u.copy())
            vs.append(v.copy())
        return {
            "x": np.vstack(xs),
            "u": np.vstack(us) if us else np.zeros((0, self.cfg.n_action)),
            "v": np.vstack(vs) if vs else np.zeros((0, self.cfg.n_action)),
        }

    def rollout_direct_source_on_target(
        self,
        plant_step,
        x0: np.ndarray,
        horizon: int,
    ) -> dict[str, np.ndarray]:
        x = np.array(x0, dtype=float)
        xs, us = [x.copy()], []
        for _ in range(horizon):
            u = self.policy(x)
            x = plant_step(x, u)
            xs.append(x.copy())
            us.append(u.copy())
        return {"x": np.vstack(xs), "u": np.vstack(us) if us else np.zeros((0, self.cfg.n_action))}
