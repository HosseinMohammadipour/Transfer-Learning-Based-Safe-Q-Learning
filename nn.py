"""Small feedforward networks used by TL-SQL (MNN, CNN, ANN)."""

from __future__ import annotations

import numpy as np


def _xavier(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


class MLP:
    """One hidden layer network with tanh activation, matching the paper."""

    def __init__(
        self,
        n_in: int,
        n_hidden: int,
        n_out: int,
        rng: np.random.Generator,
        use_output_bias: bool = True,
        use_hidden_bias: bool = True,
    ) -> None:
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.use_output_bias = use_output_bias
        self.use_hidden_bias = use_hidden_bias
        self.w1 = _xavier(rng, n_in, n_hidden)
        self.b1 = np.zeros(n_hidden)
        self.w2 = _xavier(rng, n_hidden, n_out)
        self.b2 = np.zeros(n_out)
        self.y_mean = np.zeros(n_out)
        self.y_std = np.ones(n_out)
        self._adam_t = 0
        self._adam_m = self._zero_like_params()
        self._adam_v = self._zero_like_params()

    def _zero_like_params(self) -> dict[str, np.ndarray]:
        return {
            "w1": np.zeros_like(self.w1),
            "b1": np.zeros_like(self.b1),
            "w2": np.zeros_like(self.w2),
            "b2": np.zeros_like(self.b2),
        }

    def copy(self) -> "MLP":
        cloned = MLP.__new__(MLP)
        cloned.n_in = self.n_in
        cloned.n_hidden = self.n_hidden
        cloned.n_out = self.n_out
        cloned.use_output_bias = self.use_output_bias
        cloned.use_hidden_bias = self.use_hidden_bias
        cloned.w1 = self.w1.copy()
        cloned.b1 = self.b1.copy()
        cloned.w2 = self.w2.copy()
        cloned.b2 = self.b2.copy()
        cloned.y_mean = self.y_mean.copy()
        cloned.y_std = self.y_std.copy()
        cloned._adam_t = self._adam_t
        cloned._adam_m = {k: v.copy() for k, v in self._adam_m.items()}
        cloned._adam_v = {k: v.copy() for k, v in self._adam_v.items()}
        return cloned

    def _normalize_target(self, target: np.ndarray) -> np.ndarray:
        return (target - self.y_mean) / self.y_std

    def _denormalize(self, y_norm: np.ndarray) -> np.ndarray:
        return y_norm * self.y_std + self.y_mean

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.atleast_2d(x)
        z = x @ self.w1
        if self.use_hidden_bias:
            z = z + self.b1
        h = np.tanh(z)
        y_norm = h @ self.w2
        if self.use_output_bias:
            y_norm = y_norm + self.b2
        return self._denormalize(y_norm), h, x

    def predict(self, x: np.ndarray) -> np.ndarray:
        y, _, _ = self.forward(x)
        return y

    def train_mse(
        self,
        x: np.ndarray,
        target: np.ndarray,
        lr: float,
        epochs: int,
        batch_size: int | None = None,
        standardize: bool = True,
    ) -> list[float]:
        x = np.atleast_2d(x)
        target = np.atleast_2d(target)
        n = x.shape[0]
        batch_size = n if batch_size is None else min(batch_size, n)
        if standardize:
            self.y_mean = target.mean(axis=0)
            self.y_std = target.std(axis=0)
            self.y_std = np.where(self.y_std < 1e-6, 1.0, self.y_std)
        else:
            self.y_mean = np.zeros(self.n_out)
            self.y_std = np.ones(self.n_out)
        target_n = self._normalize_target(target)
        history: list[float] = []
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for _ in range(epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, batch_size):
                batch = idx[start : start + batch_size]
                xb = x[batch]
                yb = target_n[batch]
                y_norm, h, _ = self._forward_norm(xb)
                err = y_norm - yb
                scale = 2.0 / (len(batch) * self.n_out)
                dy = scale * err
                grads = {
                    "w2": h.T @ dy,
                    "b2": dy.sum(axis=0),
                }
                dh = dy @ self.w2.T
                dz = dh * (1.0 - h * h)
                grads["w1"] = xb.T @ dz
                grads["b1"] = dz.sum(axis=0)
                self._adam_t += 1
                for key, grad in grads.items():
                    if key == "b2" and not self.use_output_bias:
                        continue
                    if key == "b1" and not self.use_hidden_bias:
                        continue
                    self._adam_m[key] = beta1 * self._adam_m[key] + (1.0 - beta1) * grad
                    self._adam_v[key] = beta2 * self._adam_v[key] + (1.0 - beta2) * (grad * grad)
                    m_hat = self._adam_m[key] / (1.0 - beta1 ** self._adam_t)
                    v_hat = self._adam_v[key] / (1.0 - beta2 ** self._adam_t)
                    update = lr * m_hat / (np.sqrt(v_hat) + eps)
                    setattr(self, key, getattr(self, key) - update)
            pred_all = self.predict(x)
            history.append(float(np.mean((pred_all - target) ** 2)))
        return history

    def _forward_norm(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.atleast_2d(x)
        z = x @ self.w1
        if self.use_hidden_bias:
            z = z + self.b1
        h = np.tanh(z)
        y_norm = h @ self.w2
        if self.use_output_bias:
            y_norm = y_norm + self.b2
        return y_norm, h, x

    def jacobian_wrt_input(self, x: np.ndarray) -> np.ndarray:
        """Return d y / d x with shape (n_out, n_in) for a single sample."""
        x = np.asarray(x, dtype=float).reshape(1, -1)
        _, h, _ = self._forward_norm(x)
        dh_dz = 1.0 - h.reshape(-1) ** 2
        jac_norm = (self.w2.T * dh_dz) @ self.w1.T
        return jac_norm * self.y_std.reshape(-1, 1)

    def gradient_wrt_input(self, x: np.ndarray) -> np.ndarray:
        """Return d y / d x for a scalar-output network."""
        jac = self.jacobian_wrt_input(x)
        return jac.reshape(-1)
