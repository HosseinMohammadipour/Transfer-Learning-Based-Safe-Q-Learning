"""Asymmetric state map and revived input transformation."""

from __future__ import annotations

import numpy as np


def _safe_exp(z: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(z, -40.0, 40.0))


def theta_scalar(zeta: float, c_min: float, c_max: float, b: float) -> float:
    e = float(_safe_exp(np.array(b * zeta)))
    return float(c_min * c_max * (e - 1.0) / (c_min * e - c_max))


def theta_inv_scalar(x: float, c_min: float, c_max: float, b: float) -> float:
    # Keep the inverse defined slightly inside the open safe interval.
    eps = 1e-8
    x = float(np.clip(x, c_min + eps, c_max - eps))
    ratio = (c_max / c_min) * ((c_min - x) / (c_max - x))
    ratio = max(ratio, 1e-12)
    return float(np.log(ratio) / b)


def apply_theta(
    zeta: np.ndarray,
    constraints: dict[int, tuple[float, float]],
    b: float,
) -> np.ndarray:
    x = np.array(zeta, dtype=float, copy=True)
    for idx, (c_min, c_max) in constraints.items():
        x[idx] = theta_scalar(float(zeta[idx]), c_min, c_max, b)
    return x


def apply_theta_inv(
    x: np.ndarray,
    constraints: dict[int, tuple[float, float]],
    b: float,
) -> np.ndarray:
    zeta = np.array(x, dtype=float, copy=True)
    for idx, (c_min, c_max) in constraints.items():
        zeta[idx] = theta_inv_scalar(float(x[idx]), c_min, c_max, b)
    return zeta


def revived_input(
    zeta: np.ndarray,
    v: np.ndarray,
    plant_fg,
    constraints: dict[int, tuple[float, float]],
    b: float,
    g_hat: np.ndarray | None = None,
) -> np.ndarray:
    """Compute u = Gamma(zeta, v) for square invertible g, gamma = 0."""
    x = apply_theta(zeta, constraints, b)
    f_src, g_src = plant_fg(zeta)
    zeta_next = f_src + g_src @ v
    x_next = apply_theta(zeta_next, constraints, b)
    f_tgt, g_tgt = plant_fg(x)
    g_use = g_tgt if g_hat is None else g_hat
    rhs = x_next - f_tgt
    # SVD solve with adaptive damping keeps the revived input usable when
    # g is poorly conditioned, without changing the exact map otherwise.
    u_mat, singular, vt = np.linalg.svd(g_use, full_matrices=False)
    cond = float(singular[0] / max(singular[-1], 1e-12))
    damp = 1e-8 if cond < 80.0 else 1e-4 * (cond / 80.0)
    inv_s = singular / (singular * singular + damp)
    return vt.T @ (inv_s * (u_mat.T @ rhs))
