"""Plant models used in the TL-SQL paper."""

from __future__ import annotations

import numpy as np


def example1_step(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    x1, x2, x3 = x
    u1, u2, u3 = u
    xn = np.array(
        [
            0.9 * x1 + 0.1 * x3 * np.sin(x2),
            0.05 * x1 + 0.9 * x2 - 0.1 * x1 * x3,
            0.05 * x1 * x2 + 0.9 * x3,
        ],
        dtype=float,
    )
    g = np.array(
        [
            [0.05, 0.0, 0.1 * x2],
            [0.2 * x3, 0.1, 0.0],
            [0.0, 0.3 * x1, -0.1],
        ],
        dtype=float,
    )
    return xn + g @ u


def example1_fg(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x1, x2, x3 = x
    f = np.array(
        [
            0.9 * x1 + 0.1 * x3 * np.sin(x2),
            0.05 * x1 + 0.9 * x2 - 0.1 * x1 * x3,
            0.05 * x1 * x2 + 0.9 * x3,
        ],
        dtype=float,
    )
    g = np.array(
        [
            [0.05, 0.0, 0.1 * x2],
            [0.2 * x3, 0.1, 0.0],
            [0.0, 0.3 * x1, -0.1],
        ],
        dtype=float,
    )
    return f, g


# Four-wheel-steering vehicle parameters from Table 1.
VEH = {
    "m": 2760.0,
    "dt": 0.05,
    "v": 20.0,
    "mu": 0.25,
    "Iz": 5275.0,
    "Kf": 3.16e4,
    "Kr": 3.71e4,
    "Lf": 1.0,
    "Lr": 1.46,
}


def example2_fg(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, r = x
    p = VEH
    dt, v, mu = p["dt"], p["v"], p["mu"]
    af = np.arctan((v * np.sin(beta) + p["Lf"] * r) / (v * np.cos(beta)))
    ar = np.arctan((v * np.sin(beta) - p["Lr"] * r) / (v * np.cos(beta)))
    f = dt * np.array(
        [
            -(mu * p["Kf"] / (p["m"] * v)) * af
            - (mu * p["Kr"] / (p["m"] * v)) * ar
            - r
            + beta / dt,
            -(mu * p["Kf"] * p["Lf"] / p["Iz"]) * af
            + (mu * p["Kr"] * p["Lr"] / p["Iz"]) * ar
            + r / dt,
        ],
        dtype=float,
    )
    # The paper writes f with + beta/dt and + r/dt so that the discrete map is
    # x + dt * continuous dynamics. Keep the published discrete form.
    g = dt * np.array(
        [
            [mu * p["Kf"] / (p["m"] * v), mu * p["Kr"] / (p["m"] * v)],
            [mu * p["Kf"] * p["Lf"] / p["Iz"], -mu * p["Kr"] * p["Lr"] / p["Iz"]],
        ],
        dtype=float,
    )
    return f, g


def example2_step(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    f, g = example2_fg(x)
    return f + g @ u
