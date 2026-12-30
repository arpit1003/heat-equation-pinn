"""Classical methods for the same problem: a finite-difference solver and least-squares fits."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solve_banded
from scipy.optimize import least_squares


def exact(x, t, kappa):
    """Analytical solution in NumPy, independent of the PyTorch version in pinn.py."""
    return (np.exp(-kappa * np.pi**2 * t) * np.sin(np.pi * x)
            + 0.5 * np.exp(-9 * kappa * np.pi**2 * t) * np.sin(3 * np.pi * x))


def crank_nicolson(kappa, nx=100, nt=200):
    """Solve u_t = kappa * u_xx on [0, 1] x [0, 1]. Returns x, t and u[time, space]."""
    x, t = np.linspace(0, 1, nx + 1), np.linspace(0, 1, nt + 1)
    u = np.zeros((nt + 1, nx + 1))
    u[0, 1:-1] = np.sin(np.pi * x[1:-1]) + 0.5 * np.sin(3 * np.pi * x[1:-1])
    c = 0.5 * kappa * nx**2 / nt
    bands = np.outer([-c, 1 + 2 * c, -c], np.ones(nx - 1))
    for k in range(nt):
        v = u[k]
        u[k + 1, 1:-1] = solve_banded((1, 1), bands, v[1:-1] + c * (v[2:] - 2 * v[1:-1] + v[:-2]))
    return x, t, u


def fit_kappa(x, t, u, method, start=0.5):
    """Least-squares estimate of kappa from measurements u at the points (x, t).

    method "exact" uses the analytical solution, "fd" only the equation and its conditions.
    """
    def predict(kappa):
        if method == "exact":
            return exact(x, t, kappa)
        xs, ts, grid = crank_nicolson(kappa)
        return RegularGridInterpolator((ts, xs), grid)(np.column_stack([t, x]))

    # Fitting log(kappa) keeps the diffusivity positive, as in the PINN
    fit = least_squares(lambda q: predict(np.exp(q[0])) - u, [np.log(start)])
    return float(np.exp(fit.x[0]))


def best_possible_sd(x, t, kappa, noise):
    """Cramer-Rao bound: smallest standard deviation of an unbiased estimate of kappa."""
    h = 1e-5
    slope = (exact(x, t, kappa + h) - exact(x, t, kappa - h)) / (2 * h)
    return float(noise / np.sqrt((slope**2).sum()))
