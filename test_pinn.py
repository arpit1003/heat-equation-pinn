import numpy as np
import pytest
import torch

import reference
from pinn import (
    KAPPA,
    PINN,
    exact,
    initial,
    noisy_data,
    relative_error,
    residual,
    residual_rms,
    train,
)

torch.set_num_threads(1)
x, t = torch.rand(2, 50, 1, dtype=torch.double, generator=torch.Generator().manual_seed(0))


def test_exact_solution_satisfies_pde():
    assert residual(exact, x, t, KAPPA).abs().max() < 1e-10


def test_residual_detects_wrong_diffusivity():
    assert residual(exact, x, t, 2 * KAPPA).abs().max() > 0.1


def test_residual_rms_is_zero_for_the_exact_solution_only():
    assert residual_rms(exact, x, t) < 1e-10 < residual_rms(PINN().double(), x, t)


def test_untrained_network_meets_initial_and_boundary_conditions():
    model = PINN().double()
    assert torch.allclose(model(x, torch.zeros_like(t)), initial(x))
    for end in (0.0, 1.0):
        assert model(torch.full_like(x, end), t).abs().max() < 1e-12


def test_noisy_data_is_reproducible():
    assert all(torch.equal(a, b) for a, b in zip(noisy_data(3), noisy_data(3)))


def test_training_reduces_error():
    before = relative_error(PINN().double())
    model, kappa = train(points=200, adam_steps=200, lbfgs_steps=50)
    assert abs(kappa - KAPPA) < 1e-12
    assert relative_error(model) < 0.1 * before


def test_inverse_training_moves_kappa_to_the_true_value():
    data = (x, t, exact(x, t))
    _, kappa = train(data=data, points=200, adam_steps=500, lbfgs_steps=200)
    assert kappa == pytest.approx(KAPPA, rel=0.02)     # started at 0.5


def test_finite_differences_converge_to_the_exact_solution():
    errors = []
    for n in (20, 40, 80):
        xs, ts, u = reference.crank_nicolson(KAPPA, n, n)
        errors.append(np.abs(u - reference.exact(xs, ts[:, None], KAPPA)).max())
    assert np.log2(errors[1] / errors[2]) == pytest.approx(2, abs=0.1)


@pytest.mark.parametrize("method", ["exact", "fd"])
def test_classical_fits_recover_kappa_without_noise(method):
    a, b = x.numpy().ravel(), t.numpy().ravel()
    u = reference.exact(a, b, KAPPA)
    assert reference.fit_kappa(a, b, u, method) == pytest.approx(KAPPA, rel=2e-3)
