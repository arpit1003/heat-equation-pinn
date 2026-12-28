import torch

from pinn import KAPPA, PINN, exact, initial, noisy_data, relative_error, residual, train

torch.set_num_threads(1)
x, t = torch.rand(2, 50, 1, dtype=torch.double, generator=torch.Generator().manual_seed(0))


def test_exact_solution_satisfies_pde():
    assert residual(exact, x, t, KAPPA).abs().max() < 1e-10


def test_residual_detects_wrong_diffusivity():
    assert residual(exact, x, t, 2 * KAPPA).abs().max() > 0.1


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
