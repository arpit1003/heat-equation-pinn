"""Physics-informed neural network for the 1D heat equation u_t = kappa * u_xx.

Domain: x in [0, 1], t in [0, 1], with u = 0 at both ends and
u(x, 0) = sin(pi x) + 0.5 sin(3 pi x). An exact solution is known.
"""

import math

import torch
from torch import nn

KAPPA = 0.1
NOISE = 0.02
PI = math.pi


def initial(x):
    """Temperature at t = 0."""
    return torch.sin(PI * x) + 0.5 * torch.sin(3 * PI * x)


def exact(x, t, kappa=KAPPA):
    """Analytical solution, used for checking only and never for training the forward problem."""
    return (torch.exp(-kappa * PI**2 * t) * torch.sin(PI * x)
            + 0.5 * torch.exp(-9 * kappa * PI**2 * t) * torch.sin(3 * PI * x))


class PINN(nn.Module):
    """Network whose output satisfies the initial and boundary conditions exactly."""

    def __init__(self, width=32, depth=3):
        super().__init__()
        sizes = [2] + [width] * depth
        layers = []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.Tanh()]
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x, t):
        scaled = torch.cat([2 * x - 1, 2 * t - 1], dim=1)
        return initial(x) + t * x * (1 - x) * self.net(scaled)


def collocation_points(n, seed):
    """Sobol points (x, t) in the unit square, which cover it more evenly than random ones."""
    pts = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(n).double()
    return pts[:, :1], pts[:, 1:]


def residual(u_fn, x, t, kappa):
    """PDE residual u_t - kappa * u_xx, from automatic differentiation."""
    x = x.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    u = u_fn(x, t)
    u_x, u_t = torch.autograd.grad(u.sum(), (x, t), create_graph=True)
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    return u_t - kappa * u_xx


def train(seed=0, data=None, kappa_start=0.5, data_weight=100.0, points=1000,
          adam_steps=1000, lbfgs_steps=600):
    """Train a PINN and return (model, kappa).

    Without data, kappa is known (forward problem). With data = (x, t, u),
    kappa is unknown and is learned together with the network (inverse problem).
    """
    torch.manual_seed(seed)
    model = PINN().double()
    x, t = collocation_points(points, seed)
    params = list(model.parameters())
    # Learning log(kappa) keeps the diffusivity positive
    log_kappa = torch.tensor(math.log(KAPPA if data is None else kappa_start),
                             dtype=torch.double, requires_grad=data is not None)
    if data is not None:
        params.append(log_kappa)

    def loss_fn():
        loss = residual(model, x, t, log_kappa.exp()).pow(2).mean()
        if data is not None:
            loss = loss + data_weight * (model(data[0], data[1]) - data[2]).pow(2).mean()
        return loss

    adam = torch.optim.Adam(params, lr=3e-3)
    for _ in range(adam_steps):
        adam.zero_grad()
        loss_fn().backward()
        adam.step()

    lbfgs = torch.optim.LBFGS(params, max_iter=lbfgs_steps, history_size=50,
                              tolerance_grad=1e-9, tolerance_change=1e-12,
                              line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    lbfgs.step(closure)
    return model, log_kappa.exp().item()


def relative_error(model, n=101):
    """Relative L2 error against the exact solution on an n x n grid."""
    s = torch.linspace(0, 1, n, dtype=torch.double)
    x, t = (g.reshape(-1, 1) for g in torch.meshgrid(s, s, indexing="ij"))
    with torch.no_grad():
        u, ref = model(x, t), exact(x, t)
    return ((u - ref).norm() / ref.norm()).item()


def residual_rms(model, x, t, kappa=KAPPA):
    """Root mean square of the PDE residual at the given points."""
    return residual(model, x, t, kappa).detach().pow(2).mean().sqrt().item()


def noisy_data(seed, n=100, noise=NOISE):
    """Synthetic measurements at random points, with Gaussian noise."""
    g = torch.Generator().manual_seed(1000 + seed)
    x, t = torch.rand(2, n, 1, generator=g, dtype=torch.double)
    return x, t, exact(x, t) + noise * torch.randn(n, 1, generator=g, dtype=torch.double)
