# Heat equation PINN

A physics-informed neural network (PINN) in PyTorch for the 1D heat equation. It solves the forward problem and estimates an unknown diffusivity from noisy data. Because the problem has an exact solution, both results can be checked, and the inverse problem is compared with classical least-squares fits.

![Forward solution, estimated diffusivity, and residual and error against the number of training points](results.png)

## Problem

u_t = κ u_xx on 0 ≤ x ≤ 1, 0 ≤ t ≤ 1, with u(0, t) = u(1, t) = 0 and u(x, 0) = sin(πx) + 0.5 sin(3πx). All quantities are dimensionless, and κ = 0.1.

The exact solution is u = exp(−κπ²t) sin(πx) + 0.5 exp(−9κπ²t) sin(3πx).

## Method

- **Network:** three hidden layers of 32 tanh units, in double precision.
- **Initial and boundary conditions:** the output is u(x, 0) + t x(1 − x) N(x, t), where N is the network. The conditions hold by construction and need no loss terms.
- **Physics loss:** mean squared residual u_t − κ u_xx at 1,000 Sobol points, using automatic differentiation.
- **Inverse problem:** log κ is trained with the network, starting from κ = 0.5. The misfit to 100 noisy measurements (noise standard deviation 0.02) is added with weight 100.
- **Training:** 1,000 Adam steps, then up to 600 L-BFGS iterations.
- **Reference:** `reference.py` contains a Crank-Nicolson finite-difference solver and least-squares fits of κ.

## Results

**Forward problem.** Relative L2 error on a 101 × 101 grid is 8.6e-05 to 1.4e-04 over five seeds.

The number of training points matters more than the seed. Medians over five seeds, with the residual as root mean square:

| Training points | Relative error (range) | Residual at training points | Residual at 10,000 new points |
|---:|---:|---:|---:|
| 25 | 5.9e-01 (2.2e-01 to 1.2e+00) | 2.4e-06 | 2.7e+00 |
| 50 | 3.2e-01 (1.0e-01 to 1.6e+00) | 1.9e-05 | 1.3e+00 |
| 100 | 2.7e-01 (4.7e-02 to 8.0e-01) | 6.0e-03 | 1.6e+00 |
| 200 | 1.2e-03 (7.6e-04 to 1.4e-03) | 2.0e-03 | 1.5e-02 |
| 1,000 | 1.2e-04 (8.6e-05 to 1.4e-04) | 2.4e-03 | 2.4e-03 |

With 100 points or fewer, the network overfits: it satisfies the equation at the training points and violates it in between. The training loss does not reveal this. It is even lowest for 25 points, where the solution is worst. Checking the residual at new points does reveal it, without needing the exact solution.

**Inverse problem.** Mean and standard deviation of the estimated κ over five noisy datasets:

| Method | Estimate of κ |
|---|---:|
| PINN | 0.0996 ± 0.0018 |
| Least squares, finite-difference solver | 0.1000 ± 0.0012 |
| Least squares, exact solution | 0.1000 ± 0.0012 |

The Cramér-Rao bound, the smallest standard deviation an unbiased estimator can reach with this data, is about 0.0010.

All three recover κ. The PINN shows no advantage here: the finite-difference fit uses the same information, the equation and its conditions, and takes about 0.1 s per dataset. The PINN takes about 70 s (one CPU thread each, five runs in parallel). Five datasets are too few to rank the methods by precision.

## Checks

The tests confirm that:

- the exact solution satisfies the PDE to 1e-10, and a wrong κ is detected
- an untrained network already meets the initial and boundary conditions
- the finite-difference solver converges to the exact solution at second order
- the classical fits and a short PINN training recover κ from noise-free data

## Limitations

- One space dimension, constant κ and a smooth solution. This says little about sharp fronts or complex geometry.
- The measurements are synthetic and come from the same equation that is being fitted, so model error is not tested.
- The number of points needed depends on the network, the optimiser and the solution. The table applies to this setup only.
- Network size, learning rate and data weight were set by hand and not tuned.

## Run it

```bash
pip install -r requirements.txt
python run.py            # about 3 minutes on a laptop CPU
python -m pytest         # about 20 seconds
```

The results were produced with Python 3.9 and PyTorch 1.13. The tests also pass with Python 3.13 and PyTorch 2.16. Seeds are fixed, but results can differ slightly between PyTorch versions.

## License

[Apache 2.0](LICENSE)
