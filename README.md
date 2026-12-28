# Heat equation PINN

A physics-informed neural network (PINN) in PyTorch that solves the 1D heat equation, then recovers an unknown thermal diffusivity from noisy measurements. Both results are checked against an exact solution and a classical fit.

![Forward solution and recovered diffusivity](results.png)

## Results

Five random seeds, true diffusivity κ = 0.1:

| Problem | Result |
|---|---|
| Forward: solve for u(x, t) | Relative L2 error between 8.6e-05 and 1.4e-04 |
| Inverse: PINN estimate of κ | 0.0996 ± 0.0018 |
| Inverse: classical least-squares estimate of κ | 0.1000 ± 0.0012 |

The ± values are standard deviations over the seeds. In the inverse problem, each seed also gets its own 100 synthetic measurements with Gaussian noise (standard deviation 0.02).

**The classical fit is slightly more precise and much faster.** That is expected, because it uses the exact solution, which is known here. The PINN only needs the equation, so the same approach can be used when no formula for the solution exists.

## Method

The problem is u_t = κ u_xx on 0 ≤ x ≤ 1, 0 ≤ t ≤ 1, with u = 0 at both ends and u(x, 0) = sin(πx) + 0.5 sin(3πx).

- **Exact constraints:** the output is u(x, 0) + t x(1 − x) N(x, t), where N is the network. The initial and boundary conditions always hold, so they need no loss terms.
- **Physics loss:** the mean squared PDE residual at 1,000 Sobol points, using automatic differentiation.
- **Inverse problem:** log κ is trained together with the network, which keeps κ positive. A data loss is added with weight 100.
- **Training:** Adam, then L-BFGS, in double precision.

## Run it

```bash
pip install -r requirements.txt
python run.py      # about 3 minutes on a laptop CPU
python -m pytest
```

Tested with Python 3.9 and PyTorch 1.13.

## Limitations

This is a 1D problem with constant diffusivity and synthetic data. The data weight was fixed by hand, not tuned.

## Files

- `pinn.py`: network, PDE residual and training
- `run.py`: experiments, classical comparison and figure
- `test_pinn.py`: tests

## License

[Apache 2.0](LICENSE)
