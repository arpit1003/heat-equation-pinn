"""Run the forward and inverse experiments over several seeds and save the results."""

import json
import os
import statistics as st
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from pinn import (
    KAPPA,
    NOISE,
    collocation_points,
    exact,
    noisy_data,
    relative_error,
    residual_rms,
    train,
)
from reference import best_possible_sd, fit_kappa

HERE = Path(__file__).parent
SEEDS = range(5)
POINTS = (25, 50, 100, 200, 1000)     # collocation points in the refinement study
FITS = {"kappa_pinn": "PINN", "kappa_exact_fit": "fit with exact solution",
        "kappa_fd_fit": "fit with finite differences"}


def forward_job(seed, points):
    """Train on the known equation and compare the residual at and between the training points."""
    model, _ = train(seed, points=points)
    s = torch.linspace(0, 1, 101, dtype=torch.double).reshape(-1, 1)
    with torch.no_grad():
        curves = {str(t): model(s, torch.full_like(s, t)).ravel().tolist()
                  for t in (0.0, 0.1, 0.3, 1.0)}
    return {"seed": seed, "points": points, "relative_error": relative_error(model),
            "residual_at_training_points": residual_rms(model, *collocation_points(points, seed)),
            "residual_at_new_points": residual_rms(model, *collocation_points(10_000, 100 + seed)),
            "curves": curves}


def inverse_job(seed):
    """Estimate kappa from noisy data with the PINN and with both least-squares fits."""
    data = noisy_data(seed)
    start = time.perf_counter()
    model, kappa = train(seed, data)
    pinn_seconds = time.perf_counter() - start
    x, t, u = (a.numpy().ravel() for a in data)
    start = time.perf_counter()
    kappa_fd = fit_kappa(x, t, u, "fd")
    fd_seconds = time.perf_counter() - start
    return {"seed": seed, "kappa_pinn": kappa,
            "kappa_exact_fit": fit_kappa(x, t, u, "exact"),
            "kappa_fd_fit": kappa_fd,
            "best_possible_sd": best_possible_sd(x, t, KAPPA, NOISE),
            "relative_error": relative_error(model),
            "pinn_seconds": round(pinn_seconds, 1), "fd_seconds": round(fd_seconds, 2)}


def job(args):
    kind, seed, points = args
    torch.set_num_threads(1)
    return kind, forward_job(seed, points) if kind == "forward" else inverse_job(seed)


def main():
    out = {"kappa_true": KAPPA, "forward": [], "inverse": []}
    # Longest jobs first, so that the processes finish at about the same time
    jobs = [("inverse", s, None) for s in SEEDS]
    jobs += [("forward", s, n) for n in reversed(POINTS) for s in SEEDS]
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as pool:
        for kind, result in pool.map(job, jobs):
            out[kind].append(result)

    curves = out["forward"][0]["curves"]     # most points, seed 0
    for r in out["forward"]:
        del r["curves"]
    for r in out["inverse"]:
        print(f"inverse seed {r['seed']}: kappa PINN {r['kappa_pinn']:.4f}, "
              f"exact fit {r['kappa_exact_fit']:.4f}, FD fit {r['kappa_fd_fit']:.4f}")
    for key, name in FITS.items():
        v = [r[key] for r in out["inverse"]]
        print(f"{name}: mean {st.mean(v):.4f}, standard deviation {st.stdev(v):.4f}")
    print(f"best possible sd: {st.mean(r['best_possible_sd'] for r in out['inverse']):.4f}")
    print(f"median time: PINN {st.median(r['pinn_seconds'] for r in out['inverse']):.0f} s, "
          f"finite-difference fit {st.median(r['fd_seconds'] for r in out['inverse']):.2f} s")
    medians = {}
    for key in ("relative_error", "residual_at_training_points", "residual_at_new_points"):
        medians[key] = [st.median(r[key] for r in out["forward"] if r["points"] == n)
                        for n in POINTS]
    for i, n in enumerate(POINTS):
        e = [r["relative_error"] for r in out["forward"] if r["points"] == n]
        print(f"{n} points: median error {st.median(e):.1e} ({min(e):.1e} to {max(e):.1e}), "
              f"residual at training points {medians['residual_at_training_points'][i]:.1e}, "
              f"at new points {medians['residual_at_new_points'][i]:.1e}")
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    s = torch.linspace(0, 1, 101, dtype=torch.double)
    for (t, u), colour in zip(curves.items(), ("#380c12", "#b3261e", "#ff6a2b", "#5d7378")):
        a.plot(s, exact(s, torch.tensor(float(t))), color=colour, lw=2, label=f"t = {t}")
        a.plot(s[::5], u[::5], "o", color=colour, ms=4)
    a.set(title="Forward: exact (lines), PINN (dots)", xlabel="x", ylabel="u")
    a.legend(frameon=False)
    seeds = [r["seed"] for r in out["inverse"]]
    b.axhline(KAPPA, color="#5d7378", lw=2, label="True value")
    b.plot(seeds, [r["kappa_fd_fit"] for r in out["inverse"]], "s", color="#380c12",
           ms=9, mfc="none", label="Finite-difference fit")
    b.plot(seeds, [r["kappa_pinn"] for r in out["inverse"]], "o", color="#ff6a2b", label="PINN")
    b.set(title="Inverse: diffusivity from noisy data", xlabel="Seed", ylabel="κ", xticks=seeds)
    b.legend(frameon=False, loc="upper left")
    c.loglog(POINTS, medians["residual_at_training_points"], "o-", color="#5d7378",
             label="Residual at training points")
    c.loglog(POINTS, medians["residual_at_new_points"], "o-", color="#ff6a2b",
             label="Residual at new points")
    c.loglog(POINTS, medians["relative_error"], "s--", color="#380c12", label="Solution error")
    c.set(title="Forward: too few points overfit", xlabel="Training points",
          ylabel="Median over 5 seeds")
    c.set_xticks(POINTS, [str(n) for n in POINTS])
    c.minorticks_off()
    c.legend(frameon=False)
    for ax in (a, b, c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "results.png", dpi=150)


if __name__ == "__main__":
    main()
