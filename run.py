"""Run the forward and inverse experiments over several seeds and save the results."""

import json
import os
import statistics as st
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from pinn import KAPPA, NOISE, exact, noisy_data, relative_error, train
from reference import best_possible_sd, fit_kappa

SEEDS = range(5)
POINTS = (25, 50, 100, 200)     # collocation points in the refinement study
FITS = {"kappa_pinn": "PINN", "kappa_exact_fit": "fit with exact solution",
        "kappa_fd_fit": "fit with finite differences"}


def job(args):
    kind, seed, points = args
    torch.set_num_threads(1)
    if kind == "refinement":
        return kind, {"seed": seed, "points": points,
                      "relative_error": relative_error(train(seed, points=points)[0])}
    if kind == "forward":
        model, _ = train(seed)
        s = torch.linspace(0, 1, 101, dtype=torch.double).reshape(-1, 1)
        with torch.no_grad():
            curves = {str(t): model(s, torch.full_like(s, t)).ravel().tolist()
                      for t in (0.0, 0.1, 0.3, 1.0)}
        return kind, {"seed": seed, "relative_error": relative_error(model), "curves": curves}
    data = noisy_data(seed)
    model, kappa = train(seed, data)
    x, t, u = (a.numpy().ravel() for a in data)
    return kind, {"seed": seed, "kappa_pinn": kappa,
                  "kappa_exact_fit": fit_kappa(x, t, u, "exact"),
                  "kappa_fd_fit": fit_kappa(x, t, u, "fd"),
                  "best_possible_sd": best_possible_sd(x, t, KAPPA, NOISE),
                  "relative_error": relative_error(model)}


def main():
    out = {"kappa_true": KAPPA, "forward": [], "inverse": [], "refinement": []}
    jobs = [(k, s, 1000) for k in ("forward", "inverse") for s in SEEDS]
    jobs += [("refinement", s, n) for n in POINTS for s in SEEDS]
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as pool:
        for kind, result in pool.map(job, jobs):
            out[kind].append(result)

    curves = out["forward"][0]["curves"]
    for r in out["forward"]:
        del r["curves"]
        print(f"forward seed {r['seed']}: relative L2 error {r['relative_error']:.2e}")
    for r in out["inverse"]:
        print(f"inverse seed {r['seed']}: kappa PINN {r['kappa_pinn']:.4f}, "
              f"exact fit {r['kappa_exact_fit']:.4f}, finite-difference fit {r['kappa_fd_fit']:.4f}")
    for key, name in FITS.items():
        v = [r[key] for r in out["inverse"]]
        print(f"{name}: mean {st.mean(v):.4f}, standard deviation {st.stdev(v):.4f}")
    print(f"best possible sd: {st.mean(r['best_possible_sd'] for r in out['inverse']):.4f}")
    for n in POINTS:
        e = [r["relative_error"] for r in out["refinement"] if r["points"] == n]
        print(f"{n} points: median error {st.median(e):.1e}, range {min(e):.1e} to {max(e):.1e}")
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    s = torch.linspace(0, 1, 101, dtype=torch.double)
    for (t, u), c in zip(curves.items(), ("#380c12", "#b3261e", "#ff6a2b", "#5d7378")):
        a.plot(s, exact(s, torch.tensor(float(t))), color=c, lw=2, label=f"t = {t}")
        a.plot(s[::5], u[::5], "o", color=c, ms=4)
    a.set(title="Forward: exact (lines), PINN (dots)", xlabel="x", ylabel="u")
    a.legend(frameon=False)
    seeds = [r["seed"] for r in out["inverse"]]
    b.axhline(KAPPA, color="#5d7378", lw=2, label="True value")
    b.plot(seeds, [r["kappa_fd_fit"] for r in out["inverse"]], "s", color="#380c12",
           ms=9, mfc="none", label="Finite-difference fit")
    b.plot(seeds, [r["kappa_pinn"] for r in out["inverse"]], "o", color="#ff6a2b", label="PINN")
    b.set(title="Inverse: diffusivity from noisy data", xlabel="Seed", ylabel="κ", xticks=seeds)
    b.legend(frameon=False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("results.png", dpi=150)


if __name__ == "__main__":
    main()
