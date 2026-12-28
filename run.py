"""Run the forward and inverse experiments over several seeds and save the results."""

import json
import os
import statistics as st
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.optimize import curve_fit

from pinn import KAPPA, exact, noisy_data, relative_error, train

SEEDS = range(5)


def classical_fit(data):
    """Least-squares fit of kappa using the exact solution: the reference to beat."""
    x, t, u = data
    f = lambda _, k: exact(x, t, k).numpy().ravel()
    return float(curve_fit(f, None, u.numpy().ravel(), p0=[0.5], bounds=(1e-6, 10))[0][0])


def job(args):
    kind, seed = args
    torch.set_num_threads(1)
    if kind == "forward":
        model, _ = train(seed)
        s = torch.linspace(0, 1, 101, dtype=torch.double).reshape(-1, 1)
        with torch.no_grad():
            curves = {str(t): model(s, torch.full_like(s, t)).ravel().tolist()
                      for t in (0.0, 0.1, 0.3, 1.0)}
        return kind, {"seed": seed, "relative_error": relative_error(model), "curves": curves}
    data = noisy_data(seed)
    model, kappa = train(seed, data)
    return kind, {"seed": seed, "kappa_pinn": kappa, "kappa_classical": classical_fit(data),
                  "relative_error": relative_error(model)}


def main():
    out = {"kappa_true": KAPPA, "forward": [], "inverse": []}
    jobs = [(k, s) for k in ("forward", "inverse") for s in SEEDS]
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as pool:
        for kind, result in pool.map(job, jobs):
            out[kind].append(result)

    curves = out["forward"][0]["curves"]
    for r in out["forward"]:
        del r["curves"]
        print(f"forward seed {r['seed']}: relative L2 error {r['relative_error']:.2e}")
    for r in out["inverse"]:
        print(f"inverse seed {r['seed']}: kappa PINN {r['kappa_pinn']:.4f}, "
              f"classical {r['kappa_classical']:.4f}")
    for key in ("kappa_pinn", "kappa_classical"):
        v = [r[key] for r in out["inverse"]]
        print(f"{key}: mean {st.mean(v):.4f}, standard deviation {st.stdev(v):.4f}")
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
    b.plot(seeds, [r["kappa_classical"] for r in out["inverse"]], "s", color="#380c12",
           ms=9, mfc="none", label="Classical fit")
    b.plot(seeds, [r["kappa_pinn"] for r in out["inverse"]], "o", color="#ff6a2b", label="PINN")
    b.set(title="Inverse: diffusivity from noisy data", xlabel="Seed", ylabel="κ", xticks=seeds)
    b.legend(frameon=False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("results.png", dpi=150)


if __name__ == "__main__":
    main()
