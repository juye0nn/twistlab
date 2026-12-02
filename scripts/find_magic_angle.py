"""
Bayesian optimization finds the magic angle with few "experiments".

Each band-structure calculation stands in for an expensive measurement. A
Gaussian-process surrogate + Expected Improvement picks the next twist angle to
try. Compared against a uniform grid sweep and random search with the same
budget.

    python scripts/find_magic_angle.py            # 1D: twist angle
    python scripts/find_magic_angle.py --two-d    # 2D: twist angle x w0/w1 (relaxation)
"""
import argparse, os, sys
import warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from twistlab.bands import bandwidth

LO, HI = 0.95, 1.5      # twist-angle window (deg)
W_LO, W_HI = 0.6, 1.0   # w0/w1 window for 2D mode


def objective(x):
    """log10 of flat-band width in meV (lower = flatter)."""
    th, r = (x[0], x[1]) if len(x) == 2 else (x[0], 0.8)
    return np.log10(1000 * bandwidth(th, w0_ratio=r))


def expected_improvement(mu, sd, best, xi=0.01):
    sd = np.maximum(sd, 1e-9)
    z = (best - mu - xi) / sd
    return (best - mu - xi) * norm.cdf(z) + sd * norm.pdf(z)


def bayes_opt(dim, budget, rng, n_init=4):
    lo = np.array([LO, W_LO][:dim]); hi = np.array([HI, W_HI][:dim])
    X = lo + (hi - lo) * rng.random((n_init, dim))
    y = np.array([objective(x) for x in X])
    kernel = ConstantKernel(1.0) * Matern(length_scale=[0.1] * dim, nu=2.5) + WhiteKernel(1e-3)
    while len(y) < budget:
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=3,
                                      random_state=0).fit((X - lo) / (hi - lo), y)
        cand = rng.random((4000, dim))
        mu, sd = gp.predict(cand, return_std=True)
        x_next = lo + (hi - lo) * cand[np.argmax(expected_improvement(mu, sd, y.min()))]
        X = np.vstack([X, x_next]); y = np.append(y, objective(x_next))
    return X, y


def grid_search(dim, budget):
    if dim == 1:
        X = np.linspace(LO, HI, budget)[:, None]
    else:
        m = int(np.sqrt(budget))
        a, b = np.meshgrid(np.linspace(LO, HI, m), np.linspace(W_LO, W_HI, m))
        X = np.stack([a.ravel(), b.ravel()], 1)
    return X, np.array([objective(x) for x in X])


def best_so_far(y):
    return np.minimum.accumulate(y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--two-d", action="store_true")
    ap.add_argument("--budget", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    dim = 2 if args.two_d else 1
    os.makedirs(args.out, exist_ok=True)

    # ground truth (1D) for the plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if dim == 1:
        ths = np.linspace(LO, HI, 120)
        truth = [objective([t]) for t in ths]
        axes[0].plot(ths, 10 ** np.array(truth), "k-", lw=1, label="true flat-band width")
        print(f"ground truth: flattest at {ths[np.argmin(truth)]:.3f} deg, "
              f"{10**min(truth):.2f} meV")

    curves = {"Bayesian opt": [], "random": [], "grid": []}
    for s in range(args.seeds):
        rng = np.random.default_rng(s)
        Xb, yb = bayes_opt(dim, args.budget, rng)
        curves["Bayesian opt"].append(best_so_far(yb))
        Xr = np.array([LO, W_LO][:dim]) + (np.array([HI, W_HI][:dim]) - np.array([LO, W_LO][:dim])) * rng.random((args.budget, dim))
        curves["random"].append(best_so_far(np.array([objective(x) for x in Xr])))
        if s == 0:
            print(f"BO best: x={np.round(Xb[np.argmin(yb)], 4)}, width={10**yb.min():.2f} meV")
            if dim == 1:
                axes[0].scatter(Xb[:, 0], 10 ** yb, c=np.arange(len(yb)), cmap="viridis",
                                s=30, zorder=3, label="BO samples (color = order)")
    Xg, yg = grid_search(dim, args.budget)
    g = best_so_far(yg)
    curves["grid"] = [g]
    print(f"grid best: x={np.round(Xg[np.argmin(yg)], 4)}, width={10**yg.min():.2f} meV")

    for name, cs in curves.items():
        cs = 10 ** np.array(cs)
        m = np.median(cs, 0)
        axes[1].plot(np.arange(1, len(m) + 1), m, lw=2, label=name)
        if len(cs) > 1:
            axes[1].fill_between(np.arange(1, len(m) + 1), cs.min(0), cs.max(0), alpha=0.2)
    axes[1].set_yscale("log"); axes[1].set_xlabel("number of calculations ('experiments')")
    axes[1].set_ylabel("best flat-band width found (meV)"); axes[1].legend()
    axes[1].set_title("Finding the magic angle")
    if dim == 1:
        axes[0].set_yscale("log"); axes[0].set_xlabel("twist angle (deg)")
        axes[0].set_ylabel("flat-band width (meV)"); axes[0].legend(fontsize=8)
        axes[0].set_title("Where BO chose to look")
    else:
        axes[0].axis("off")
    plt.tight_layout()
    f = os.path.join(args.out, f"magic_angle_bo_{dim}d.png")
    plt.savefig(f, dpi=150); print("saved", f)
