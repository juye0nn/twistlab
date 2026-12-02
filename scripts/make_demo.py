"""
Make the two GIFs for the project page / email:

  figures/agent_rollout.gif  -- trained agent dials the rig into a target pattern
  figures/magic_sweep.gif    -- twist sweep: moire lattice + bands flattening at ~1.08 deg

    python scripts/make_demo.py --policy runs/ppo_twistrig.zip
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from twistlab.env import TwistRigEnv
from twistlab.optics import camera_image, laser_pattern
from twistlab.bands import TBG, moire_period


def fig_to_img(fig):
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return im


def rollout_gif(policy_path, out, seed=7):
    from stable_baselines3 import PPO, SAC
    model = (SAC if "sac" in policy_path else PPO).load(policy_path, device="cpu")
    env = TwistRigEnv(obs_mode="state")
    obs, _ = env.reset(seed=seed)
    target = camera_image(env.t_theta, env.t_slide, env.pivot, n=160)
    frames, errs = [], []
    done, info = False, {}
    for t in range(env.max_steps + 1):
        cur = camera_image(env.theta, env.slide, env.pivot, n=160)
        fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
        ax[0].imshow(cur, cmap="magma"); ax[0].set_title(f"camera  (twist {env.theta:.2f}°)")
        ax[1].imshow(target, cmap="magma"); ax[1].set_title("target pattern")
        ax[2].imshow(laser_pattern(env.theta, n=160), cmap="inferno")
        ax[2].set_title("laser diffraction")
        for a in ax[:3]:
            a.set_xticks([]); a.set_yticks([])
        if errs:
            e = np.array(errs)
            ax[3].semilogy(100 * e[:, 0] + 1e-3, label="period error (%)")
            ax[3].semilogy(e[:, 1] + 1e-3, label="fringe phase error (rad)")
        ax[3].set_xlim(0, max(20, len(errs))); ax[3].set_ylim(1e-2, 200)
        ax[3].set_xlabel("agent step")
        if errs:
            ax[3].legend(loc="upper right", fontsize=8)
        status = "LOCKED ON" if info.get("success") else "searching..."
        ax[3].set_title(f"RL agent: {status}")
        frames.append(fig_to_img(fig))
        if done:
            frames += [frames[-1]] * 8
            break
        obs, r, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
        errs.append((info["L_err"], info["phase_err"]))
        done = term or trunc
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=180, loop=0)
    print("saved", out, f"({len(frames)} frames, success={info.get('success')})")


def magic_gif(out):
    thetas = np.concatenate([np.linspace(2.0, 1.2, 10), np.linspace(1.18, 1.0, 12),
                             np.linspace(1.0, 1.08, 6)])
    frames = []
    for th in thetas:
        m = TBG(th, n_shells=3)
        E, ticks = m.bands(n=14, n_bands=8)
        fig, ax = plt.subplots(1, 2, figsize=(9, 4))
        # two overlaid atomic lattices (layer 1 x layer 2 transmission), 2 moire periods wide
        lim = 1.1 * moire_period(th, a=1.0)
        x = np.linspace(-lim, lim, 520)
        X, Y = np.meshgrid(x, x)
        G = 4 * np.pi / np.sqrt(3) * np.stack([np.cos(np.radians([90, 210, 330])),
                                               np.sin(np.radians([90, 210, 330]))], 1)
        c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
        R = np.array([[c, -s], [s, c]])
        lay = lambda Gs: (sum(np.cos(g[0] * X + g[1] * Y) for g in Gs) + 1.5) / 4.5
        from scipy.ndimage import gaussian_filter
        img = lay(G) * lay(G @ R.T)
        img = 0.55 * img + 0.45 * gaussian_filter(img, 520 / (2 * lim) * 0.8)  # atoms + moire glow
        ax[0].imshow(img, cmap="magma", extent=[-lim, lim, -lim, lim],
                     vmin=0, vmax=np.percentile(img, 99.5))
        ax[0].set_xticks([]); ax[0].set_yticks([])
        ax[0].set_title(f"twist {th:.2f}°   moiré period {moire_period(th)/10:.1f} nm")
        ax[1].plot(1000 * E, "k", lw=1)
        mid = E.shape[1] // 2
        ax[1].plot(1000 * E[:, mid - 1:mid + 1], color="#dc2626", lw=2)
        ax[1].set_ylim(-120, 120); ax[1].set_xticks(ticks); ax[1].set_xticklabels(["K", "Γ", "M", "K'"])
        w = 1000 * (E[:, mid - 1:mid + 1].max() - E[:, mid - 1:mid + 1].min())
        ax[1].set_ylabel("energy (meV)")
        ax[1].set_title(f"flat-band width {w:.1f} meV" + ("  ← magic angle" if w < 3 else ""))
        plt.tight_layout()
        frames.append(fig_to_img(fig))
    frames += [frames[-1]] * 10
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=200, loop=0)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="runs/ppo_twistrig.zip")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rollout_gif(args.policy, os.path.join(args.out, "agent_rollout.gif"))
    magic_gif(os.path.join(args.out, "magic_sweep.gif"))
