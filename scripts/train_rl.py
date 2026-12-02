"""
Train an RL agent (PPO or SAC) to dial in a target moire pattern, then compare
against a hand-tuned PID controller on the same randomized rigs.

    python scripts/train_rl.py --algo ppo --steps 1000000   (PPO trains ~35x faster on CPU)
"""
import argparse, json, os, sys, time
import numpy as np
import torch
torch.set_num_threads(2)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from twistlab.env import TwistRigEnv
from twistlab.controllers import PIDController


def evaluate(policy_fn, n=200, seed=1000):
    env = TwistRigEnv()
    succ, steps, final_L, final_ph = 0, [], [], []
    for i in range(n):
        obs, _ = env.reset(seed=seed + i)
        if hasattr(policy_fn, "reset"):
            policy_fn.reset()
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(policy_fn(obs))
            done = term or trunc
        succ += info["success"]
        if info["success"]:
            steps.append(env.steps)
        final_L.append(info["L_err"]); final_ph.append(info["phase_err"])
    return {"success_rate": succ / n,
            "median_steps_to_success": float(np.median(steps)) if steps else None,
            "median_final_period_err_pct": float(100 * np.median(final_L)),
            "median_final_phase_err_rad": float(np.median(final_ph))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    if args.algo == "ppo":
        venv = make_vec_env(TwistRigEnv, n_envs=8, seed=0)
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=256, gamma=0.98,
                    learning_rate=3e-4, ent_coef=0.0, verbose=0, seed=0, device="cpu")
    else:
        venv = make_vec_env(TwistRigEnv, n_envs=1, seed=0)
        model = SAC("MlpPolicy", venv, gamma=0.98, learning_rate=3e-4,
                    buffer_size=200_000, learning_starts=2000, verbose=0, seed=0, device="cpu")
    model.learn(total_timesteps=args.steps, progress_bar=False)
    path = os.path.join(args.out, f"{args.algo}_twistrig")
    model.save(path)
    print(f"trained {args.algo} for {args.steps} steps in {time.time()-t0:.0f}s -> {path}.zip")

    rl = lambda obs: model.predict(obs, deterministic=True)[0]
    results = {"rl_" + args.algo: evaluate(rl), "pid": evaluate(PIDController()),
               "random": evaluate(lambda o: np.random.uniform(-1, 1, 2))}
    print(json.dumps(results, indent=2))
    json.dump(results, open(os.path.join(args.out, f"eval_{args.algo}.json"), "w"), indent=2)
