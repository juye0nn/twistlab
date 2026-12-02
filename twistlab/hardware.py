"""
Real-rig environment: same interface as TwistRigEnv, but actions go to the
Arduino over serial and observations come from a webcam through MoireNet.

    pip install pyserial opencv-python
    python -m twistlab.hardware --port /dev/ttyUSB0 --policy runs/sac_twistrig.zip

Target: put the rig where you want it, press 't' in the preview window to
capture that frame as the target, then press 'g' to let the agent drive there
from wherever you move it.
"""
import argparse, sys, time
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .env import MAX_DTHETA, MAX_DSLIDE, N_FEAT


class RealRig:
    def __init__(self, port, baud=115200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=10)
        time.sleep(2.0)                       # Arduino resets on connect
        self.ser.reset_input_buffer()

    def cmd(self, s):
        self.ser.write((s + "\n").encode())
        line = self.ser.readline().decode().strip()
        if not line.startswith("OK"):
            raise RuntimeError(f"rig said: {line!r}")
        _, th, sl = line.split()
        return float(th), float(sl)

    def move(self, dtheta, dslide):
        return self.cmd(f"M {dtheta:.4f} {dslide:.4f}")


class Camera:
    def __init__(self, index=0, size=64, crop=0.8):
        import cv2
        self.cv2, self.cap, self.size, self.crop = cv2, cv2.VideoCapture(index), size, crop

    def frame(self):
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        g = self.cv2.cvtColor(f, self.cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        h, w = g.shape
        s = int(min(h, w) * self.crop)
        g = g[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
        return self.cv2.resize(g, (self.size, self.size), interpolation=self.cv2.INTER_AREA), f


class Perception:
    def __init__(self, weights):
        import torch, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        from train_perception import MoireNet
        self.torch = torch
        self.net = MoireNet(); self.net.load_state_dict(torch.load(weights, map_location="cpu"))
        self.net.eval()

    def __call__(self, img):
        with self.torch.no_grad():
            return self.net(self.torch.tensor(img[None, None])).numpy()[0]


class RealTwistRigEnv(gym.Env):
    def __init__(self, port, weights="runs/moirenet.pt", cam_index=0, max_steps=60):
        self.rig, self.cam, self.perc = RealRig(port), Camera(cam_index), Perception(weights)
        self.max_steps = max_steps
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (2 * N_FEAT + 2,), np.float32)
        self.target_feat = None

    def set_target_from_camera(self):
        self.target_feat = self.perc(self.cam.frame()[0])

    def _obs(self):
        cur = self.perc(self.cam.frame()[0])
        return np.concatenate([cur, self.target_feat, self.last_action]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        assert self.target_feat is not None, "call set_target_from_camera() first"
        self.last_action, self.steps = np.zeros(2, np.float32), 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        self.rig.move(a[0] * MAX_DTHETA, a[1] * MAX_DSLIDE)
        time.sleep(0.15)                      # let vibrations settle
        self.last_action, self.steps = a, self.steps + 1
        obs = self._obs()
        eL = abs(obs[0] - obs[3]) * 4
        eph = abs(np.angle((obs[1] + 1j * obs[2]) * np.conj(obs[4] + 1j * obs[5])))
        success = eL < 0.02 and eph < 0.15
        return obs, -(eL + eph / np.pi), bool(success), self.steps >= self.max_steps, \
            {"success": success, "L_err": eL, "phase_err": eph}


if __name__ == "__main__":
    import cv2
    from stable_baselines3 import SAC, PPO
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--policy", default="runs/ppo_twistrig.zip")
    ap.add_argument("--weights", default="runs/moirenet.pt")
    ap.add_argument("--cam", type=int, default=0)
    args = ap.parse_args()
    Algo = SAC if "sac" in args.policy else PPO
    model = Algo.load(args.policy)
    env = RealTwistRigEnv(args.port, args.weights, args.cam)
    print("keys: t = capture target, g = go (agent drives), q = quit")
    while True:
        _, raw = env.cam.frame()
        cv2.imshow("twistrig", raw)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("t"):
            env.set_target_from_camera(); print("target set:", env.target_feat)
        elif k == ord("g"):
            obs, _ = env.reset(); done = False
            while not done:
                obs, r, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
                cv2.imshow("twistrig", env.cam.frame()[1]); cv2.waitKey(1)
                done = term or trunc
            print("success" if info["success"] else "timeout", f"after {env.steps} steps")
        elif k == ord("q"):
            break
