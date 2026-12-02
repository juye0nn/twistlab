"""
Gymnasium environment for the desktop twistronics rig.

Two motors: twist angle (deg) and sideways slide (mm) of layer 2.
Goal: make the camera see a TARGET moire pattern -- a given moire period AND a
given fringe position (moire phase) at the image center.

Why this is not trivial (and why RL / closed-loop learning is interesting here):
  * The rotation pivot is NOT at the camera center and its position is unknown,
    so changing the angle also drags the fringes sideways (coupled knobs).
  * Motors have backlash and gear-ratio errors (randomized every episode).
  * The moire magnifies tiny slides: 0.1 mm of slide moves fringes by ~L/10.
These are domain-randomized so a policy trained here can transfer to hardware.

obs_mode="state": noisy features [log L, cos/sin of the fringe phase] + targets.
obs_mode="image": 64x64 camera frame + target features (for CNN policies /
                  the perception pipeline).
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .optics import moire_period, moire_phases, camera_image, A_PRINT

THETA_RANGE = (2.0, 12.0)     # deg  -> moire period ~ 28.6 mm .. 4.8 mm
SLIDE_RANGE = (-3.0, 3.0)     # mm
MAX_DTHETA = 0.4              # deg per step at action=1
MAX_DSLIDE = 0.2              # mm per step at action=1
PHASE_IDX = 2                 # harmonic g_3 (has an x-component -> moved by the slide)
N_FEAT = 3
L_SCALE = np.log(moire_period(THETA_RANGE[0]) / moire_period(THETA_RANGE[1]))


def features(theta, slide, pivot):
    L = moire_period(theta)
    ph = moire_phases(theta, slide, pivot)[PHASE_IDX]
    return np.array([np.log(L / A_PRINT) / 4.0, np.cos(ph), np.sin(ph)],
                    dtype=np.float32)


class Motor:
    """Stepper with backlash and a gear-ratio error."""
    def __init__(self, backlash, gain, lo, hi):
        self.backlash, self.gain, self.lo, self.hi = backlash, gain, lo, hi
        self.last_dir = 0
        self.slack = 0.0

    def move(self, pos, cmd):
        if cmd == 0:
            return pos
        d = np.sign(cmd)
        mag = abs(cmd) * self.gain
        if d != self.last_dir and self.last_dir != 0:
            take = min(mag, self.backlash)   # first part of the move takes up slack
            mag -= take
        self.last_dir = d
        return float(np.clip(pos + d * mag, self.lo, self.hi))


class TwistRigEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, obs_mode="state", max_steps=60, randomize=True,
                 obs_noise=0.02, L_tol=0.02, phase_tol=0.15, img_size=64):
        super().__init__()
        self.obs_mode, self.max_steps, self.randomize = obs_mode, max_steps, randomize
        self.obs_noise, self.L_tol, self.phase_tol = obs_noise, L_tol, phase_tol
        self.img_size = img_size
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        n_feat = 2 * N_FEAT + 2   # current feats, target feats, last action
        if obs_mode == "state":
            self.observation_space = spaces.Box(-np.inf, np.inf, (n_feat,), np.float32)
        else:
            self.observation_space = spaces.Dict({
                "image": spaces.Box(0.0, 1.0, (1, img_size, img_size), np.float32),
                "target": spaces.Box(-np.inf, np.inf, (N_FEAT + 2,), np.float32),
            })

    # ---------------------------------------------------------------- helpers
    def _errors(self):
        L, Lt = moire_period(self.theta), moire_period(self.t_theta)
        eL = abs(np.log(L / Lt))
        ph = moire_phases(self.theta, self.slide, self.pivot)[PHASE_IDX]
        pt = moire_phases(self.t_theta, self.t_slide, self.pivot)[PHASE_IDX]
        return eL, float(abs(np.angle(np.exp(1j * (ph - pt)))))

    def _obs(self):
        cur = features(self.theta, self.slide, self.pivot)
        cur = cur + self.obs_noise * self.np_random.standard_normal(N_FEAT).astype(np.float32)
        if self.obs_mode == "state":
            return np.concatenate([cur, self.target_feat, self.last_action]).astype(np.float32)
        img = camera_image(self.theta, self.slide, self.pivot, n=self.img_size,
                           noise=self.obs_noise, rng=self.np_random)
        return {"image": np.clip(img, 0, 1)[None],
                "target": np.concatenate([self.target_feat, self.last_action]).astype(np.float32)}

    # -------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        if self.randomize:
            rad, ang = r.uniform(5, 30), r.uniform(0, 2 * np.pi)
            self.pivot = np.array([rad * np.cos(ang), rad * np.sin(ang)])
            self.m_theta = Motor(r.uniform(0, 0.08), r.uniform(0.92, 1.08), *THETA_RANGE)
            self.m_slide = Motor(r.uniform(0, 0.04), r.uniform(0.92, 1.08), *SLIDE_RANGE)
        else:
            self.pivot = np.array([0.0, 15.0])
            self.m_theta = Motor(0.0, 1.0, *THETA_RANGE)
            self.m_slide = Motor(0.0, 1.0, *SLIDE_RANGE)
        self.theta, self.slide = r.uniform(*THETA_RANGE), r.uniform(*SLIDE_RANGE)
        self.t_theta = r.uniform(*THETA_RANGE)
        self.t_slide = r.uniform(*SLIDE_RANGE)
        if options:
            self.t_theta = options.get("target_theta", self.t_theta)
            self.t_slide = options.get("target_slide", self.t_slide)
        self.target_feat = features(self.t_theta, self.t_slide, self.pivot)
        self.last_action = np.zeros(2, np.float32)
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        self.theta = self.m_theta.move(self.theta, a[0] * MAX_DTHETA)
        self.slide = self.m_slide.move(self.slide, a[1] * MAX_DSLIDE)
        self.last_action = a
        self.steps += 1
        eL, eph = self._errors()
        success = eL < self.L_tol and eph < self.phase_tol
        reward = -(eL / L_SCALE * 4 + eph / np.pi) - 0.01 * float(np.sum(a**2))
        if success:
            reward += 10.0
        truncated = self.steps >= self.max_steps
        info = {"success": success, "L_err": eL, "phase_err": eph,
                "theta": self.theta, "slide": self.slide}
        return self._obs(), float(reward), bool(success), truncated, info

    def render(self):
        img = camera_image(self.theta, self.slide, self.pivot, n=256)
        return (np.stack([img] * 3, -1) * 255).clip(0, 255).astype(np.uint8)


gym.register(id="TwistRig-v0", entry_point="twistlab.env:TwistRigEnv")
