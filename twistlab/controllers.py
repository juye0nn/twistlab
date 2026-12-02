"""Classical baseline: two independent PI loops (twist <- period error,
slide <- fringe-phase error). It ignores the pivot coupling and backlash,
which is exactly what a learned policy can exploit."""
import numpy as np


class PIDController:
    def __init__(self, kp_L=4.0, ki_L=0.0, kp_ph=0.8, ki_ph=0.0):
        self.kp_L, self.ki_L, self.kp_ph, self.ki_ph = kp_L, ki_L, kp_ph, ki_ph
        self.reset()

    def reset(self):
        self.iL = 0.0
        self.iph = 0.0

    def __call__(self, obs):
        cur, tgt = obs[:3], obs[3:6]
        eL = cur[0] - tgt[0]                          # log-period error (/4)
        eph = np.angle((cur[1] + 1j * cur[2]) * np.conj(tgt[1] + 1j * tgt[2]))
        self.iL += eL
        self.iph += eph
        # bigger twist -> smaller period, so twist in the direction of +eL
        a_theta = self.kp_L * 4 * eL / 0.4 * 0.5 + self.ki_L * self.iL
        # positive slide increases phase of g3 -> slide against the error
        a_slide = -(self.kp_ph * eph + self.ki_ph * self.iph)
        return np.clip(np.array([a_theta, a_slide], np.float32), -1, 1)
