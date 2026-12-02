# TwistLab — a self-driving desktop twistronics rig

![RL agent locking onto a target moiré pattern](figures/agent_rollout.gif)

![Twist sweep: bands flatten at the magic angle](figures/magic_sweep.gif)

![Bayesian optimization finds the magic angle](figures/magic_angle_bo_1d.png)

A macroscopic, ML-controlled analog of on-chip twist control of 2D materials
(cf. Tang, ..., Cao, *Nature* 632, 1038 (2024)). Two printed hexagonal lattices,
one twisted and slid by stepper motors; a camera sees the moiré pattern, a laser
shows its diffraction. Three ML layers sit on top:

| Layer | Method | File |
|---|---|---|
| Physics | Bistritzer–MacDonald model of twisted bilayer graphene (magic angle ≈ 1.08°) | `twistlab/bands.py` |
| Discovery | Gaussian-process Bayesian optimization finds the magic angle in ~6 calculations | `scripts/find_magic_angle.py` |
| Perception | CNN (with CoordConv) reads moiré period + fringe phase from camera frames; trained on simulated, domain-randomized frames | `scripts/train_perception.py` |
| Control | PPO agent (Gymnasium env w/ unknown pivot, backlash, gear error) vs tuned PID | `twistlab/env.py`, `scripts/train_rl.py` |
| Hardware | Arduino firmware + real-rig Gym env (webcam + serial) | `firmware/`, `twistlab/hardware.py` |

## Where this went next

This rig was stage 1 of a longer project. It continues in
[moiremap](https://github.com/juye0nn/moiremap) (mapping twist and strain disorder with
calibrated ML, real materials, database screening). The full story, including what
failed and changed at each step, is in
[moiremap/HISTORY.md](https://github.com/juye0nn/moiremap/blob/main/HISTORY.md).

## Quick start
```bash
pip install -r requirements.txt
python -m twistlab.bands                        # band widths vs twist angle
python scripts/find_magic_angle.py              # BO vs grid vs random -> figures/
python scripts/train_rl.py                      # PPO 1M steps (~5 min CPU) + PID comparison
python scripts/train_perception.py              # CNN on 20k simulated frames
python scripts/make_demo.py                     # GIFs for the project page
```

## Results so far (simulation)
- **Magic angle:** flattest bands at **1.079°**, width 0.77 meV (experiment: ~1.1°).
- **Bayesian optimization:** reaches < 1 meV in ~6–8 calculations; a 20-point grid
  sweep never gets below 3.3 meV (it steps over the sharp minimum).
- **RL control (200 randomized rigs):** PPO 95% success, median 15 steps;
  tuned PID 98%, median 15 steps; random 5%.
  Honest read: on this 2-knob task a well-tuned PID is already enough. The RL
  agent learned to match it *without being given the physics or gains*. The
  interesting experiments are where PID's fixed gains break (see below).
- **Perception CNN (8k simulated webcam-style frames, 6 epochs):** median error
  **1.75%** on moiré period and **0.032 rad** on fringe phase. CoordConv + target
  standardization were essential: a plain conv+pool net stalled at 21% / 0.84 rad,
  because pooling throws away the absolute fringe position.

## Experiments worth running next
1. **Harder rigs:** raise backlash / gear-ratio spread / add a flipped motor
   direction; evaluate PID vs RL vs a recurrent (LSTM) policy that can infer
   the rig's quirks within an episode.
2. **Sim-to-real:** collect ~200 labeled real frames (`--finetune real.npz`) and
   measure how much fine-tuning closes the gap.
3. **End-to-end:** train the policy on `obs_mode="image"` (CnnPolicy) and
   compare to the modular CNN → policy pipeline.
4. **2D BO:** `find_magic_angle.py --two-d` maps how lattice relaxation
   (w0/w1) shifts the magic angle.
5. **Other materials:** pull lattice constants from C2DB / JARVIS to model
   heterobilayers (lattice mismatch moiré), print two different spacings.

## Hardware
- Arduino Uno + CNC shield v3 + 2× A4988 drivers, 2× NEMA17 steppers, 12 V supply
- GT2 belt + 20T/60T pulleys (twist axis, 0.0375°/step), T8 lead screw + carriage (slide, 2.5 µm/step)
- 2× transparency sheets printed with a hexagonal dot lattice (a = 1 mm)
- LED light pad (backlight), USB webcam, red laser pointer
- 3D-printed or laser-cut frames (rotating ring for layer 2)

Flash `firmware/twistrig/twistrig.ino` (needs the AccelStepper library), then:
```bash
pip install pyserial opencv-python
python -m twistlab.hardware --port /dev/ttyUSB0   # 't' = capture target, 'g' = agent drives
```

## Physics notes
- Moiré period: L = a / (2 sin(θ/2)). Sliding layer 2 by u moves the fringes by
  ~u / (2 sin(θ/2)) — the moiré *magnifies* motion (great for precision sensing).
- Rotating about a pivot that is not the camera center also drags the fringes,
  which couples the two knobs — the main reason closed-loop control is needed.
- BM parameters: ħv_F = 5.944 eV·Å, w1 = 110 meV, w0/w1 = 0.8.
