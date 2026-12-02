"""
Optics of the desktop rig: two printed hexagonal lattices (transparency film),
one rotated about a pivot and slid sideways by motors.

What the camera sees (backlit overlay, blurred by the lens) is the MOIRE pattern:
the low-frequency part of the product of the two transmissions,

    I(r) ~ sum_i cos( (g_i - R g_i) . r + (R g_i) . t )

where g_i are the lattice's reciprocal vectors, R the rotation and t the
translation of layer 2. A laser through the stack gives the far-field
(Fourier) pattern instead: Bragg spots of each layer plus moire satellites.
"""
import numpy as np

A_PRINT = 1.0    # printed lattice constant (mm)
FOV = 40.0       # camera field of view (mm)


def recip_vectors(a=A_PRINT):
    g = 4 * np.pi / (np.sqrt(3) * a)
    angs = np.radians([90, 210, 330])
    return np.stack([g * np.cos(angs), g * np.sin(angs)], axis=1)   # (3,2)


def rot(theta_deg):
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    return np.array([[c, -s], [s, c]])


def layer2_translation(theta_deg, slide_mm, pivot_mm):
    """Layer 2 maps x -> R x + t. Rotating about `pivot` then sliding along x."""
    R = rot(theta_deg)
    p = np.asarray(pivot_mm, float)
    return p - R @ p + np.array([slide_mm, 0.0])


def moire_period(theta_deg, a=A_PRINT):
    return a / (2 * np.sin(np.radians(abs(theta_deg)) / 2))


def moire_phases(theta_deg, slide_mm, pivot_mm, a=A_PRINT):
    """Phases of the 3 moire harmonics at the camera center (2 are independent)."""
    G = recip_vectors(a)
    R = rot(theta_deg)
    t = layer2_translation(theta_deg, slide_mm, pivot_mm)
    return np.array([(R @ g) @ t for g in G]) % (2 * np.pi)


def camera_image(theta_deg, slide_mm, pivot_mm, n=64, fov=FOV, a=A_PRINT,
                 noise=0.0, rng=None):
    """Simulated camera frame of the backlit overlay (n x n, values ~[0,1])."""
    G = recip_vectors(a)
    R = rot(theta_deg)
    t = layer2_translation(theta_deg, slide_mm, pivot_mm)
    x = (np.arange(n) - n / 2 + 0.5) * fov / n
    X, Y = np.meshgrid(x, x)
    I = np.zeros_like(X)
    for g in G:
        q = g - R @ g
        I += np.cos(q[0] * X + q[1] * Y + (R @ g) @ t)
    I = (I + 1.5) / 4.5
    if noise > 0:
        rng = rng or np.random.default_rng()
        I = I + noise * rng.standard_normal(I.shape)
    return I.astype(np.float32)


def laser_pattern(theta_deg, n=256, extent=None, a=A_PRINT, spot=0.6):
    """Far-field (laser diffraction) intensity: spots at combinations of g and Rg.

    Returns an n x n image in reciprocal space (log-scaled), for visualization.
    """
    G = recip_vectors(a)
    R = rot(theta_deg)
    g = np.linalg.norm(G[0])
    extent = extent or 2.6 * g
    k = np.linspace(-extent, extent, n)
    KX, KY = np.meshgrid(k, k)
    img = np.zeros_like(KX)
    peaks = [(np.zeros(2), 1.0)]
    for gi in G:
        for v, amp in [(gi, 0.5), (-gi, 0.5), (R @ gi, 0.5), (-(R @ gi), 0.5),
                       (gi - R @ gi, 0.25), (-(gi - R @ gi), 0.25),
                       (gi + R @ gi, 0.12), (-(gi + R @ gi), 0.12)]:
            peaks.append((v, amp))
    w = spot * g / 20
    for v, amp in peaks:
        img += amp * np.exp(-((KX - v[0])**2 + (KY - v[1])**2) / (2 * w**2))
    return np.log1p(50 * img)
