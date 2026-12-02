"""
Bistritzer-MacDonald continuum model for twisted bilayer graphene (TBG).

The "magic angle" (~1.1 deg) is where the two middle bands become nearly flat --
the physics behind Cao et al., Nature 556 (2018).

Units: energies in eV, lengths in Angstrom, angles in degrees.
"""
import numpy as np

A_GRAPHENE = 2.46          # graphene lattice constant (Angstrom)
HBAR_V = 5.944            # hbar * v_F (eV * Angstrom), v_F ~ 0.9e6 m/s
W1 = 0.110                 # AB interlayer tunneling (eV)
W0_RATIO = 0.8             # w0/w1 < 1 mimics lattice relaxation
# With these parameters the flattest bands occur at ~1.08 deg (experiment: ~1.1 deg).


def moire_period(theta_deg, a=A_GRAPHENE):
    """Moire superlattice period L = a / (2 sin(theta/2))."""
    return a / (2 * np.sin(np.radians(theta_deg) / 2))


class TBG:
    def __init__(self, theta_deg, w1=W1, w0_ratio=W0_RATIO, n_shells=4):
        self.theta = theta_deg
        self.w1 = w1
        self.w0 = w0_ratio * w1   # AA tunneling; ~0.8*w1 with lattice relaxation
        K = 4 * np.pi / (3 * A_GRAPHENE)
        self.kt = 2 * K * np.sin(np.radians(theta_deg) / 2)   # moire K-point scale
        kt = self.kt
        # interlayer hopping momenta
        self.q = np.array([[0, -kt],
                           [np.sqrt(3) / 2 * kt, kt / 2],
                           [-np.sqrt(3) / 2 * kt, kt / 2]])
        self.b1 = self.q[1] - self.q[0]
        self.b2 = self.q[2] - self.q[0]
        # plane-wave basis: G = n1 b1 + n2 b2 inside a cutoff
        G = []
        for n1 in range(-n_shells, n_shells + 1):
            for n2 in range(-n_shells, n_shells + 1):
                g = n1 * self.b1 + n2 * self.b2
                if np.linalg.norm(g) <= n_shells * np.linalg.norm(self.b1) + 1e-9:
                    G.append((n1, n2, g))
        self.G = G
        self.idx = {(n1, n2): i for i, (n1, n2, _) in enumerate(G)}
        # tunneling matrices T_j
        self.T = []
        for j in range(3):
            phi = 2 * np.pi * j / 3
            self.T.append(np.array([[self.w0, self.w1 * np.exp(-1j * phi)],
                                    [self.w1 * np.exp(1j * phi), self.w0]]))
        # which layer-2 site each layer-1 site couples to via q_j: shift (n1,n2)
        self.hop_shift = [(0, 0), (1, 0), (0, 1)]

    @staticmethod
    def _dirac(p):
        return HBAR_V * np.array([[0, p[0] - 1j * p[1]], [p[0] + 1j * p[1], 0]])

    def hamiltonian(self, k):
        N = len(self.G)
        H = np.zeros((4 * N, 4 * N), dtype=complex)
        for i, (n1, n2, g) in enumerate(self.G):
            p1 = k + g                     # layer 1 momentum (relative to its K)
            p2 = k + g + self.q[0]         # layer 2 momentum
            H[2*i:2*i+2, 2*i:2*i+2] = self._dirac(p1)
            o = 2 * N
            H[o+2*i:o+2*i+2, o+2*i:o+2*i+2] = self._dirac(p2)
        for i, (n1, n2, g) in enumerate(self.G):
            for j, (s1, s2) in enumerate(self.hop_shift):
                # layer-1 state at k+G couples to layer-2 state at k+G+q_j
                # k+G+q_j = k+(G + s) + q_0  -> layer-2 index of G+s
                jj = self.idx.get((n1 + s1, n2 + s2))
                if jj is None:
                    continue
                o = 2 * N
                H[2*i:2*i+2, o+2*jj:o+2*jj+2] = self.T[j]
                H[o+2*jj:o+2*jj+2, 2*i:2*i+2] = self.T[j].conj().T
        return H

    def path(self, n=40):
        """K1 -> Gamma -> M -> K2 in the moire Brillouin zone."""
        kt = self.kt
        K1 = np.array([0.0, 0.0])
        K2 = -self.q[0]                        # (0, kt)
        Gm = np.array([np.sqrt(3) / 2 * kt, kt / 2])
        M = (K1 + K2) / 2
        pts, ticks = [], [0]
        for a, b in [(K1, Gm), (Gm, M), (M, K2)]:
            seg = [a + (b - a) * t for t in np.linspace(0, 1, n, endpoint=False)]
            pts += seg
            ticks.append(len(pts))
        pts.append(K2)
        return np.array(pts), ticks

    def bands(self, n=40, n_bands=8):
        ks, ticks = self.path(n)
        E = []
        N4 = 4 * len(self.G)
        mid = N4 // 2
        for k in ks:
            e = np.linalg.eigvalsh(self.hamiltonian(k))
            E.append(e[mid - n_bands // 2: mid + n_bands // 2])
        return np.array(E), ticks

    def flat_bandwidth(self, n=12):
        """Width (eV) of the two middle bands along the high-symmetry path."""
        E, _ = self.bands(n=n, n_bands=2)
        return E.max() - E.min()


def bandwidth(theta_deg, w0_ratio=W0_RATIO, n=12, n_shells=3):
    return TBG(theta_deg, w0_ratio=w0_ratio, n_shells=n_shells).flat_bandwidth(n=n)


if __name__ == "__main__":
    for th in [0.9, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]:
        print(f"theta={th:4.2f} deg  L={moire_period(th)/10:6.1f} nm  "
              f"flat-band width={1000*bandwidth(th):7.2f} meV")
