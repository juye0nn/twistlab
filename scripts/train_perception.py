"""
Perception: a small CNN that reads the moire period and fringe phase from a
camera frame. Trained purely on simulated frames with domain randomization
(brightness, contrast, blur, vignetting, noise, tilt) so it can transfer to a
real webcam; then fine-tune on ~200 real labeled frames from the rig.

    python scripts/train_perception.py --n 20000 --epochs 10
    python scripts/train_perception.py --finetune real_frames.npz   # (images, theta, slide, pivot)
"""
import argparse, os, sys, time
import numpy as np
import torch, torch.nn as nn
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from twistlab.optics import camera_image
from twistlab.env import features, THETA_RANGE, SLIDE_RANGE

torch.set_num_threads(2)


def augment(img, rng):
    """Make a clean simulated frame look like a cheap webcam frame."""
    n = img.shape[0]
    img = gaussian_filter(img, rng.uniform(0, 1.5))
    yy, xx = np.mgrid[0:n, 0:n] / n - 0.5
    vignette = 1 - rng.uniform(0, 0.5) * (xx**2 + yy**2) * 2
    gradient = 1 + rng.uniform(-0.2, 0.2) * xx + rng.uniform(-0.2, 0.2) * yy
    img = img * rng.uniform(0.5, 1.2) * vignette * gradient + rng.uniform(-0.1, 0.2)
    img = img + rng.uniform(0, 0.08) * rng.standard_normal(img.shape)
    return np.clip(img, 0, 1).astype(np.float32)


def make_dataset(n, rng, size=64):
    X = np.zeros((n, 1, size, size), np.float32)
    Y = np.zeros((n, 3), np.float32)
    for i in range(n):
        th, sl = rng.uniform(*THETA_RANGE), rng.uniform(*SLIDE_RANGE)
        rad, ang = rng.uniform(5, 30), rng.uniform(0, 2 * np.pi)
        piv = np.array([rad * np.cos(ang), rad * np.sin(ang)])
        X[i, 0] = augment(camera_image(th, sl, piv, n=size), rng)
        Y[i] = features(th, sl, piv)
    return X, Y


# standardization of the log-period target (range is narrow: ~0.39..0.84)
L_MEAN, L_STD = 0.61, 0.13


class MoireNet(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                       nn.ReLU(), nn.MaxPool2d(2))
        # 3 input channels: frame + x/y coordinate maps (CoordConv). The fringe
        # phase is an ABSOLUTE position, which a plain conv+pool net can't see.
        self.body = nn.Sequential(c(3, 32), c(32, 64), c(64, 64), c(64, 64))  # 64->4
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 16, 128), nn.ReLU(),
                                  nn.Linear(128, 3))

    def forward(self, x):
        n = x.shape[-1]
        x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-3)
        g = torch.linspace(-1, 1, n, device=x.device)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        x = torch.cat([x, gx.expand(len(x), 1, n, n), gy.expand(len(x), 1, n, n)], 1)
        y = self.head(self.body(x))
        y = torch.cat([y[:, :1] * L_STD + L_MEAN, y[:, 1:]], 1)
        # output [logL/4, cos phi, sin phi] with the phase on the unit circle
        ph = y[:, 1:] / (y[:, 1:].norm(dim=1, keepdim=True) + 1e-6)
        return torch.cat([y[:, :1], ph], 1)


def metrics(pred, Y):
    from twistlab.optics import A_PRINT
    L_p, L_t = np.exp(4 * pred[:, 0]), np.exp(4 * Y[:, 0])
    L_err = np.median(np.abs(L_p / L_t - 1)) * 100
    dph = np.angle((pred[:, 1] + 1j * pred[:, 2]) * np.conj(Y[:, 1] + 1j * Y[:, 2]))
    return L_err, np.median(np.abs(dph))


def train(model, X, Y, Xv, Yv, epochs, lr=2e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]
            p = model(Xt[b])
            loss = (((p[:, 0] - Yt[b, 0]) / L_STD) ** 2).mean() + \
                   ((p[:, 1:] - Yt[b, 1:]) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p = model(torch.tensor(Xv)).numpy()
        Le, pe = metrics(p, Yv)
        print(f"epoch {ep+1:2d}  loss {loss.item():.4f}  val: period err {Le:.2f}%  "
              f"phase err {pe:.3f} rad")
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--finetune", default=None, help=".npz of real frames")
    ap.add_argument("--out", default="runs/moirenet.pt")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = np.random.default_rng(0)

    if args.finetune:
        d = np.load(args.finetune)
        Y = np.stack([features(t, s, p) for t, s, p in zip(d["theta"], d["slide"], d["pivot"])])
        X = d["images"][:, None].astype(np.float32)
        k = int(0.8 * len(X))
        model = MoireNet(); model.load_state_dict(torch.load(args.out))
        train(model, X[:k], Y[:k], X[k:], Y[k:], epochs=args.epochs, lr=3e-4)
        torch.save(model.state_dict(), args.out.replace(".pt", "_real.pt"))
        sys.exit()

    t0 = time.time()
    X, Y = make_dataset(args.n, rng)
    Xv, Yv = make_dataset(1000, np.random.default_rng(1))
    print(f"simulated {args.n} frames in {time.time()-t0:.0f}s")
    model = train(MoireNet(), X, Y, Xv, Yv, args.epochs)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)
