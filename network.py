"""A small U-Net that maps water on a 5 m grid from 10 m satellite images."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from features import UP



def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class PondNet(nn.Module):
    def __init__(self, channels, width=24):
        super().__init__()
        w = width
        self.enter, self.down1, self.down2 = block(channels, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.up1, self.up2 = block(6 * w, 2 * w), block(3 * w, 2 * w)
        self.fine = nn.Sequential(nn.Conv2d(2 * w, w * UP ** 2, 3, padding=1), nn.PixelShuffle(UP), nn.ReLU(inplace=True),
                                  nn.Conv2d(w, w, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(w, 1, 1))

    def forward(self, x):
        a = self.enter(x)
        b = self.down1(F.max_pool2d(a, 2))
        c = self.down2(F.max_pool2d(b, 2))
        b = self.up1(torch.cat([F.interpolate(c, scale_factor=2, mode="bilinear"), b], 1))
        a = self.up2(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear"), a], 1))
        return self.fine(a)


def batch(areas, land, rng, n=16, size=64):
    """Random crops, flipped and turned. Image dates are shuffled so their order does not matter.
    One crop in four comes from the marsh, salt and crop areas."""
    xs, ys, ws = [], [], []
    for i in range(n):
        pool = land if land and i % 4 == 0 else areas
        d = pool[rng.integers(len(pool))]
        r, c = (rng.integers(0, s - size) for s in d["image"].shape[1:])
        s, f = np.s_[:, r:r + size, c:c + size], np.s_[r * UP:(r + size) * UP, c * UP:(c + size) * UP]
        x = d["image"][s]
        x = x.reshape(4, -1, size, size)[rng.permutation(4)].reshape(x.shape)
        x = x * rng.normal(1, 0.05, (len(x), 1, 1)) + rng.normal(0, 0.1, (len(x), 1, 1))
        y, w = d["fine_share"][f], d["fine_weight"][f]
        k, flip = rng.integers(4), rng.integers(2)
        out = [np.rot90(v, k, (-2, -1)) for v in (x, y, w)]
        if flip:
            out = [v[..., ::-1] for v in out]
        for box, v in zip((xs, ys, ws), out):
            box.append(v.copy())
    return (torch.from_numpy(np.stack(v).astype("float32")) for v in (xs, ys, ws))


def train(areas, land=(), steps=900, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PondNet(areas[0]["image"].shape[0]).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    net.train()
    for _ in range(steps):
        x, y, w = batch(areas, land, rng)
        p = net(x.to(memory_format=torch.channels_last))[:, 0]
        bce = (F.binary_cross_entropy_with_logits(p, y, reduction="none") * w).sum() / w.sum()
        q = torch.sigmoid(p) * w
        dice = 1 - (2 * (q * y).sum() + 1) / (q.sum() + (y * w).sum() + 1)
        opt.zero_grad()
        (bce + 0.5 * dice).backward()
        opt.step()
        plan.step()
    return net.eval()


@torch.no_grad()
def predict(net, d):
    """Average over four flips, padding so the size divides by four."""
    x = torch.from_numpy(d["image"])[None]
    h, w = x.shape[-2:]
    x = F.pad(x, (0, -w % 4, 0, -h % 4), mode="replicate")
    total = 0
    for flip in ([], [2], [3], [2, 3]):
        total = total + torch.flip(torch.sigmoid(net(torch.flip(x, flip))), flip)
    return (total / 4)[0, 0, :h * UP, :w * UP].numpy()


def enlarge(a):
    """Smoothly resize a 10 m map to the 5 m grid."""
    t = torch.from_numpy(a.astype("float32"))[None, None]
    return F.interpolate(t, scale_factor=UP, mode="bilinear", align_corners=False)[0, 0].numpy()
