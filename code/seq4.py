"""seq4.py - forecasting of LiDAR sequences: 4D occupancy world models and range-image predictors, first-pass check (S-train).

    python p4/seq4.py --model occworld      # occworld dome dfit_occworld t3former | spfnet s2net
Data: data/p4_seq.npz (KITTI tracking, 0.5 s steps, sequences 0-15 train, 16-20 val). 4 past steps -> 4 future steps (2 s).
Occupancy models: cells occupied in the single scan (0.8 x 0.8 x 0.5 m), not the accumulated Occ3D / nuScenes labels of the papers;
metric IoU over the 4 future steps, reference = the last scan repeated. Range models: mean absolute range error (m) on pixels with a
return, lower is better, reference = the last range image repeated. The planned ego motion (distance, yaw change) of the future steps
is given to the occupancy models. Pass: loss decreased and better than the reference. Compact re-implementations of the main idea of each
paper, not the authors' code.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed

NOTES = {
    "occworld": "OccWorld (Zheng et al. 2023): scene tokenizer (VQ-VAE) and a spatial-temporal transformer that predicts the tokens of the next "
                "steps. Workshop: 16 x 16 tokens, 512 codes, all future steps from learned queries with a causal temporal mask",
    "dome": "DOME (Gu et al. 2024): continuous occupancy autoencoder and a diffusion transformer over the future latents conditioned on the "
            "past and the trajectory. Workshop: 8 x 16 x 16 latent, 20 sampling steps",
    "dfit_occworld": "DFIT-OccWorld (Zhang et al. 2024): future occupancy by warping the present one; static cells follow the ego motion, "
                     "moving cells a predicted voxel flow, plus a new-cell residual",
    "t3former": "T3Former (Xu et al. 2025): compact triplane representation, multi-scale temporal transformer that predicts the change of the "
                "triplanes step by step",
    "spfnet": "SPFNet (Weng et al. 2020): range-map encoder, LSTM over the past, decoder of the future range maps and masks",
    "s2net": "S2Net (Weng et al. 2022): SPFNet with a stochastic latent per step (conditional VAE), pyramid skip connections. The mean latent "
             "is used in the test",
}
OCC = ("occworld", "dome", "dfit_occworld", "t3former")
AE_FIRST = ("occworld", "dome")                                                     # an autoencoder is trained in the first third (occ4d.py adds more)
T = 4


def c2(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.SiLU())


class AE(nn.Module):
    """occupancy [B 8 64 64] (height as channels) <-> latent [B c 16 16]"""
    def __init__(self, c, vq=False):
        super().__init__()
        self.e = nn.Sequential(c2(8, 64), c2(64, 128, 2), c2(128, 128), c2(128, 256, 2), c2(256, 256), nn.Conv2d(256, c, 1))
        self.d = nn.Sequential(c2(c, 256), c2(256, 256), nn.Upsample(scale_factor=2), c2(256, 128), c2(128, 128), nn.Upsample(scale_factor=2),
                               c2(128, 64), nn.Conv2d(64, 8, 3, 1, 1))
        self.vq = vq
        if vq:
            self.register_buffer("cb", torch.randn(512, c))
            self.register_buffer("n", torch.ones(512))
            self.register_buffer("s", self.cb.clone())

    @torch.autocast("cuda", enabled=False)
    def quant(self, z):
        z = z.float()
        q = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        k = torch.cdist(q, self.cb).argmin(1)
        if self.training:
            with torch.no_grad():
                o = F.one_hot(k, 512).float()
                self.n.mul_(0.99).add_(o.sum(0), alpha=0.01)
                self.s.mul_(0.99).add_(o.T @ q, alpha=0.01)
                self.cb.copy_(self.s / self.n.clamp_min(1e-3)[:, None])
                dead = self.n < 0.05
                if dead.any():
                    r = q[torch.randint(len(q), (int(dead.sum()),), device=q.device)].detach()
                    self.cb[dead], self.s[dead], self.n[dead] = r, r, 1.0
        e = self.cb[k].view(z.shape[0], 16, 16, -1).permute(0, 3, 1, 2)
        return z + (e - z).detach(), F.mse_loss(z, e.detach()), k.view(len(z), 256)


def occ_loss(o, y):
    p = torch.sigmoid(o.float())
    dice = 1 - 2 * ((p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(o.float(), y, pos_weight=torch.tensor(3.0, device=y.device)) + dice


class ST(nn.Module):
    """factorised transformer over [B T 256 d]: space, then time (optional causal mask), adaptive shift / scale from a condition"""
    def __init__(self, d, n):
        super().__init__()
        mk = lambda: nn.TransformerEncoderLayer(d, 8, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True)          # noqa: E731
        self.s, self.t, self.c = nn.ModuleList([mk() for _ in range(n)]), nn.ModuleList([mk() for _ in range(n)]), nn.ModuleList([nn.Linear(d, 2 * d) for _ in range(n)])
        for c in self.c:
            nn.init.zeros_(c.weight)
            nn.init.zeros_(c.bias)

    def forward(self, x, c, causal):
        B, L, N, d = x.shape
        m = torch.triu(torch.full((L, L), float("-inf"), device=x.device), 1) if causal else None
        for s, t, k in zip(self.s, self.t, self.c):
            a, b = k(c)[:, :, None].chunk(2, -1)
            x = s((x * (1 + a) + b).flatten(0, 1)).view(B, L, N, d)
            x = t(x.transpose(1, 2).flatten(0, 1), src_mask=None if m is None else m.to(x.dtype)).view(B, N, L, d).transpose(1, 2)
        return x


def warp(o, flow):
    """sample o [B c 64 64] (x, y order) at cell + flow (cells) [B 2 64 64]"""
    g = torch.arange(64, device=o.device).float()
    x, y = torch.meshgrid(g, g, indexing="ij")
    sx, sy = (x + flow[:, 0] + 0.5) / 32 - 1, (y + flow[:, 1] + 0.5) / 32 - 1
    return F.grid_sample(o.float(), torch.stack([sy, sx], -1), align_corners=False)


def ego_flow(e):
    """backward flow (cells) of static cells for the total ego motion e [B 2] = forward distance, yaw"""
    g = (torch.arange(64, device=e.device) + 0.5) * 0.8
    x, y = torch.meshgrid(g, g - 25.6, indexing="ij")
    c, s = e[:, 1].cos()[:, None, None], e[:, 1].sin()[:, None, None]
    d = e[:, 0][:, None, None]                                                                         # new frame -> old frame
    return torch.stack([(c * x - s * y + d * (e[:, 1] / 2).cos()[:, None, None] - x) / 0.8,
                        (s * x + c * y + d * (e[:, 1] / 2).sin()[:, None, None] - y) / 0.8], 1)


class OccNet(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m, d = m, 256
        self.eg = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        if m in ("occworld", "dome"):
            c = 64 if m == "occworld" else 8
            self.ae = AE(c, m == "occworld")
            self.i, self.pos, self.tp = nn.Linear(c, d), nn.Parameter(torch.randn(1, 1, 256, d) * 0.02), nn.Parameter(torch.randn(1, 2 * T, 1, d) * 0.02)
            self.fut = nn.Parameter(torch.zeros(1, T, 256, d))
            self.net = ST(d, 6)
            self.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512 if m == "occworld" else c))
            self.te = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
            self.register_buffer("std", torch.ones(()))
        elif m == "dfit_occworld":
            self.e = nn.Sequential(c2(8 * T + 2 + 8, 96), c2(96, 128, 2), c2(128, 192, 2), c2(192, 192), c2(192, 192))
            self.d = nn.Sequential(c2(192, 128), nn.Upsample(scale_factor=2), c2(128, 96), nn.Upsample(scale_factor=2), c2(96, 96))
            self.fl, self.mv, self.rs = nn.Conv2d(96, 2, 1), nn.Conv2d(96, 8, 1), nn.Conv2d(96, 8, 1)
            nn.init.zeros_(self.fl.weight)
            nn.init.zeros_(self.fl.bias)
        else:
            k = 64
            self.v = nn.Sequential(nn.Conv3d(1, 32, 3, 1, 1), nn.SiLU(), nn.Conv3d(32, k, 3, (2, 2, 1), 1), nn.SiLU())
            self.pl = nn.ModuleList([c2(k, d, 2), c2(k, d, 1), c2(k, d, 1)])                             # xy 16x16, xz 32x8, yz 32x8
            self.red = nn.ModuleList([nn.Identity(), nn.AvgPool2d((4, 2)), nn.AvgPool2d((4, 2))])           # -> 256 + 32 + 32 tokens
            self.pos, self.tp = nn.Parameter(torch.randn(1, 1, 320, d) * 0.02), nn.Parameter(torch.randn(1, 2 * T, 1, d) * 0.02)
            self.net, self.dl = ST(d, 5), nn.Linear(d, d)
            nn.init.zeros_(self.dl.weight)
            self.up = nn.ModuleList([nn.Conv2d(d, k, 1) for _ in range(3)])
            self.dec = nn.Sequential(c2(k * 8 + 8, 128), c2(128, 128), nn.Conv2d(128, 8, 1))

    def cond(self, e):
        """e [B 2T 2] ego motion per step -> [B 2T d]"""
        s = torch.tensor([5.0, 0.2], device=e.device)
        return self.eg(torch.cat([e / s, e.cumsum(1) / s / 4], -1))

    # ------------------------------------------------ one training step / one prediction; x [B 2T 8 64 64]
    def past_fut(self, z, e, fut):
        B = len(z)
        h = torch.cat([self.i(z.flatten(3).transpose(2, 3)), fut], 1) + self.pos + self.tp
        return self.net(h, self.cond(e), self.m == "occworld")[:, T:]

    def train_loss(self, x, e):
        y, B = x[:, T:], len(x)
        if self.m == "occworld":
            with torch.no_grad():
                z, _, k = self.ae.quant(self.ae.e(x.flatten(0, 1)))
            z, k = z.view(B, 2 * T, -1, 16, 16), k.view(B, 2 * T, 256)
            o = self.o(self.past_fut(z[:, :T], e, self.fut.expand(B, -1, -1, -1))).float()
            return F.cross_entropy(o.flatten(0, 2), k[:, T:].flatten())
        if self.m == "dome":
            with torch.no_grad():
                z = (self.ae.e(x.flatten(0, 1)).float() / self.std).view(B, 2 * T, -1, 16, 16)
            t = torch.sigmoid(torch.randn(B, device=x.device))                                              # flow matching, v-prediction
            n = torch.randn_like(z[:, T:])
            a = t[:, None, None, None, None]
            return F.mse_loss(self.vel(z[:, :T], (1 - a) * n + a * z[:, T:], t, e), z[:, T:] - n)
        return occ_loss(self.predict(x[:, :T], e), y)

    def vel(self, z, xt, t, e):
        f = torch.exp(torch.linspace(0, 6, 32, device=xt.device))
        te = self.te(torch.cat([(t[:, None] * f).sin(), (t[:, None] * f).cos()], 1))[:, None, None]
        h = self.past_fut(z, e, self.i(xt.flatten(3).transpose(2, 3)) + self.fut + te)
        return self.o(h).float().transpose(2, 3).reshape(xt.shape)

    def predict(self, x, e):
        """logits [B T 8 64 64]"""
        B = len(x)
        if self.m == "occworld":
            z = self.ae.quant(self.ae.e(x.flatten(0, 1)))[0].view(B, T, -1, 16, 16)
            p = self.o(self.past_fut(z, e, self.fut.expand(B, -1, -1, -1))).float().softmax(-1)
            z = (p @ self.ae.cb).flatten(0, 1).transpose(1, 2).reshape(B * T, -1, 16, 16)                    # expected code vector
            return self.ae.d(z).float().view(B, T, 8, 64, 64)
        if self.m == "dome":
            z = (self.ae.e(x.flatten(0, 1)).float() / self.std).view(B, T, -1, 16, 16)
            xt = torch.randn(z.shape, device=x.device, generator=torch.Generator(x.device).manual_seed(777))
            for i in range(20):
                xt = xt + self.vel(z, xt, torch.full((B,), i / 20, device=x.device), e) / 20
            return self.ae.d((xt * self.std).flatten(0, 1)).float().view(B, T, 8, 64, 64)
        if self.m == "dfit_occworld":
            out, last = [], x[:, -1]
            eg = e[:, T:].cumsum(1)
            hist = [warp(x[:, i], ego_flow(e[:, i + 1:T].sum(1)) if i < T - 1 else torch.zeros(B, 2, 64, 64, device=x.device))
                    for i in range(T)]                                                                    # past scans aligned to the present
            for i in range(T):
                st = ego_flow(eg[:, i])
                w = warp(last, st)
                h = self.d(self.e(torch.cat([*hist, w, st / 10], 1)))
                mv = torch.sigmoid(self.mv(h).float())
                fl = warp(last, st + self.fl(h).float() * 4)
                p = (1 - mv) * w + mv * fl
                out.append(torch.logit(p.clamp(0.02, 0.98)) + self.rs(h).float())
            return torch.stack(out, 1)
        v = self.v(x.flatten(0, 1).permute(0, 2, 3, 1)[:, None])                                           # [BT k 32 32 8]
        pl = [v.amax(4), v.amax(3), v.amax(2)]
        tk = torch.cat([r(p(q)).flatten(2).transpose(1, 2) for p, q, r in zip(self.pl, pl, self.red)], 1).view(B, T, 320, -1)
        out, cur, c = [], tk, self.cond(e)
        for i in range(T):                                                                               # autoregressive triplane change
            h = self.net(cur + self.pos + self.tp[:, :cur.shape[1]], c[:, 1:cur.shape[1] + 1], False)[:, -1:]
            cur = torch.cat([cur, cur[:, -1:] + self.dl(h)], 1)
            t = cur[:, -1].transpose(1, 2)
            xy = F.interpolate(self.up[0](t[..., :256].reshape(B, -1, 16, 16)), size=(64, 64), mode="bilinear", align_corners=False)
            xz = F.interpolate(self.up[1](t[..., 256:288].reshape(B, -1, 8, 4)), size=(64, 8), mode="bilinear", align_corners=False)
            yz = F.interpolate(self.up[2](t[..., 288:].reshape(B, -1, 8, 4)), size=(64, 8), mode="bilinear", align_corners=False)
            f = xy[..., None] + xz[:, :, :, None] + yz[:, :, None]
            w = warp(x[:, -1], ego_flow(e[:, T:T + i + 1].sum(1)))
            out.append((self.dec(torch.cat([f.permute(0, 1, 4, 2, 3).flatten(1, 2), w], 1)).float()))
        return torch.stack(out, 1)


class RangeNet(nn.Module):
    """SPFNet / S2Net on 32 x 256 range images: [B T 2 32 256] -> range (0..1) and mask logits"""
    def __init__(self, m):
        super().__init__()
        self.m = m
        ch = (32, 64, 96, 128)
        self.e = nn.ModuleList([c2(a, b, s) for a, b, s in zip((2,) + ch, ch, (1, 2, 2, 2))])
        d = 512
        self.f, self.g = nn.Linear(128 * 4 * 32, d), nn.Linear(d, 128 * 4 * 32)
        sk = m == "s2net"
        self.d = nn.ModuleList([c2(ch[i + 1] + (ch[i] if sk else 0), ch[i]) for i in range(3)])
        self.o = nn.Conv2d(ch[0], 2, 3, 1, 1)
        self.l = nn.LSTM(d, d, 2, batch_first=True)
        if sk:
            self.pr, self.po, self.zi = nn.Linear(d, 64), nn.Linear(2 * d, 64), nn.Linear(32, d)

    def enc(self, x):
        hs = []
        for e in self.e:
            x = e(x)
            hs.append(x)
        return self.f(x.flatten(1)), hs

    def forward(self, x, y=None):
        B = len(x)
        h, hs = self.enc(x.flatten(0, 1))
        h = h.view(B, T, -1)
        sk = [k.view(B, T, *k.shape[1:])[:, -1] for k in hs]
        o, st = self.l(h)
        inp, out, kl = o[:, -1:], [], 0.0
        fy = self.enc(y.flatten(0, 1))[0].view(B, T, -1) if y is not None and self.m == "s2net" else None
        for i in range(T):
            o, st = self.l(inp, st)
            if self.m == "s2net":
                mu, lv = self.pr(o[:, 0]).float().chunk(2, -1)
                z = mu
                if fy is not None:
                    mq, lq = self.po(torch.cat([o[:, 0], fy[:, i]], -1)).float().chunk(2, -1)
                    lv, lq = lv.clamp(-6, 4), lq.clamp(-6, 4)
                    z = mq + (lq / 2).exp() * torch.randn_like(mq)
                    kl = kl + 0.5 * (lv - lq + (lq.exp() + (mq - mu) ** 2) / lv.exp() - 1).sum(-1).mean() / T
                o = o + self.zi(z)[:, None]
            inp = o
            q = self.g(o[:, 0]).view(B, 128, 4, 32)
            for k in (2, 1, 0):
                q = F.interpolate(q, scale_factor=2, mode="nearest")
                q = self.d[k](torch.cat([q, sk[k]], 1) if self.m == "s2net" else q)
            r = self.o(q).float()
            out.append(torch.stack([torch.sigmoid(r[:, 0]), r[:, 1]], 1))
        return torch.stack(out, 1), kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-min", type=float, default=240)
    a = ap.parse_args()
    run, m = make_run(f"seq4_{a.model}", "P4_SEQ", "S-train", a.max_min), a.model

    def go():
        s = seed()
        rng, dev = np.random.default_rng(s), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, z, occ = dev.type == "cuda", np.load(DATA / "p4_seq.npz"), m in OCC
        sq, ego = z["seq"], torch.from_numpy(z["ego"]).to(dev)
        st = np.array([i for i in range(len(sq) - 2 * T + 1) if sq[i] == sq[i + 2 * T - 1]])
        tr, va = st[sq[st] < 16], st[sq[st] >= 16]
        if not len(tr) or not len(va):
            raise RuntimeError("no windows in the train or val sequences")
        D = torch.from_numpy(z["occ"] if occ else z["rng"]).to(dev)
        bit = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=dev)

        def get(i):
            i = torch.from_numpy(i).to(dev)[:, None] + torch.arange(2 * T, device=dev)
            x = D[i]
            if occ:
                x = ((x[..., None] & bit) > 0).float().view(len(i), 2 * T, 64, 64, 8).permute(0, 1, 4, 2, 3)
            else:
                x = torch.stack([x.float() / 252, (x > 0).float()], 2)
            return x, ego[i]
        ae_steps = a.steps // 3 if m in AE_FIRST else 0
        net = (OccNet if occ else RangeNet)(m).to(dev)

        def train(params, loss_fn, n, lr, key, base):
            opt = torch.optim.AdamW(params, lr, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=n + 1, pct_start=0.05)
            for step in range(n):
                x, e = get(rng.choice(tr, a.bs))
                if rng.random() < 0.5:                                                                   # mirror left / right
                    x, e = x.flip(-1), e * torch.tensor([1.0, -1.0], device=dev)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    loss = loss_fn(x, e)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1)
                opt.step()
                sch.step()
                if step % 25 == 0:
                    run.log(base + step, **{key: loss.item()})
                if run.out_of_time():
                    break
        if ae_steps:
            def rec(x, e):
                x = x[:, ::4].flatten(0, 1)
                h = net.ae.e(x)
                q, c = net.ae.quant(h)[:2] if net.ae.vq else (h, 1e-3 * (h ** 2).mean())
                return occ_loss(net.ae.d(q), x) + 0.25 * c
            train(list(net.ae.parameters()), getattr(net, "rec", rec), ae_steps, 1e-3, "loss_ae", 0)
            net.ae.eval().requires_grad_(False)
            with torch.no_grad():
                if hasattr(net, "after"):
                    net.after(get(tr[:: max(1, len(tr) // 32)][:32])[0])
                else:
                    net.std.fill_(net.ae.e(get(tr[:: max(1, len(tr) // 32)][:32])[0].flatten(0, 1)).float().std().item())

        def range_loss(x, e):
            o, kl = net(x[:, :T], x[:, T:])
            y = x[:, T:]
            k = y[:, :, 1]
            return ((o[:, :, 0] - y[:, :, 0]).abs() * k).sum() / k.sum() * 10 + F.binary_cross_entropy_with_logits(o[:, :, 1], k) + 1e-3 * kl
        train([p for p in net.parameters() if p.requires_grad], net.train_loss if occ else range_loss, a.steps - ae_steps, 3e-4 if ae_steps else 5e-4,
              "loss", ae_steps)
        net.eval()

        def test(fn, ths=(0.5,)):
            """per step metric; occupancy: threshold chosen on the first half of the val windows, IoU on the second half"""
            A, U = torch.zeros(2, len(ths), T, device=dev), torch.zeros(2, len(ths), T, device=dev)
            with torch.no_grad():
                for h, w in [(h, w) for h, u in enumerate(np.array_split(va, 2)) for w in np.array_split(u, max(1, len(u) // 16))]:
                    x, e = get(w)
                    p, y = fn(x[:, :T], e), x[:, T:]
                    if occ:
                        for n, t in enumerate(ths):
                            k = p > t
                            A[h, n] += (k & (y > 0)).float().sum((0, 2, 3, 4))
                            U[h, n] += (k | (y > 0)).float().sum((0, 2, 3, 4))
                    else:
                        k = y[:, :, 1]
                        A[h, 0] += ((p - y[:, :, 0]).abs() * 63 * k).sum((0, 2, 3))
                        U[h, 0] += k.sum((0, 2, 3))
            r = A / U.clamp_min(1)
            return r[1, r[0].mean(1).argmax()] if occ else A.sum(0)[0] / U.sum(0)[0]

        def fill(x):                                                                                    # last range image, missing pixels = mean range of the row
            r, k = x[:, -1, 0], x[:, -1, 1]
            mu = (r * k).sum(2, keepdim=True) / k.sum(2, keepdim=True).clamp_min(1)
            return torch.where(k > 0, r, mu.expand_as(r))[:, None].expand(-1, T, -1, -1)

        def model(x, e):
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                return torch.sigmoid(net.predict(x, e)) if occ else net(x)[0][:, :, 0]
        v = test(model, tuple(np.linspace(0.1, 0.9, 17)))
        r = test((lambda x, e: x[:, -1:].expand(-1, T, -1, -1, -1)) if occ else (lambda x, e: fill(x)))
        ex = ""
        if occ:
            w = test(lambda x, e: torch.stack([warp(x[:, -1], ego_flow(e[:, T:T + i + 1].sum(1))) for i in range(T)], 1))
            ex = f"; last scan moved with the ego motion {w.mean().item():.4f} (information)"
        val, ref = v.mean().item(), r.mean().item()
        conv = loss_decreased(run)
        ok = conv and (val > ref if occ else val < ref)
        return finish(run, "pass" if ok else "fail", "converged, better than repeating the last scan" if ok else
                      ("no loss decrease" if not conv else "not better than repeating the last scan"),
                      "val IoU of occupied cells, 0.5-2 s ahead" if occ else "val range error in m, 0.5-2 s ahead (lower is better)", round(val, 4),
                      round(ref, 4), f"{NOTES[m]}; per step {[round(t, 3) for t in v.tolist()]}, reference {[round(t, 3) for t in r.tolist()]}{ex}; "
                      f"{len(tr)} train / {len(va)} val windows, {a.steps} steps, batch {a.bs}{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()
