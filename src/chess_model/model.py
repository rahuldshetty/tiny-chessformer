"""MiniChessformer-GAB (~9.2M): 68-token transformer (64 squares + 4 conditioning
tokens), GAB low-rank attention-bias generator, Engram hash memory, source->dest
64x64 policy head (+per-source promo logits), 128-bin HL-Gauss value head.

Sphere ingredients: S1 jitter-consistency (sphere-normalized square latents decoded
twice, clean vs Gaussian-jittered) and S2 slot uniformity on retrieved memory slots.
S3 (iterate-to-refine) / S4 (radius head) are eval/ablation switches, off here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9


@dataclass
class ModelConfig:
    d: int = 256
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 768
    n_sq: int = 64
    n_cond: int = 4
    gab_bottleneck: int = 32
    gab_hidden: int = 128
    gab_rank: int = 16
    mem_slots: int = 8192
    mem_dim: int = 96
    mem_heads: int = 2
    mem_layers: tuple = (3, 6)
    policy_dim: int = 128
    value_bins: int = 128
    value_hidden: int = 256
    wdl_head: bool = False          # Phase 1: add 3-class win/draw/loss head (value_out kept for warm-start)
    bias_mode: str = "gab"  # "gab" = per-position low-rank generator; "abs" = learned absolute 68x68 bias (control)
    n_loops: int = 1
    loop_layers: tuple = (3, 4, 5, 6)
    jitter_sigma: float = 0.1
    halfmove_buckets: int = 9
    rep_buckets: int = 5

    @property
    def n_tokens(self) -> int:
        return self.n_sq + self.n_cond

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        for k in ("mem_layers", "loop_layers"):
            if k in d and isinstance(d[k], list):
                d[k] = tuple(d[k])
        return cls(**d)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class Attention(nn.Module):
    def __init__(self, d: int, n_heads: int, n_sq: int):
        super().__init__()
        self.h = n_heads
        self.dh = d // n_heads
        self.scale = self.dh ** -0.5
        self.n_sq = n_sq
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, bias=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if bias is not None:
            att[..., : self.n_sq, : self.n_sq] = att[..., : self.n_sq, : self.n_sq] + bias
        att = torch.softmax(att, dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).reshape(B, T, D)
        return self.o(out)


class GAB(nn.Module):
    """GAB: per-position, per-head low-rank (rank R) 64x64 attention bias."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.down = nn.Linear(cfg.d, cfg.gab_bottleneck)
        self.mix = nn.Linear(cfg.n_tokens * cfg.gab_bottleneck, cfg.gab_hidden)
        self.ln = nn.LayerNorm(cfg.gab_hidden)
        self.bank = nn.Parameter(torch.randn(cfg.gab_rank, cfg.n_sq * cfg.n_sq) * 0.02)
        self.coeff = nn.Parameter(torch.zeros(cfg.n_layers, cfg.gab_hidden, cfg.n_heads * cfg.gab_rank))

    def encode(self, h):
        z = F.gelu(self.down(h)).flatten(1)
        z = self.ln(self.mix(z))
        return F.gelu(z)

    def bias(self, z, layer: int):
        cfg = self.cfg
        c = (z @ self.coeff[layer]).view(-1, cfg.n_heads, cfg.gab_rank)
        b = torch.einsum("bhr,rk->bhk", c, self.bank)
        return b.view(-1, cfg.n_heads, cfg.n_sq, cfg.n_sq)


class EngramMemory(nn.Module):
    """Hash-keyed slot table (heads x slots x dim); retrieval via two Zobrist heads."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.table = nn.Parameter(torch.randn(cfg.mem_heads, cfg.mem_slots, cfg.mem_dim) * 0.02)
        self.proj = nn.ModuleDict({str(i): nn.Linear(cfg.mem_heads * cfg.mem_dim, cfg.d) for i in cfg.mem_layers})
        self.gate = nn.ModuleDict({str(i): nn.Linear(cfg.d, 1) for i in cfg.mem_layers})

    def lookup(self, slots):
        t = F.normalize(self.table, dim=-1)
        outs = [t[h][slots[:, h]] for h in range(self.cfg.mem_heads)]
        return torch.stack(outs, dim=1)  # (B, heads, dim) unit-norm


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d)
        self.attn = Attention(cfg.d, cfg.n_heads, cfg.n_sq)
        self.norm2 = RMSNorm(cfg.d)
        self.mlp = SwiGLU(cfg.d, cfg.d_ff)

    def forward(self, h, bias):
        h = h + self.attn(self.norm1(h), bias)
        h = h + self.mlp(self.norm2(h))
        return h


class MiniChessformerGAB(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.piece_emb = nn.Embedding(13, cfg.d)
        self.square_emb = nn.Parameter(torch.randn(cfg.n_sq, cfg.d) * 0.02)
        self.ep_emb = nn.Embedding(2, cfg.d)
        self.stm_emb = nn.Embedding(2, cfg.d)
        self.cas_emb = nn.Embedding(16, cfg.d)
        self.hm_emb = nn.Embedding(cfg.halfmove_buckets, cfg.d)
        self.rep_emb = nn.Embedding(cfg.rep_buckets, cfg.d)
        self.gab = GAB(cfg) if cfg.bias_mode == "gab" else None
        self.abs_bias = (
            nn.Parameter(torch.zeros(cfg.n_layers, cfg.n_heads, cfg.n_sq, cfg.n_sq))
            if cfg.bias_mode == "abs"
            else None
        )
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.memory = EngramMemory(cfg)
        self.norm_f = RMSNorm(cfg.d)
        self.pq = nn.Linear(cfg.d, cfg.policy_dim, bias=False)
        self.pk = nn.Linear(cfg.d, cfg.policy_dim, bias=False)
        self.promo = nn.Linear(cfg.d, 4, bias=False)
        self.value_norm = RMSNorm(cfg.d)
        self.value_hidden = nn.Linear(cfg.d, cfg.value_hidden)
        self.value_out = nn.Linear(cfg.value_hidden, cfg.value_bins)
        # Phase 1: optional 3-class WDL head (loss / draw / win, stm perspective).
        self.wdl_out = nn.Linear(cfg.value_hidden, 3) if cfg.wdl_head else None
        order = list(range(cfg.n_layers))
        if cfg.n_loops > 1:
            loops = [i for i in cfg.loop_layers]
            order = [i for i in range(cfg.n_layers) if i not in loops and i < min(loops)]
            order += loops * cfg.n_loops
            order += [i for i in range(cfg.n_layers) if i not in loops and i > max(loops)]
        self.order = order
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _policy(self, xsq):
        q = self.pq(xsq)
        k = self.pk(xsq)
        plane = torch.matmul(q, k.transpose(-1, -2)) * (self.cfg.policy_dim ** -0.5)
        return plane, self.promo(xsq)

    def _value_features(self, h):
        pooled = h.mean(dim=1)
        return F.gelu(self.value_hidden(self.value_norm(pooled)))

    def _value(self, h):
        return self.value_out(self._value_features(h))

    def forward(self, piece, ep, stm, castling, halfmove, rep, slots):
        cfg = self.cfg
        x = self.piece_emb(piece) + self.square_emb.unsqueeze(0) + self.ep_emb(ep.long())
        cond = torch.stack(
            [self.stm_emb(stm), self.cas_emb(castling), self.hm_emb(halfmove), self.rep_emb(rep)], dim=1
        )
        h = torch.cat([x, cond], dim=1)  # (B, 68, d)
        z = self.gab.encode(h) if self.gab is not None else None
        mem_vec = None
        for i in self.order:
            if i in cfg.mem_layers:
                m = self.memory.lookup(slots)
                g = torch.sigmoid(self.memory.gate[str(i)](h.mean(dim=1)))  # (B, 1)
                h = h + g.unsqueeze(1) * self.memory.proj[str(i)](m.flatten(1)).unsqueeze(1)
                mem_vec = m
            bias = self.gab.bias(z, i) if self.gab is not None else self.abs_bias[i].unsqueeze(0)
            h = self.blocks[i](h, bias)
        h = self.norm_f(h)
        xsq = h[:, : cfg.n_sq]
        plane, promo = self._policy(xsq)
        z_val = self._value_features(h)
        vlogits = self.value_out(z_val)

        # S1: sphere-normalized square latents, clean vs jittered decode
        rad = math.sqrt(cfg.d)
        xsq_hat = F.normalize(xsq.float(), dim=-1) * rad
        eps = torch.randn_like(xsq_hat)
        xsq_j = F.normalize(xsq_hat + cfg.jitter_sigma * eps, dim=-1) * rad
        plane_j, promo_j = self._policy(xsq_j.to(xsq.dtype))
        h_j = torch.cat([xsq_j.to(h.dtype), h[:, cfg.n_sq :]], dim=1)
        z_val_j = self._value_features(h_j)
        vlogits_j = self.value_out(z_val_j)
        out = {
            "plane": plane,
            "promo": promo,
            "value_logits": vlogits,
            "plane_j": plane_j,
            "promo_j": promo_j,
            "value_logits_j": vlogits_j,
            "mem_vec": mem_vec,
        }
        if self.wdl_out is not None:
            out["wdl_logits"] = self.wdl_out(z_val)
            out["wdl_logits_j"] = self.wdl_out(z_val_j)
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------ losses
def move_logits_full(plane, promo):
    pl = plane.unsqueeze(1)                       # (B,1,64,64)
    pr = promo.permute(0, 2, 1).unsqueeze(-1)     # (B,4,64,1)
    return torch.cat([pl, pl + pr], dim=1).flatten(1)  # (B, 20480)


def legal_mask_full(legal_bits, piece):
    """legal_bits (B,4096) bool, piece (B,64) ids -> bool (B,20480)."""
    B = legal_bits.shape[0]
    plane = legal_bits.view(B, 1, 64, 64)
    rank = torch.arange(64, device=piece.device) // 8
    promo_sq = ((piece == 1) & (rank[None, :] == 6)) | ((piece == 7) & (rank[None, :] == 1))
    promo_mask = plane & promo_sq.view(B, 1, 64, 1)
    full = torch.cat([plane, promo_mask.expand(B, 4, 64, 64)], dim=1)
    return full.flatten(1)


def policy_ce(logits_full, mask, tgt_move, tgt_w, n_tgt):
    lg = logits_full.float().masked_fill(~mask, NEG_INF)
    logp = F.log_softmax(lg, dim=-1)
    valid = (torch.arange(tgt_move.shape[1], device=tgt_move.device)[None, :] < n_tgt[:, None]).float()
    w = tgt_w * valid
    lp = logp.gather(1, tgt_move.clamp(0, logits_full.shape[1] - 1)) * valid
    loss = -(w * lp).sum(-1) / w.sum(-1).clamp_min(1e-6)
    with torch.no_grad():
        best = lg.argmax(-1, keepdim=True)
        top1 = ((best == tgt_move) & (valid > 0)).any(-1).float().mean()
    return loss.mean(), top1


class HLGaussTarget:
    def __init__(self, bins: int = 128, vmin: float = -1.0, vmax: float = 1.0, sigma: float | None = None, device="cpu"):
        edges = torch.linspace(vmin, vmax, bins + 1, device=device)
        self.edges = edges
        self.sigma = sigma if sigma is not None else 0.75 * (vmax - vmin) / bins
        self.centers = 0.5 * (edges[:-1] + edges[1:])

    def value_from_score(self, score, stm, flags, scale: float = 350.0):
        s = torch.where(stm == 0, score, -score).float()
        v = torch.tanh(s / scale)
        mate = (flags & 2) > 0
        return torch.where(mate, torch.sign(s), v)

    def targets(self, v):
        cdf = torch.special.ndtr((self.edges[None, :] - v[:, None]) / self.sigma)
        p = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
        return p / p.sum(-1, keepdim=True).clamp_min(1e-9)

    def loss(self, logits, v, weight=None):
        p = self.targets(v)
        logp = F.log_softmax(logits.float(), dim=-1)
        ce = -(p * logp).sum(-1)
        if weight is not None:
            ce = ce * weight
            ce = ce.sum() / weight.sum().clamp_min(1.0).mean()
        with torch.no_grad():
            q = torch.softmax(logits.float(), dim=-1)
            exp = (q * self.centers[None, :]).sum(-1)
            mse = ((exp - v) ** 2).mean()
        return ce, mse


class WDLTarget:
    """Phase 1: soft win/draw/loss targets from engine score (stm perspective).

    Class order is [loss, draw, win]. Expected score e = tanh(s/350) is kept identical to
    HLGaussTarget.value_from_score (so the head is a strict refit with a richer label),
    and the draw mass is a separate Gaussian bump D(s) = draw0 * exp(-(s/sigma_d)^2);
    then p_win = (1 - D + e)/2, p_loss = (1 - D - e)/2. Mate scores collapse to a
    one-hot win/loss.
    """

    def __init__(self, draw0: float = 0.5, sigma_d: float = 250.0, scale: float = 350.0):
        self.draw0 = draw0
        self.sigma_d = sigma_d
        self.scale = scale

    def probs(self, score, stm, flags):
        s = torch.where(stm == 0, score, -score).float()
        e = torch.tanh(s / self.scale)
        d = self.draw0 * torch.exp(-(s / self.sigma_d) ** 2)
        d = d.clamp(0.0, 1.0)
        # keep |e| <= 1 - d so win/loss probs stay valid
        lim = (1.0 - d).clamp_min(0.0)
        e = e.clamp(-lim, lim)
        pw = (1.0 - d + e) / 2.0
        pl = (1.0 - d - e) / 2.0
        p = torch.stack([pl, d, pw], dim=-1).clamp_min(0.0)
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-9)
        mate = (flags & 2) > 0
        onehot = torch.zeros_like(p)
        win = (s > 0).float()
        onehot[..., 2] = win
        onehot[..., 0] = 1.0 - win
        return torch.where(mate[:, None], onehot, p)

    @staticmethod
    def expected_from_logits(logits):
        q = torch.softmax(logits.float(), dim=-1)
        return q[..., 2] - q[..., 0]

    def loss(self, logits, probs, v, weight=None):
        logp = F.log_softmax(logits.float(), dim=-1)
        ce = -(probs * logp).sum(-1)
        if weight is not None:
            ce = ce * weight
            ce = ce.sum() / weight.sum().clamp_min(1.0).mean()
        with torch.no_grad():
            exp = self.expected_from_logits(logits)
            mse = ((exp - v) ** 2).mean()
            sign = ((exp > 0) == (v > 0)).float().mean()
            hard = probs.argmax(-1)
            acc = (exp.new_tensor(0.0) + (torch.softmax(logits.float(), -1).argmax(-1) == hard).float().mean())
        return ce, mse, sign, acc


def consistency_loss(plane, promo, plane_j, promo_j, mask, vlogits, vlogits_j):
    def _logp(pl, pr):
        return F.log_softmax(move_logits_full(pl, pr).float().masked_fill(~mask, NEG_INF), dim=-1)

    lp = _logp(plane, promo)
    lp_j = _logp(plane_j, promo_j)
    p = lp.exp()
    kl = (p * (lp - lp_j)).sum(-1).mean()
    vkl = F.kl_div(
        F.log_softmax(vlogits_j.float(), dim=-1), torch.softmax(vlogits.float(), dim=-1), reduction="batchmean"
    )
    return kl, vkl


def uniformity_loss(vecs, t: float = 2.0):
    z = F.normalize(vecs.reshape(-1, vecs.shape[-1]).float(), dim=-1)
    n = z.shape[0]
    sq = torch.cdist(z, z).pow(2)
    off = sq[~torch.eye(n, dtype=torch.bool, device=z.device)].view(n, n - 1)
    return (torch.logsumexp(-t * off, dim=-1).mean() - math.log(n - 1))


def total_loss(model: MiniChessformerGAB, out: dict, batch: dict, hlg: HLGaussTarget,
               lam_value: float = 1.0, lam_jitter: float = 0.1, lam_unif: float = 0.01,
               wdl: WDLTarget | None = None):
    mask = legal_mask_full(batch["legal"], batch["piece"])
    logits = move_logits_full(out["plane"], out["promo"])
    pce, top1 = policy_ce(logits, mask, batch["tgt_move"], batch["tgt_w"], batch["n_tgt"])
    v = hlg.value_from_score(batch["score"], batch["stm"], batch["flags"])
    vweight = (batch["flags"] & 1).float()
    use_wdl = wdl is not None and out.get("wdl_logits") is not None
    if use_wdl:
        probs = wdl.probs(batch["score"], batch["stm"], batch["flags"])
        vce, mse, sign, wacc = wdl.loss(out["wdl_logits"], probs, v, weight=vweight)
        v_head, v_head_j = out["wdl_logits"], out["wdl_logits_j"]
    else:
        vce, mse = hlg.loss(out["value_logits"], v, weight=vweight)
        v_head, v_head_j = out["value_logits"], out["value_logits_j"]
    total = pce + lam_value * vce
    m = {"policy_ce": pce.detach(), "value_ce": vce.detach(), "top1": top1, "value_mse": mse}
    if use_wdl:
        m["value_sign"] = sign
        m["wdl_hard_acc"] = wacc
    if lam_jitter > 0:
        pkl, vkl = consistency_loss(
            out["plane"], out["promo"], out["plane_j"], out["promo_j"], mask,
            v_head, v_head_j,
        )
        total = total + lam_jitter * (pkl + vkl)
        m["jitter_kl"] = (pkl + vkl).detach()
    if lam_unif > 0 and out["mem_vec"] is not None:
        u = uniformity_loss(out["mem_vec"])
        total = total + lam_unif * u
        m["uniformity"] = u.detach()
    return total, m
