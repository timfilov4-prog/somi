
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class Cfg:
    vocab: int = 16000
    ctx: int = 512
    d: int = 512
    layers: int = 15
    heads: int = 8
    ff: int = 1344


class RMS(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        n = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * n).to(x.dtype) * self.w


def rope_cache(ctx, hd):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
    f = torch.outer(torch.arange(ctx).float(), inv)
    return f.cos(), f.sin()


def rope(x, cos, sin):
    T = x.size(2)
    x1, x2 = x[..., ::2].float(), x[..., 1::2].float()
    c, s = cos[:T], sin[:T]
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
    return out.to(x.dtype)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c.heads
        self.n1, self.n2 = RMS(c.d), RMS(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)
        self.w1 = nn.Linear(c.d, c.ff, bias=False)
        self.w3 = nn.Linear(c.d, c.ff, bias=False)
        self.w2 = nn.Linear(c.ff, c.d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm = RMS(c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        self.head.weight = self.emb.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("o.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.layers))
        cos, sin = rope_cache(c.ctx, c.d // c.heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


@torch.no_grad()
def generate(model, ids, stop_ids, max_new=120, temp=0.8, top_k=40, rep=1.15):
    model.eval()
    dev = next(model.parameters()).device
    x = torch.tensor([ids], device=dev)
    out = []
    for _ in range(max_new):
        logits, _ = model(x[:, -model.c.ctx:])
        l = logits[0, -1].float()
        if out:
            idx = torch.tensor(sorted(set(out[-64:])), device=dev)
            v = l[idx]
            l[idx] = torch.where(v > 0, v / rep, v * rep)
        l = l / max(temp, 1e-5)
        if top_k:
            kv, _ = torch.topk(l, top_k)
            l[l < kv[-1]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(l, -1), 1).item()
        if nxt in stop_ids:
            break
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=dev)], 1)
    return out
