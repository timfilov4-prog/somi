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


def rope(x, cos, sin, offset=0):
    # offset — абсолютная позиция первого токена в x (0 при полном
    # проходе по промпту, растущее число при пошаговой генерации с кэшем)
    T = x.size(2)
    x1, x2 = x[..., ::2].float(), x[..., 1::2].float()
    c, s = cos[offset:offset + T], sin[offset:offset + T]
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

    def forward(self, x, cos, sin, offset=0, past_kv=None):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        q = rope(q, cos, sin, offset)
        k = rope(k, cos, sin, offset)

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_kv = (k, v)

        # causal-маска нужна только когда считаем сразу несколько новых
        # токенов без кэша (полный проход по промпту). При пошаговой
        # генерации (T==1, past_kv есть) она не нужна — единственный
        # новый токен и так видит только прошлые ключи.
        causal = past_kv is None
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal)

        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h)), new_kv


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

    def forward(self, idx, targets=None, past_kv=None, offset=0, use_cache=False):
        x = self.emb(idx)
        new_kvs = [] if use_cache else None
        for i, b in enumerate(self.blocks):
            pk = past_kv[i] if past_kv is not None else None
            x, kv = b(x, self.cos, self.sin, offset=offset, past_kv=pk)
            if use_cache:
                new_kvs.append(kv)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        if use_cache:
            return logits, loss, new_kvs
        return logits, loss


@torch.no_grad()
def generate(model, ids, stop_ids, max_new=120, temp=0.8, top_k=40, rep=1.15):
    model.eval()
    dev = next(model.parameters()).device
    x = torch.tensor([ids], device=dev)
    out = []

    # один полный проход по промпту — строим kv-кэш один раз
    prompt = x[:, -model.c.ctx:]
    logits, _, kvs = model(prompt, use_cache=True, offset=0)
    pos = prompt.size(1)
    l = logits[0, -1].float()

    for _ in range(max_new):
        if out:
            idx = torch.tensor(sorted(set(out[-64:])), device=dev)
            v = l[idx]
            l[idx] = torch.where(v > 0, v / rep, v * rep)
        lt = l / max(temp, 1e-5)
        if top_k:
            tk, _ = torch.topk(lt, top_k)
            lt = torch.where(lt < tk[-1], torch.full_like(lt, -float("inf")), lt)
        nxt = torch.multinomial(torch.softmax(lt, -1), 1).item()
        if nxt in stop_ids:
            break
        out.append(nxt)

        # дальше — только новый токен, старые ключи/значения уже в кэше
        nxt_tok = torch.tensor([[nxt]], device=dev)
        logits, _, kvs = model(nxt_tok, use_cache=True, past_kv=kvs, offset=pos)
        pos += 1
        l = logits[0, -1].float()

    return out
