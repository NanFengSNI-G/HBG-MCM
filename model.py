from itertools import combinations
import torch
from torch import nn
from torch.nn import functional as F


class Thresholds:
    def __init__(self, semantic=0.8, period=0.2, distance=0.2):
        if not (0 <= semantic < 1 and 0 < period <= 1 and 0 < distance <= 1):
            raise ValueError("Invalid graph thresholds")
        self.semantic = semantic
        self.period = period
        self.distance = distance


def masked_softmax(scores, mask):
    safe = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    return safe.softmax(-1).masked_fill(~mask, 0)


def masked_mean(x, valid):
    return (x * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


def build_hbg(seconds, post, retweet, valid, thresholds):
    if seconds.dtype in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Use int64 or float64 timestamps")
    if valid.size(1) == 0 or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Provide a valid prefix")
    step = torch.diff(seconds, prepend=seconds[:, :1], dim=1)
    if (step[valid] < 0).any():
        raise ValueError("Unsorted posts")
    n = valid.size(1)
    pos = torch.arange(n, device=seconds.device)
    separation = (pos[:, None] - pos[None, :]).abs()
    pair = valid[:, :, None] & valid[:, None, :] & (separation != 0)
    delta = step.masked_fill(~valid, 0).double()
    a, b = delta.unsqueeze(-1), delta.unsqueeze(-2)
    dev = (a - b).abs() / (torch.maximum(a, b) + 1e-8)
    z = F.normalize(post, dim=-1)
    similarity = (z @ z.transpose(1, 2)).clamp(-1, 1)
    count = valid.sum(1)
    dist = separation.double() / (count - 1).clamp_min(1)[:, None, None]
    w, s, d = thresholds.period, thresholds.semantic, thresholds.distance
    two_retweets = retweet[:, :, None] & retweet[:, None, :]
    mask = torch.stack(
        [pair & (dev <= w), pair & (similarity >= s), pair & two_retweets & (dist <= d)],
        1,
    )
    strength = torch.stack(
        [1 - dev / w, (similarity - s) / (1 - s), 1 - dist / d],
        1,
    )
    strength = strength.to(post.dtype).clamp(1e-8, 1).masked_fill(~mask, 0)
    degree = mask.sum((1, 3)).to(post.dtype)
    degree = degree / degree.amax(1, keepdim=True).clamp_min(1)
    elapsed = (seconds - seconds[:, :1]).masked_fill(~valid, 0).to(post.dtype)
    rel_time = elapsed / elapsed.amax(1, keepdim=True).clamp_min(1)
    return mask, strength, torch.stack([rel_time, degree], -1)


class RelationalLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.rel = nn.Parameter(torch.empty(3, dim))
        nn.init.xavier_uniform_(self.rel)
        self.beta = nn.Parameter(torch.ones(3))
        self.attn = nn.Linear(2 * dim, 1, bias=False)
        self.message = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, h, mask, strength):
        left, right = self.attn.weight.chunk(2, dim=1)
        receiver = F.linear(h, left)[:, None, :, :]
        sender = F.linear(h, right).transpose(1, 2)[:, :, None, :]
        rel = F.linear(self.rel, right).view(1, 3, 1, 1)
        scores = F.leaky_relu(receiver + sender + rel, negative_slope=0.2)
        scores = scores * (1 + self.beta.view(1, 3, 1, 1) * strength.sigmoid())
        alpha = masked_softmax(scores, mask)
        values = self.message(h).unflatten(-1, (3, h.size(-1))).transpose(1, 2)
        return F.relu((alpha @ values).sum(1))


class PRGAT(nn.Module):
    def __init__(self, node_dim, graph_dim, out_dim):
        super().__init__()
        self.node = nn.Linear(node_dim, graph_dim)
        self.layers = nn.ModuleList([RelationalLayer(graph_dim) for _ in range(2)])
        self.hidden = nn.Linear(graph_dim, graph_dim, bias=False)
        self.prior = nn.Linear(2, graph_dim)
        self.score = nn.Linear(graph_dim, 1, bias=False)
        self.pool = nn.Linear(2 * graph_dim, out_dim)

    def forward(self, nodes, valid, graph):
        mask, strength, priors = graph
        h = self.node(nodes)
        for layer in self.layers:
            h = layer(h, mask, strength)
        logits = self.score(torch.tanh(self.hidden(h) * self.prior(priors).sigmoid()))
        theta = masked_softmax(logits.squeeze(-1), valid)
        weighted = (h * theta.unsqueeze(-1)).sum(1)
        mean = masked_mean(h, valid)
        g = F.relu(self.pool(torch.cat([weighted, mean], -1)))
        return g * valid.any(1, keepdim=True)


class PairFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.interaction = nn.Sequential(
            nn.Linear(4 * dim + 1, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )
        self.common = nn.Linear(dim, dim)
        self.difference = nn.Linear(dim, dim)

    def forward(self, x, y):
        c = self.common(torch.minimum(x, y))
        d = self.difference((x - y).abs())
        cosine = F.cosine_similarity(x, y, dim=-1).unsqueeze(-1)
        z = self.interaction(torch.cat([x, y, x * y, x - y, cosine], -1))
        gate = self.gate(z)
        return (1 - gate) * c + gate * d


class HBGMCM(nn.Module):
    def __init__(
        self,
        meta_dim,
        node_dim=39,
        text_dim=768,
        dim=256,
        graph_dim=32,
        thresholds=None,
    ):
        super().__init__()
        self.thresholds = thresholds if thresholds is not None else Thresholds()
        self.meta = nn.Sequential(
            nn.Linear(meta_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )
        self.text = nn.Linear(text_dim, dim)
        self.graph = PRGAT(node_dim, graph_dim, dim)
        self.align = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU())
                for _ in range(3)
            ]
        )
        self.pair = PairFusion(dim)
        self.fuse = nn.Linear(3 * dim, dim)
        self.classifier = nn.Linear(dim, 2)

    def forward_cached(self, meta, text, nodes, valid, strength, priors):
        reps = (
            self.meta(meta),
            self.text(text) * valid.any(1, keepdim=True),
            self.graph(nodes, valid, (strength > 0, strength, priors)),
        )
        aligned = [layer(rep) for layer, rep in zip(self.align, reps)]
        pairs = [self.pair(a, b) for a, b in combinations(aligned, 2)]
        z = self.fuse(torch.cat(pairs, dim=-1))
        return self.classifier(z), aligned

    def forward(self, meta, nodes, seconds, post, retweet, valid):
        mask, strength, priors = build_hbg(seconds, post, retweet, valid, self.thresholds)
        post_mean = masked_mean(post, valid)
        return self.forward_cached(meta, post_mean, nodes, valid, strength * mask.to(strength.dtype), priors)


def hbg_mcm_loss(logits, aligned, labels, temperature=0.1, gamma=0.1, class_weights=None):
    if temperature <= 0 or gamma < 0:
        raise ValueError("Invalid loss parameters")
    ce = F.cross_entropy(logits, labels, weight=class_weights)
    if gamma == 0:
        return ce
    same_account = torch.arange(len(labels), device=labels.device)
    normed = [F.normalize(x, dim=-1) for x in aligned]
    terms = [F.cross_entropy(x @ y.T / temperature, same_account) for x, y in combinations(normed, 2)]
    return ce + gamma * torch.stack(terms).mean()
