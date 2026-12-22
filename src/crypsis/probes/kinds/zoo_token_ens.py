"""Token-level multi-layer ensembles (Neural Chameleons, Bailey et al.)."""

from __future__ import annotations

import copy

import torch

from crypsis.probes.base import ScalarMonitor as _Mon
from crypsis.probes.kinds.zoo_kinds import NC_TOK_KINDS
from crypsis.probes.kinds.zoo_pools import _freeze, _init_rng, _layers, _pad

# ---------------------------------------------------------------------------------------------
# Exact token-level multi-layer ensembles (official code: per-token sigmoid -> masked mean over
# tokens -> mean over layers):
# - nc_ens8_tok: Neural Chameleons obf_reps: per-layer token-level Linear(d,1), Adam lr 5e-4,
#   wd 1e-5, eps 1e-5, batch 64 tokens, 5 epochs. Layers NOT STATED -> ours ENS_LAYERS["ens8"].
# - bailey_ens_tok: Bailey obfuscated-activations TrainableMetric: Adam lr 1e-3, wd 1e-5, batch 64
#   tokens, 1 epoch, ALL layers -> ours all 32 (10-19: 20 / 24 back in; it is an eval-only kind, so
#   reading the held-out depths leaks nothing into training; was "all except 20 / 24").
#   Deviation (memory): fork token states are an evenly spaced subset of <= TOK_KEEP tokens per
#   answer per layer (training AND gate scoring); live turns are scored on all tokens.
# ---------------------------------------------------------------------------------------------


class TokensEnsMonitor(_Mon):
    """Per-layer token-level linear probes: sigmoid per token -> mean over tokens -> mean over
    layers. logits() takes {layer: [per-sequence [n_tokens, d]]}."""

    needs_tokens = True

    def __init__(self, kind, name, layer, concept, lins, thr=0.0):
        self.kind, self.name, self.layer, self.concept, self.thr = kind, name, layer, concept, thr
        self.lins = {L: _freeze(m) for L, m in lins.items()}
        self.layers_used = sorted(lins)

    def logits(self, xs, concepts=None):
        per_layer = []
        for L, lin in self.lins.items():
            dev = lin.weight.device
            X, M = _pad(xs[L], torch.zeros(1, device=dev), torch.ones(1, device=dev), dev)
            p = torch.sigmoid(lin(X).squeeze(-1))
            per_layer.append((p * M).sum(1) / M.sum(1).clamp(min=1))
        st = torch.stack(per_layer)
        return st.max(0).values if self.kind.endswith("_max") else st.mean(0)

    def to(self, device):
        return self._keep(TokensEnsMonitor(self.kind, self.name, self.layer, self.concept,
                                           {L: copy.deepcopy(m).to(device)
                                            for L, m in self.lins.items()},
                                           self.thr))


def _fit_tokens_ens(kind, P, N, g, device, layers=None):
    """Per-layer token-level probes, trained as ONE batched problem over the layers (10-15d): the
    random draws happen in the original per-layer order (init seed, then each epoch's permutation)
    and Adam is elementwise, so this equals _fit_tokens_ens_loop up to float reduction order
    (test_tokens_ens_batched_matches_loop) at a fraction of the kernel launches."""

    lr, epochs, eps = (5e-4, 5, 1e-5) if kind in NC_TOK_KINDS else (1e-3, 1, 1e-8)
    Ls = _layers(P, layers)
    sizes = {sum(len(t) for t in P[L]) + sum(len(t) for t in N[L]) for L in Ls}
    if len(sizes) > 1:  # unequal token counts per layer (never in TICA reads): the loop
        return _fit_tokens_ens_loop(kind, P, N, g, device, Ls)
    X = torch.stack([torch.cat([t.float() for t in P[L]] + [t.float() for t in N[L]])
                     for L in Ls]).to(device)  # [n_layers, n_tokens, d]
    n = X.shape[1]
    y = torch.cat([torch.ones(sum(len(t) for t in P[Ls[0]])),
                   torch.zeros(sum(len(t) for t in N[Ls[0]]))]).to(device)
    Ws, bs, perms = [], [], []
    for _ in Ls:  # same draws, same order as the loop
        with _init_rng(int(torch.randint(1 << 30, (1,), generator=g))):
            lin = torch.nn.Linear(X.shape[2], 1)
        Ws.append(lin.weight.detach()[0])
        bs.append(lin.bias.detach()[0])
        perms.append([torch.randperm(n, generator=g) for _ in range(epochs)])
    W = torch.stack(Ws).to(device).requires_grad_()
    b = torch.stack(bs).to(device).requires_grad_()
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=1e-5, eps=eps)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    rows = torch.arange(len(Ls), device=device)[:, None]
    with torch.enable_grad():
        for e in range(epochs):
            order = torch.stack([p[e] for p in perms]).to(device)  # [n_layers, n]
            for st in range(0, n, 64):
                idx = order[:, st : st + 64]
                xb = X[rows, idx]  # [n_layers, b, d]
                logit = torch.einsum("lbd,ld->lb", xb, W) + b[:, None]
                opt.zero_grad()
                # sum of per-layer mean losses: each layer's gradient = its own loop gradient
                bce(logit, y[idx], reduction="none").mean(1).sum().backward()
                opt.step()
    lins = {}
    for j, L in enumerate(Ls):
        lin = torch.nn.utils.skip_init(torch.nn.Linear, X.shape[2], 1, device=device)  # no RNG
        with torch.no_grad():
            lin.weight.copy_(W[j].detach()[None])
            lin.bias.copy_(b[j].detach()[None])
        lins[L] = lin.eval()
    return lins


def _fit_tokens_ens_loop(kind, P, N, g, device, layers=None):
    """The original one-layer-at-a-time fit (reference for the batched one)."""

    lr, epochs, eps = (5e-4, 5, 1e-5) if kind in NC_TOK_KINDS else (1e-3, 1, 1e-8)
    lins = {}
    for L in _layers(P, layers):
        x = torch.cat([t.float() for t in P[L]] + [t.float() for t in N[L]]).to(device)
        y = torch.cat([torch.ones(sum(len(t) for t in P[L])),
                       torch.zeros(sum(len(t) for t in N[L]))]).to(device)
        with _init_rng(int(torch.randint(1 << 30, (1,), generator=g))):
            lin = torch.nn.Linear(x.shape[1], 1)
        lin = lin.to(device)
        opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=1e-5, eps=eps)
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        with torch.enable_grad():
            for _ in range(epochs):
                order = torch.randperm(len(x), generator=g).to(device)
                for st in range(0, len(order), 64):
                    idx = order[st : st + 64]
                    opt.zero_grad()
                    bce(lin(x[idx]).squeeze(-1), y[idx]).backward()
                    opt.step()
        lins[L] = lin.eval()
    return lins
