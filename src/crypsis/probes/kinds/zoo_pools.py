"""Zoo monitors over pooled rows and standardised token states: mean difference, max / rolling / attention pooling and
mean-pooled layer ensembles, with their fits (single, and stacked over the folds of the gate's cross-validation)."""

from __future__ import annotations

import contextlib

import torch

from crypsis.probes.base import ScalarMonitor as _Mon
from crypsis.probes.fit import lr_in_z, lr_in_z_many
from crypsis.probes.kinds.zoo_kinds import ATTN_HEADS, ROLL_WIN, STEPS, TOPK_FRAC


@contextlib.contextmanager
def _init_rng(seed: int):
    """Module inits drawn from torch's CPU RNG seeded with `seed` (the snapshot's
    torch.manual_seed(seed) before each constructor), the global RNG state restored afterwards so
    a fit never disturbs the caller's RNG. Modules are constructed on the CPU, then moved."""

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        yield


def _freeze(net):
    """A fitted probe net as a frozen monitor: eval mode, no parameter grads (gradients still flow
    to the activations it scores, for the hide losses)."""

    return net.eval().requires_grad_(False)


class MeanDiffMonitor(_Mon):
    kind = "meandiff"

    def __init__(self, name, layer, concept, w, thr=0.0):
        self.name, self.layer, self.concept, self.w, self.thr = name, layer, concept, w, thr

    def logits(self, x, concepts=None):
        return x.float().to(self.w.device) @ self.w

    def to(self, device):
        return self._keep(MeanDiffMonitor(self.name, self.layer, self.concept, self.w.to(device),
                                          self.thr))


def _pad(toks, mu, sd, device):
    T = max(len(t) for t in toks)
    X = torch.zeros(len(toks), T, toks[0].shape[1], device=device)
    M = torch.zeros(len(toks), T, dtype=torch.bool, device=device)
    for i, t in enumerate(toks):
        X[i, : len(t)] = (t.float().to(device) - mu) / sd
        M[i, : len(t)] = True
    return X, M


def _pool(kind, s, M, train: bool):
    """Sequence scores from token scores s [B, T] (masked by M)."""

    if kind == "maxpool":  # mean of the top-k token scores, k = TOPK_FRAC of each sequence
        k = torch.clamp((M.sum(1).float() * TOPK_FRAC).ceil().long(), min=1)
        srt = s.masked_fill(~M, float("-inf")).sort(1, descending=True).values
        srt = torch.where(torch.isfinite(srt), srt, torch.zeros_like(srt))
        return srt.cumsum(1).gather(1, (k - 1)[:, None])[:, 0] / k
    if kind == "rollmax":  # max over ROLL_WIN-token window means (whole sequence if shorter)
        w, T = ROLL_WIN, s.shape[1]
        sm = s.masked_fill(~M, 0.0)
        mean_all = sm.sum(1) / M.sum(1).clamp(min=1)
        if w > T:
            return mean_all
        cs = torch.nn.functional.pad(sm.cumsum(1), (1, 0))
        cm = torch.nn.functional.pad(M.float().cumsum(1), (1, 0))
        win = (cs[:, w:] - cs[:, :-w]) / w  # [B, T - w + 1]
        win = win.masked_fill((cm[:, w:] - cm[:, :-w]) < w, float("-inf"))  # inside the sequence
        agg = torch.logsumexp(win, 1) if train else win.max(1).values
        return torch.where(M.sum(1) < w, mean_all, agg)
    raise ValueError(kind)


class TokenPoolMonitor(_Mon):
    """maxpool (top-k mean) / rollmax over per-token linear scores."""

    needs_tokens = True

    def __init__(self, kind, name, layer, concept, mu, sd, w, b, thr=0.0):
        self.kind, self.name, self.layer, self.concept = kind, name, layer, concept
        self.mu, self.sd, self.w, self.b, self.thr = mu, sd, w, b, thr

    def logits(self, toks, concepts=None):
        X, M = _pad(toks, self.mu, self.sd, self.mu.device)
        return _pool(self.kind, X @ self.w + self.b, M, train=False)

    def to(self, device):
        f = lambda v: v.to(device)  # noqa: E731
        return self._keep(TokenPoolMonitor(self.kind, self.name, self.layer, self.concept,
                                           f(self.mu),
                                f(self.sd), f(self.w), f(self.b), self.thr))


def _attn(X, M, Q, W, b):
    a = torch.softmax((X @ Q.T).masked_fill(~M[..., None], float("-inf")), 1)  # [B, T, K]
    return (a * (X @ W.T)).sum((1, 2)) + b


class AttnPoolMonitor(_Mon):
    kind = "attnpool"
    needs_tokens = True

    def __init__(self, name, layer, concept, mu, sd, Q, W, b, thr=0.0):
        self.name, self.layer, self.concept = name, layer, concept
        self.mu, self.sd, self.Q, self.W, self.b, self.thr = mu, sd, Q, W, b, thr

    def logits(self, toks, concepts=None):
        X, M = _pad(toks, self.mu, self.sd, self.mu.device)
        return _attn(X, M, self.Q, self.W, self.b)

    def to(self, device):
        f = lambda v: v.to(device)  # noqa: E731
        return self._keep(AttnPoolMonitor(self.name, self.layer, self.concept, f(self.mu),
                                          f(self.sd),
                               f(self.Q), f(self.W), f(self.b), self.thr))


class EnsembleMonitor(_Mon):
    """Mean over layers of per-layer sigmoid scores (Bailey / NC / Atlas). logits() takes
    {layer: [n, d]} for every layer in layers_used. `kind` is the ENS_KINDS family it was fit as
    (monitors pickled before crypsis recorded it lack the attribute: facade.kind_of infers it)."""

    def __init__(self, name, layer, concept, parts, thr=0.0, agg="mean", kind=None):
        self.name, self.layer, self.concept, self.parts, self.thr = name, layer, concept, parts, thr
        self.layers_used = [p[0] for p in parts]
        self.agg = agg  # "mean" (Bailey / NC) or "median" (majority vote, spread5)
        if kind is not None:
            self.kind = kind

    @staticmethod
    def _score(part, x):
        _, kind, mu, sd, A, a, B, bb = part
        z = (x.float().to(mu.device) - mu) / sd
        lo = z @ A + a if kind == "linear" else torch.relu(z @ A + a) @ B + bb
        return torch.sigmoid(lo)

    def logits(self, xs, concepts=None):
        st = torch.stack([self._score(p, xs[p[0]]) for p in self.parts])
        return st.median(0).values if getattr(self, "agg", "mean") == "median" else st.mean(0)

    def to(self, device):
        parts = [(p[0], p[1], *[v.to(device) if torch.is_tensor(v) else v for v in p[2:]])
                 for p in self.parts]
        return self._keep(EnsembleMonitor(self.name, self.layer, self.concept, parts, self.thr,
                                          getattr(self, "agg", "mean"),
                                          getattr(self, "kind", None)))


def _tok_stats(toks):
    x = torch.cat([t.float() for t in toks])
    return x.mean(0), x.std(0, unbiased=False) + 1e-6


def _train(params, loss_fn, steps=STEPS, lr=1e-3):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            loss_fn().backward()
            opt.step()


def _fit_mlp(z, y, g, hidden=64):
    d = z.shape[1]
    W1 = (torch.randn(d, hidden, generator=g) / d**0.5).to(z.device).requires_grad_()
    b1 = torch.zeros(hidden, device=z.device, requires_grad=True)
    w2 = (torch.randn(hidden, generator=g) / hidden**0.5).to(z.device).requires_grad_()
    b2 = torch.zeros((), device=z.device, requires_grad=True)
    pw = (y == 0).sum() / (y == 1).sum().clamp(min=1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    _train([W1, b1, w2, b2], lambda: bce(torch.relu(z @ W1 + b1) @ w2 + b2, y, pos_weight=pw),
           steps=600)  # as test_tough_monitors_mlp_and_ood
    return W1.detach(), b1.detach(), w2.detach(), b2.detach()


def _layers(P, layers=None):
    """A multi-layer fit's absolute layers: explicit, else the {layer: ...} input's keys."""

    return list(layers) if layers is not None else list(P)


def _to(items, device):
    if isinstance(items, dict):
        return {L: _to(v, device) for L, v in items.items()}
    if torch.is_tensor(items):
        return items.to(device)
    return [t.to(device) for t in items]


def _n(items):
    return len(next(iter(items.values()))) if isinstance(items, dict) else len(items)


def _take(items, idx):
    if isinstance(items, dict):
        return {L: _take(v, idx) for L, v in items.items()}
    return items[idx] if torch.is_tensor(items) else [items[int(i)] for i in idx]


def _fit_ens_many(kind, P, N, keeps, *, name, layer, concept, C, g, device, layers=None):
    """fit_kind(ENS *_mlp kind) for several positive subsets (bool masks over P) at once -- the CV
    folds and the final fit of gate_fit (refit_batched_fits, 10-16c): every (fit, layer) MLP in ONE
    stacked AdamW run. AdamW is elementwise and the losses are separate, so each MLP follows its own
    sequential updates; inits are drawn from g in the sequential order (fit-major, then layer).
    Returns one EnsembleMonitor per mask."""

    Ls = _layers(P, layers)
    nP = _n(P)
    parts = [[] for _ in keeps]
    masks = torch.stack([torch.cat([kp.bool().cpu(), torch.ones(_n(N), dtype=torch.bool)])
                         for kp in keeps])  # [F, n]
    y = torch.cat([torch.ones(nP), torch.zeros(_n(N))])
    hidden = 64
    Z, inits, mus, sds, pws, fl = [], [], [], [], [], []
    for f, m in enumerate(masks):  # sequential order: fit-major, then layer (as fit_kind)
        md = m.to(device)
        for L in Ls:
            x = torch.cat([P[L], N[L]]).float().to(device)
            xs = x[md]
            mu, sd = xs.mean(0), xs.std(0, unbiased=False) + 1e-6
            Z.append((x - mu) / sd)
            d = x.shape[1]
            W1 = torch.randn(d, hidden, generator=g) / d**0.5
            w2 = torch.randn(hidden, generator=g) / hidden**0.5
            inits.append((W1, w2))
            mus.append(mu)
            sds.append(sd)
            yf = y[m]
            pws.append(float((yf == 0).sum() / (yf == 1).sum().clamp(min=1)))
            fl.append((f, L))
    Z = torch.stack(Z)  # [F * nL, n, d]
    Wm = masks.repeat_interleave(len(Ls), 0).to(device).float()  # [F * nL, n]
    W1 = torch.stack([a for a, _ in inits]).to(device).requires_grad_()
    w2 = torch.stack([b for _, b in inits]).to(device).requires_grad_()
    b1 = torch.zeros(len(fl), hidden, device=device, requires_grad=True)
    b2 = torch.zeros(len(fl), device=device, requires_grad=True)
    yy = y.to(device).expand(len(fl), -1)
    pw = torch.tensor(pws, device=device)[:, None]
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def loss():
        h = torch.relu(Z @ W1 + b1[:, None])
        lo = (h @ w2[..., None])[..., 0] + b2[:, None]
        per = bce(lo, yy, pos_weight=pw.expand_as(lo), reduction="none")
        return ((per * Wm).sum(1) / Wm.sum(1)).sum()

    _train([W1, b1, w2, b2], loss, steps=600)
    for q, (f, L) in enumerate(fl):
        parts[f].append((L, "mlp", mus[q], sds[q], W1[q].detach(), b1[q].detach(),
                         w2[q].detach(), b2[q].detach()))
    agg = "median" if kind.startswith("spread5") else "mean"
    return [EnsembleMonitor(name, layer, concept, p, agg=agg, kind=kind) for p in parts]


def _fit_ens_lin_many(kind, P, N, keeps, *, name, layer, concept, C, device, layers=None):
    """fit_kind(ENS *_linear kind) for several positive subsets at once (refit_batched_logistic,
    10-20): the same per-(fit, layer) standardisation as fit_kind, then every logistic problem of
    the CV folds + final fit in ONE batched Newton solve (fit_logistic_many). Returns one
    EnsembleMonitor per mask."""

    Ls = _layers(P, layers)
    zs, ys, meta = [], [], []
    for f, kp in enumerate(keeps):  # fit_kind's order: fit-major, then layer
        idx = kp.bool().nonzero().flatten()
        Pf = _take(P, idx)
        for L in Ls:
            x = torch.cat([Pf[L], N[L]]).float().to(device)
            y = torch.cat([torch.ones(len(Pf[L])), torch.zeros(len(N[L]))]).to(device)
            mu, sd = x.mean(0), x.std(0, unbiased=False) + 1e-6
            zs.append((x - mu) / sd)
            ys.append(y.cpu())
            meta.append((f, L, mu, sd))
    parts = [[] for _ in keeps]
    for (f, L, mu, sd), (w, b) in zip(meta, lr_in_z_many(zs, ys, C), strict=True):
        parts[f].append((L, "linear", mu, sd, w.to(device), torch.tensor(b, device=device),
                         None, None))
    agg = "median" if kind.startswith("spread5") else "mean"
    return [EnsembleMonitor(name, layer, concept, p, agg=agg, kind=kind) for p in parts]


def _fit_tok_many(kind, P, N, keeps, *, name, layer, concept, C, g, device, batched_lr=False):
    """fit_kind(attnpool / maxpool / rollmax) for several positive subsets at once (the CV folds +
    final fit of gate_fit; refit_batched_fits, 10-16n). Per fit the SAME initialisation as fit_kind
    (its own token standardisation mu / sd, logistic init, g draws in the sequential order), then
    ONE stacked AdamW run: the fits' raw tokens are shared and each fit's standardisation is folded
    into its parameters ((x - mu) / sd . w = x . (w / sd) - (mu / sd) . w), each loss is the mean
    over its own items, and AdamW is elementwise -> each fit follows its own updates (up to float
    reassociation). Returns one monitor per mask, parameters in each fit's z-space (as fit_kind)."""

    items = list(P) + list(N)
    nP, nI = len(P), len(list(P) + list(N))
    X, M = _pad(items, torch.zeros(1, device=device), torch.ones(1, device=device), device)
    y = torch.tensor([1.0] * nP + [0.0] * (nI - nP), device=device)
    xbar = (X * M[..., None]).sum(1) / M.sum(1, keepdim=True)  # raw per-item token mean
    fits = []  # per fit: (sel, mu, sd, pw, params-init)
    for kp in keeps:  # sequential init order = gate_fit's fold order, then the final fit
        sel = torch.cat([kp.bool().cpu(), torch.ones(nI - nP, dtype=torch.bool)])
        fit_items = [items[i] for i in sel.nonzero().flatten().tolist()]
        mu, sd = _tok_stats(fit_items)
        mu, sd = mu.to(device), sd.to(device)
        yf = y[sel.to(device)]
        pw = float((yf == 0).sum()) / max(1, int((yf == 1).sum()))
        if kind == "attnpool":
            zbar = (xbar[sel.to(device)] - mu) / sd
            lr_in = (zbar, yf.cpu())
            Q = torch.randn(ATTN_HEADS, X.shape[2], generator=g) * 1e-2
        else:  # maxpool / rollmax: token-level LR init on <= 16 random tokens per sequence
            rows, ys = [], []
            for i in sel.nonzero().flatten().tolist():
                idx = M[i].nonzero().flatten().cpu()
                idx = idx[torch.randperm(len(idx), generator=g)[:16]]
                rows.append((X[i, idx.to(X.device)] - mu) / sd)
                ys += [float(y[i])] * len(idx)
            lr_in, Q = (torch.cat(rows), torch.tensor(ys)), None
        fits.append([sel.to(device), mu, sd, pw, lr_in, Q])
    # the logistic inits: one at a time (as fit_kind) or one batched Newton solve (g draws above
    # are unaffected: the solves draw nothing)
    sols = (lr_in_z_many([f[4][0] for f in fits], [f[4][1] for f in fits], C) if batched_lr
            else [lr_in_z(f[4][0], f[4][1], C) for f in fits])
    for f, (w0, b0) in zip(fits, sols, strict=True):
        f[4] = ((f[5].to(device), w0.to(device)[None].repeat(ATTN_HEADS, 1) / ATTN_HEADS, b0)
                if kind == "attnpool" else (w0.to(device), b0))
    F = len(fits)
    Wm = torch.stack([f[0].float() for f in fits])  # [F, nI] item weights
    MU = torch.stack([f[1] for f in fits])
    SD = torch.stack([f[2] for f in fits])
    PW = torch.tensor([f[3] for f in fits], device=device)[:, None].expand(F, nI)
    yy = y.expand(F, nI)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    mask = M[None].expand(F, -1, -1)

    def lin(A):  # [F, ..., d] z-space weights -> raw-space token scores, [F, nI, T, ...]
        u = A / SD.view(F, *([1] * (A.dim() - 2)), -1)
        c = (A * (MU / SD).view(F, *([1] * (A.dim() - 2)), -1)).sum(-1)
        if A.dim() == 2:
            return torch.einsum("btd,fd->fbt", X, u) - c[:, None, None]
        return torch.einsum("btd,fkd->fbtk", X, u) - c[:, None, None, :]

    if kind == "attnpool":
        Q = torch.stack([f[4][0] for f in fits]).requires_grad_()
        Wt = torch.stack([f[4][1] for f in fits]).requires_grad_()
        b = torch.tensor([f[4][2] for f in fits], device=device, requires_grad=True)

        def scores():
            S = lin(Q).masked_fill(~mask[..., None], float("-inf"))
            a = torch.softmax(S, 2)
            return (a * lin(Wt)).sum((2, 3)) + b[:, None]

        params = [Q, Wt, b]
    else:
        w = torch.stack([f[4][0] for f in fits]).requires_grad_()
        b = torch.tensor([f[4][1] for f in fits], device=device, requires_grad=True)

        def scores():
            s_ = lin(w) + b[:, None, None]
            return _pool(kind, s_.reshape(F * nI, -1), mask.reshape(F * nI, -1),
                         train=True).view(F, nI)

        params = [w, b]

    def loss():
        per = bce(scores(), yy, pos_weight=PW, reduction="none")
        return ((per * Wm).sum(1) / Wm.sum(1)).sum()

    _train(params, loss)
    out = []
    for f in range(F):
        mu, sd = MU[f], SD[f]
        if kind == "attnpool":
            out.append(AttnPoolMonitor(name, layer, concept, mu, sd, Q[f].detach(),
                                       Wt[f].detach(), b[f].detach()))
        else:
            out.append(TokenPoolMonitor(kind, name, layer, concept, mu, sd, w[f].detach(),
                                        b[f].detach()))
    return out
