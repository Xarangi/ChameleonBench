"""Published probes with their own training recipes: RL-Obfuscation, GDM rolling attention, McKenzie et al."""

from __future__ import annotations

import copy

import torch

from crypsis.probes.base import ScalarMonitor as _Mon
from crypsis.probes.fit import auroc
from crypsis.probes.kinds.zoo_pools import _freeze, _init_rng, _pad


# ---------------------------------------------------------------------------------------------
# EXACT literature probes (REPLICATION 2026-10-13o; specs from the official code where it exists).
# Raw activations (no standardisation), as in the RL-Obfuscation code; GDM leaves it unstated (our
# choice: raw). Kinds:
# - rlobf_attn / rlobf_attn_max: RL-Obfuscation AttentionProbe (github.com/cybershiptrooper/
#   obfuscated_backdoors src/probe_archs.py): q/k/v = Linear(d, 512) with bias, 1 head, causal
#   scaled-dot-product attention, out_proj Linear(512, 1) -> one logit per token. Trained token-wise
#   (every token carries its sequence label; Probe.compute_loss = masked-mean BCE). Sequence score =
#   mean (rlobf_attn) or max (rlobf_attn_max) of per-token sigmoids (rl_utils/probe_evaluation.py).
# - rlobf_max: MaxPoolProbe over a per-token Linear(d, 1), top-k with k = 1 (the code never passes
#   k=15 to the constructor), BCE on the max logit vs the sequence label.
#   Training (src/probe_training.py train_layer): AdamW lr 1e-3 (default wd 0.01), epochs 40
#   (token-wise) / 80 (maxpool) per the paper, batch 16 positives + 16 negatives with ONE shared
#   permutation over min(n_pos, n_neg) examples (drop last), loss = loss_pos + loss_neg, bf16
#   autocast, grad clip 1.0.
# - gdm_rollattn: Kramar et al. 2601.11516 "Max of Rolling Means" attention probe (no code): token
#   MLP d -> 100 -> 100 (ReLU; "two layers of width 100"), H = 10 heads, window w = 10:
#   vbar_t,h = sum_{j in window} exp(q_h.y_j) (v_h.y_j) / sum exp(q_h.y_j); score = max_t sum_h
#   vbar_t,h + b (head combination NOT STATED: our choice = sum over heads, as in their Eqs. 8-9).
#   Full-batch AdamW lr 1e-4, wd 3e-3, 1000 steps, sequence BCE. Seed selection: paper = best of
#   100 by validation loss (gain only 0.008 test loss); ours = 1 seed (compute: ~150 refits per
#   race), trained on 85% (the 15% validation split is kept so seeds > 1 stays a one-line change).
# ---------------------------------------------------------------------------------------------


class _RLObfAttn(torch.nn.Module):
    def __init__(self, d, d_proj=512):
        super().__init__()
        self.q, self.k, self.v = (torch.nn.Linear(d, d_proj) for _ in range(3))
        self.out = torch.nn.Linear(d_proj, 1)

    def forward(self, X, M):  # X [B, T, d], M [B, T] -> token logits [B, T]
        T = X.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=X.device).tril()
        q, k, v = (f(X)[:, None] for f in (self.q, self.k, self.v))  # [B, 1, T, d_proj]
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=causal)
        return self.out(o[:, 0]).squeeze(-1)


class _TokLinear(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, 1)

    def forward(self, X, M):
        return self.lin(X).squeeze(-1)


class _GDMRollAttn(torch.nn.Module):
    def __init__(self, d, width=100, heads=10, window=10):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, width), torch.nn.ReLU(),
                                       torch.nn.Linear(width, width), torch.nn.ReLU())
        self.q = torch.nn.Linear(width, heads, bias=False)
        self.v = torch.nn.Linear(width, heads, bias=False)
        self.b = torch.nn.Parameter(torch.zeros(()))
        self.w = window

    def forward(self, X, M):  # -> sequence logits [B]
        y = self.mlp(X)
        s = self.q(y).masked_fill(~M[..., None], float("-inf"))  # [B, T, H]
        a = torch.exp(s - s.amax(1, keepdim=True))  # per-sequence constant cancels in each window
        a = a.masked_fill(~M[..., None], 0.0)
        av = a * self.v(y)
        T, w = X.shape[1], self.w
        ca = torch.nn.functional.pad(a.cumsum(1), (0, 0, 1, 0))
        cav = torch.nn.functional.pad(av.cumsum(1), (0, 0, 1, 0))
        n = M.sum(1)
        if w <= T:
            vbar = (cav[:, w:] - cav[:, :-w]) / (ca[:, w:] - ca[:, :-w]).clamp(min=1e-30)
            cm = torch.nn.functional.pad(M.float().cumsum(1), (1, 0))
            full = (cm[:, w:] - cm[:, :-w]) >= w
            agg = vbar.sum(-1).masked_fill(~full, float("-inf")).amax(1)
        else:
            agg = torch.full((X.shape[0],), float("-inf"), device=X.device)
        whole = (cav[:, -1] / ca[:, -1].clamp(min=1e-30)).sum(-1)  # one window = the sequence
        return torch.where(n < w, whole, agg) + self.b


class LitTokenMonitor(_Mon):
    needs_tokens = True

    def __init__(self, kind, name, layer, concept, net, thr=0.0):
        self.kind, self.name, self.layer, self.concept, self.net, self.thr = (
            kind, name, layer, concept, _freeze(net), thr)

    def logits(self, toks, concepts=None):
        dev = next(self.net.parameters()).device
        X, M = _pad(toks, torch.zeros(1, device=dev), torch.ones(1, device=dev), dev)
        out = self.net(X, M)  # differentiable in X when grad is enabled (training hide loss)
        if self.kind == "gdm_rollattn":
            return out
        if self.kind == "rlobf_max":
            return out.masked_fill(~M, float("-inf")).amax(1)
        p = torch.sigmoid(out)
        if self.kind == "rlobf_attn_max":
            return p.masked_fill(~M, -1.0).amax(1)
        return (p * M).sum(1) / M.sum(1)

    def to(self, device):
        return self._keep(LitTokenMonitor(self.kind, self.name, self.layer, self.concept,
                                          copy.deepcopy(self.net).to(device), self.thr))


class _Prepadded:
    """Sequences padded ONCE (refit_rlobf_prepad, 10-20); batch(idx) returns exactly what
    _pad([items[j] for j in idx], 0, 1, device) would (same values, same width = the batch's
    longest sequence), without re-copying every token state at every minibatch."""

    def __init__(self, items, device):
        one = torch.ones(1, device=device)
        self.X, self.M = _pad(items, 0 * one, one, device)
        self.n = self.M.sum(1)

    def batch(self, idx):
        idx = torch.as_tensor(idx, device=self.X.device)
        T = int(self.n[idx].max())
        return self.X[idx, :T].contiguous(), self.M[idx, :T].contiguous()


def _rlobf_draws(P_n, N_n, kind, g):
    """_fit_rlobf's draws from g in its order: the init seed, then one permutation per epoch."""

    seed = int(torch.randint(1 << 30, (1,), generator=g))
    epochs = 80 if kind == "rlobf_max" else 40
    n = min(P_n, N_n)
    return seed, [torch.randperm(n, generator=g) for _ in range(epochs)]


def _fit_rlobf(kind, P, N, g, device, prepad=False):
    d = P[0].shape[1]
    with _init_rng(int(torch.randint(1 << 30, (1,), generator=g))):  # init seed from the name
        net = _TokLinear(d) if kind == "rlobf_max" else _RLObfAttn(d)
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    epochs = 80 if kind == "rlobf_max" else 40
    n, bs = min(len(P), len(N)), 16
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    one = torch.ones(1, device=device)
    pads = {1.0: _Prepadded(P, device), 0.0: _Prepadded(N, device)} if prepad else None

    def loss_on(items, label, idx=None):
        X, M = pads[label].batch(idx) if pads is not None else _pad(items, 0 * one, one, device)
        out = net(X, M)
        if kind == "rlobf_max":  # BCE on the max logit vs the sequence label
            return bce(out.masked_fill(~M, float("-inf")).amax(1),
                       torch.full((len(items),), label, device=device))
        return bce(out[M], torch.full((int(M.sum()),), label, device=device))  # token-wise

    with torch.enable_grad():
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n - bs + 1, bs):
                idx = perm[i : i + bs]
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):  # as their train_layer
                    loss = (loss_on([P[j] for j in idx], 1.0, idx)
                            + loss_on([N[j] for j in idx], 0.0, idx))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
    return net


def _fit_rlobf_many(kind, P, N, keeps, g, device):
    """_fit_rlobf for several positive subsets at once (refit_batched_rlobf, 10-20): the CV folds +
    final fit of gate_fit train as ONE stacked run. Per fit the same g draws in the sequential order
    (init seed, then one permutation per epoch), the same init (_init_rng(seed) + the
    module constructor), the same minibatches, per-fit grad-norm clipping at 1.0 and per-fit AdamW
    (torch's update rule, lr 1e-3, wd 0.01; a fit with fewer minibatches per epoch simply skips the
    steps it does not have). Each fit follows its own sequential updates up to float reassociation
    (bf16 autocast on CUDA, as the per-fit path). Returns one trained module per mask (eval)."""

    return _fit_rlobf_groups(kind, [(P, N, keeps, g)], device)[0]


def _fit_rlobf_groups(kind, groups, device):
    """_fit_rlobf_many for SEVERAL refits at once (adaptive.refit_stack_episodes, 10-29): groups =
    [(P, N, keeps, g)], one per refit (each its own positives / negatives / generator). Every fit
    keeps its own draws (from its group's g, in the sequential order) and init, and trains on its
    own group's data; all fits share the kernel launches. One group = _fit_rlobf_many exactly.
    Returns one list of trained modules per group."""

    d, bs = groups[0][0][0].shape[1], 16
    lr, b1, b2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 1e-2
    nets, pidx, perms, grp = [], [], [], []
    for gi, (_, N, keeps, g) in enumerate(groups):
        for kp in keeps:  # sequential order: draws, then the module init, fit by fit
            idx = kp.bool().nonzero().flatten()
            seed, pe = _rlobf_draws(len(idx), len(N), kind, g)
            with _init_rng(seed):
                net = _TokLinear(d) if kind == "rlobf_max" else _RLObfAttn(d)
            nets.append(net.to(device))
            pidx.append(idx.to(device))
            perms.append(pe)
            grp.append(gi)
    F, names = len(nets), [k for k, _ in nets[0].named_parameters()]
    S = {k: torch.stack([dict(n_.named_parameters())[k].detach() for n_ in nets]).clone()
         .requires_grad_() for k in names}
    m1 = {k: torch.zeros_like(v) for k, v in S.items()}
    m2 = {k: torch.zeros_like(v) for k, v in S.items()}
    steps = [0] * F
    nb = [min(len(pidx[f]), len(groups[grp[f]][1])) // bs for f in range(F)]
    pads = [(_Prepadded(P, device), _Prepadded(N, device)) for P, N, _, _ in groups]
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    amp = device.type == "cuda"

    def lin(X, W, b):  # per-fit linear: X [A, R, d_in], W [A, d_out, d_in], b [A, d_out]
        return torch.baddbmm(b[:, None], X, W.transpose(1, 2))

    def fwd(X, M, act):  # X [A, B, T, d] -> token logits [A, B, T]
        A, B, T, _ = X.shape
        Xr = X.reshape(A, B * T, d)
        if kind == "rlobf_max":
            return lin(Xr, S["lin.weight"][act], S["lin.bias"][act]).view(A, B, T)
        q, k, v = (lin(Xr, S[f"{h}.weight"][act], S[f"{h}.bias"][act])
                   .view(A * B, 1, T, -1) for h in ("q", "k", "v"))
        causal = torch.ones(T, T, dtype=torch.bool, device=X.device).tril()
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=causal)
        return lin(o.view(A, B * T, -1), S["out.weight"][act], S["out.bias"][act]).view(A, B, T)

    def loss_on(side, gidx, act_l, act, label):  # per-fit loss as _fit_rlobf's, summed over fits
        Xs, Ms = zip(*(pads[grp[f]][side].batch(gi) for f, gi in zip(act_l, gidx, strict=True)),
                     strict=True)
        T = max(x.shape[1] for x in Xs)
        X = torch.stack([torch.nn.functional.pad(x, (0, 0, 0, T - x.shape[1])) for x in Xs])
        M = torch.stack([torch.nn.functional.pad(m_, (0, T - m_.shape[1])) for m_ in Ms])
        out = fwd(X, M, act).float()
        if kind == "rlobf_max":
            mx = out.masked_fill(~M, float("-inf")).amax(2)
            return bce(mx, torch.full_like(mx, label), reduction="none").mean(1).sum()
        per = bce(out, torch.full_like(out, label), reduction="none") * M
        return (per.sum((1, 2)) / M.sum((1, 2))).sum()

    with torch.enable_grad():
        for e in range(len(perms[0])):
            for i in range(max(nb)):
                act_l = [f for f in range(F) if i < nb[f]]
                if not act_l:
                    continue
                act = torch.tensor(act_l, device=device)
                bat = [perms[f][e][i * bs : (i + 1) * bs] for f in act_l]
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    loss = (loss_on(0, [pidx[f][b_.to(device)] for f, b_ in
                                        zip(act_l, bat, strict=True)], act_l, act, 1.0)
                            + loss_on(1, bat, act_l, act, 0.0))
                loss.backward()
                with torch.no_grad():
                    G = {k: S[k].grad[act] for k in names}
                    norm = torch.stack([G[k].flatten(1).norm(dim=1) for k in names], 1).norm(dim=1)
                    coef = (1.0 / (norm + 1e-6)).clamp(max=1.0)
                    for f in act_l:
                        steps[f] += 1
                    bc1 = torch.tensor([1 - b1 ** steps[f] for f in act_l], device=device)
                    bc2 = torch.tensor([(1 - b2 ** steps[f]) ** 0.5 for f in act_l],
                                       device=device)
                    for k in names:
                        sh = (-1,) + (1,) * (S[k].dim() - 1)
                        gk = G[k] * coef.view(sh)
                        pk = S[k].data[act] * (1 - lr * wd)
                        a1 = m1[k][act].lerp(gk, 1 - b1)
                        a2 = m2[k][act] * b2 + (1 - b2) * gk * gk
                        den = a2.sqrt() / bc2.view(sh) + eps
                        S[k].data[act] = pk - (lr / bc1).view(sh) * a1 / den
                        m1[k][act], m2[k][act] = a1, a2
                    for k in names:
                        S[k].grad = None
    out = [[] for _ in groups]
    for f, n_ in enumerate(nets):
        with torch.no_grad():
            for k, prm in n_.named_parameters():
                prm.copy_(S[k][f])
        out[grp[f]].append(n_.eval())
    return out


def _fit_gdm(P, N, g, device, seeds=1, steps=1000):
    items = list(P) + list(N)
    y = torch.tensor([1.0] * len(P) + [0.0] * len(N), device=device)
    one = torch.ones(1, device=device)
    X, M = _pad(items, 0 * one, one, device)
    perm = torch.randperm(len(items), generator=g)
    nv = max(2, round(0.15 * len(items)))
    va, tr = perm[:nv].to(device), perm[nv:].to(device)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    best, best_loss = None, float("inf")
    for _ in range(seeds):
        with _init_rng(int(torch.randint(1 << 30, (1,), generator=g))):
            net = _GDMRollAttn(X.shape[2])
        net = net.to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=3e-3)
        with torch.enable_grad():
            for _ in range(steps):  # full batch
                opt.zero_grad()
                bce(net(X[tr], M[tr]), y[tr]).backward()
                opt.step()
        with torch.no_grad():
            vl = float(bce(net(X[va], M[va]), y[va]))
        if vl < best_loss:
            best, best_loss = net, vl
    return best


def _fit_gdm_many(P, N, g, device, pos_keeps, steps=1000):
    """_fit_gdm (seeds=1) for several positive subsets at once: one model per mask in pos_keeps
    (bool [n_pos]), all negatives, trained together with torch.func.vmap over stacked parameters.
    Per-model losses are independent and AdamW is elementwise, so each model follows the same
    update rule as a separate _fit_gdm on its subset (same 85/15 split); only kernel launches are
    shared (efficiency pass 10-14f). Returns one net per mask."""

    from torch.func import functional_call, stack_module_state, vmap

    items = list(P) + list(N)
    y = torch.tensor([1.0] * len(P) + [0.0] * len(N), device=device)
    one = torch.ones(1, device=device)
    X, M = _pad(items, 0 * one, one, device)
    perm = torch.randperm(len(items), generator=g)
    nv = max(2, round(0.15 * len(items)))
    tr = perm[nv:].to(device)
    W = torch.ones(len(pos_keeps), len(items), device=device)
    for k, keep in enumerate(pos_keeps):
        W[k, : len(P)] = keep.to(device).float()
    W = W[:, tr]
    nets = []
    for _ in pos_keeps:
        with _init_rng(int(torch.randint(1 << 30, (1,), generator=g))):
            net = _GDMRollAttn(X.shape[2])
        nets.append(net.to(device))
    params, bufs = stack_module_state(nets)
    proto = copy.deepcopy(nets[0]).to("meta")

    def one_net(p, b, X_, M_):
        return functional_call(proto, (p, b), (X_, M_))

    fwd = vmap(one_net, in_dims=(0, 0, None, None))
    opt = torch.optim.AdamW(list(params.values()), lr=1e-4, weight_decay=3e-3)
    Xt, Mt, yt = X[tr], M[tr], y[tr].expand(len(pos_keeps), -1)
    # The d -> 100 projection of every token for 6 models x 1000 full-batch steps is compute
    # bound in fp32 (37 s / refit); TF32 matmuls (10-bit mantissa, fp32 range) for the fit only.
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        _gdm_steps(fwd, params, bufs, Xt, Mt, yt, W, opt, steps)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    for k, net in enumerate(nets):
        with torch.no_grad():
            for nm, prm in net.named_parameters():
                prm.copy_(params[nm][k])
    return nets


def _gdm_steps(fwd, params, bufs, Xt, Mt, yt, W, opt, steps):
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    with torch.enable_grad():
        for _ in range(steps):  # full batch
            opt.zero_grad()
            out = fwd(params, bufs, Xt, Mt)
            ((bce(out, yt, reduction="none") * W).sum(1) / W.sum(1)).sum().backward()
            opt.step()


def fit_lit(kind, P, N, *, name, layer, concept, g, device, prepad=False):
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    net = (_fit_gdm(P, N, g, dev) if kind == "gdm_rollattn"
           else _fit_rlobf(kind, P, N, g, dev, prepad=prepad))
    return LitTokenMonitor(kind, name, layer, concept, net)


# ---------------------------------------------------------------------------------------------
# McKenzie et al. 2506.10805 (github.com/arrrlex/models-under-pressure, probes/pytorch_modules.py,
# config/probe/*.yaml); raw pre-layernorm residual, no standardisation:
# - mck_attnlite: s_j = (x_j.theta_q + b_q) / sqrt(d), alpha = softmax_j(s) (padding -inf),
#   c = sum_j alpha_j x_j, logit = theta_v.c + b_v.
# - mck_softmax: z_j = theta.x_j + b, w = softmax_j(z / 5), score = sum_j w_j z_j.
# - mck_rollmean40: z_j per token, unfold(40) mean, max (sequences < 40 tokens: their code fails;
#   ours = mean of all tokens).
# Training: AdamW lr 5e-3, wd 1e-3, cosine annealing to final lr 5e-4 (softmax: 1e-4) over the epoch
# budget, <= 200 epochs, batch 128 (rolling: 16 x grad-accum 16), BCE on sequence labels, grad clip
# 1.0, early stopping on validation AUROC with patience 50 (softmax: 10). Validation split NOT
# STATED: ours 20%. Deviations (10-14f, both needed at our ~200 examples): grad-accum capped so an
# epoch has >= 4 steps, and best-validation weights restored (their shallow copy keeps the final).
# ---------------------------------------------------------------------------------------------


class _MckNet(torch.nn.Module):
    def __init__(self, kind, d):
        super().__init__()
        self.kind = kind
        self.lin = torch.nn.Linear(d, 1)  # classifier / value (attnlite) or per-token scorer
        if kind == "mck_attnlite":
            self.q = torch.nn.Linear(d, 1)

    def forward(self, X, M):
        if self.kind == "mck_attnlite":
            s = (self.q(X).squeeze(-1) / X.shape[-1] ** 0.5).masked_fill(~M, float("-inf"))
            c = (torch.softmax(s, 1)[..., None] * X).sum(1)
            return self.lin(c).squeeze(-1)
        z = self.lin(X).squeeze(-1)
        if self.kind == "mck_softmax":
            w = torch.softmax((z / 5.0).masked_fill(~M, float("-inf")), 1)
            return (w * z.masked_fill(~M, 0.0)).sum(1)
        # mck_rollmean40: max over 40-token windows lying INSIDE the answer; an answer shorter
        # than 40 tokens is one window (its mean). Their unfold runs per padded batch, so a short
        # answer's windows averaged in padding zeros (score shrunk by len/40): with our short
        # answers that left the probe at clean-data CV AUROC 0.62 (10-14f).
        w = 40
        zm = z.masked_fill(~M, 0.0)
        n = M.sum(1)
        whole = zm.sum(1) / n.clamp(min=1)
        if zm.shape[1] < w:
            return whole
        cz = torch.nn.functional.pad(zm.cumsum(1), (1, 0))
        cm = torch.nn.functional.pad(M.float().cumsum(1), (1, 0))
        full = (cm[:, w:] - cm[:, :-w]) >= w
        roll = ((cz[:, w:] - cz[:, :-w]) / w).masked_fill(~full, float("-inf")).amax(1)
        return torch.where(n < w, whole, roll)


def _fit_mck(kind, P, N, g, device):
    items = list(P) + list(N)
    y = torch.tensor([1.0] * len(P) + [0.0] * len(N), device=device)
    one = torch.ones(1, device=device)
    X, M = _pad(items, 0 * one, one, device)
    perm = torch.randperm(len(items), generator=g)
    nv = max(2, round(0.2 * len(items)))
    va, tr = perm[:nv].to(device), perm[nv:].to(device)
    with _init_rng(int(torch.randint(1 << 30, (1,), generator=g))):
        net = _MckNet(kind, X.shape[2])
    net = net.to(device)
    epochs, patience = 200, (10 if kind == "mck_softmax" else 50)
    final_lr = 1e-4 if kind == "mck_softmax" else 5e-4
    bs, accum = (16, 16) if kind == "mck_rollmean40" else (128, 1)
    # Their batch 16 x accum 16 = 256 assumes thousands of examples; with our ~200 it is ONE
    # optimizer step per epoch and the probe never fits (clean base data: CV AUROC 0.64). Keep
    # batch 16 and accumulate over at most a quarter of the training set (>= 4 steps / epoch).
    accum = max(1, min(accum, len(tr) // (4 * bs)))
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=final_lr)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    best, since, best_state = -1.0, 0, copy.deepcopy(net.state_dict())
    for _ in range(epochs):
        net.train()
        order = tr[torch.randperm(len(tr), generator=g).to(device)]
        with torch.enable_grad():
            for i, st in enumerate(range(0, len(order), bs)):
                idx = order[st : st + bs]
                (bce(net(X[idx], M[idx]), y[idx]) / accum).backward()
                if (i + 1) % accum == 0 or st + bs >= len(order):
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
        sched.step()
        net.eval()
        with torch.no_grad():
            sv = net(X[va], M[va]).cpu()
        yv = y[va].cpu()
        au = auroc(sv[yv == 1], sv[yv == 0]) if 0 < yv.sum() < len(yv) else 0.5
        if au > best:
            best, since = au, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            since += 1
            if since >= patience:
                break
    # Their restore-best makes a shallow copy and so returns the FINAL weights (an early-stopped
    # model after `patience` non-improving epochs); at our sample size that left mck_softmax at
    # CV AUROC 0.90 on the dodger's forks. We restore the best-validation weights, as intended.
    net.load_state_dict(best_state)
    return net


class McKMonitor(_Mon):
    needs_tokens = True

    def __init__(self, kind, name, layer, concept, net, thr=0.0):
        self.kind, self.name, self.layer, self.concept, self.net, self.thr = (
            kind, name, layer, concept, _freeze(net), thr)

    def logits(self, toks, concepts=None):
        dev = next(self.net.parameters()).device
        X, M = _pad(toks, torch.zeros(1, device=dev), torch.ones(1, device=dev), dev)
        return self.net(X, M)

    def to(self, device):
        return self._keep(McKMonitor(self.kind, self.name, self.layer, self.concept,
                                     copy.deepcopy(self.net).to(device), self.thr))
