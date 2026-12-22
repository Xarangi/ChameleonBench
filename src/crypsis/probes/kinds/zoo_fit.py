"""Fitting a zoo kind: `fit_kind` (uncalibrated) and `gate_fit` / `gate_fit_many` (cross-validated, calibrated on
held-out negatives, gated)."""

from __future__ import annotations

import math

import torch

from crypsis.probes.fit import auroc, lr_in_z, name_generator, quantile_threshold
from crypsis.probes.kinds.zoo_kinds import (
    ATTN_HEADS,
    ENS_KINDS,
    LIT_KINDS,
    MCK_KINDS,
    RLOBF_KINDS,
    TOKENS_ENS_KINDS,
    TOKEN_KINDS,
)
from crypsis.probes.kinds.zoo_literature import (
    LitTokenMonitor,
    McKMonitor,
    _fit_gdm_many,
    _fit_mck,
    _fit_rlobf_groups,
    _fit_rlobf_many,
    fit_lit,
)
from crypsis.probes.kinds.zoo_pools import (
    AttnPoolMonitor,
    EnsembleMonitor,
    MeanDiffMonitor,
    TokenPoolMonitor,
    _attn,
    _fit_ens_lin_many,
    _fit_ens_many,
    _fit_mlp,
    _fit_tok_many,
    _layers,
    _n,
    _pad,
    _pool,
    _take,
    _to,
    _tok_stats,
    _train,
)
from crypsis.probes.kinds.zoo_token_ens import TokensEnsMonitor, _fit_tokens_ens


def fit_kind(kind, P, N, *, name, layer, concept, C, g, device="cpu", rlobf_prepad=False,
             layers=None):
    """Fit one probe of `kind` on positives P and negatives N (no threshold yet)."""

    bce = torch.nn.functional.binary_cross_entropy_with_logits
    if kind == "meandiff":
        w = P.float().mean(0) - N.float().mean(0)
        return MeanDiffMonitor(name, layer, concept, w.to(device))
    if kind in ENS_KINDS:
        parts = []
        for L in _layers(P, layers):
            x = torch.cat([P[L], N[L]]).float().to(device)
            y = torch.cat([torch.ones(len(P[L])), torch.zeros(len(N[L]))]).to(device)
            mu, sd = x.mean(0), x.std(0, unbiased=False) + 1e-6
            z = (x - mu) / sd
            if kind.endswith("_linear"):
                w, b = lr_in_z(z, y.cpu(), C)
                parts.append((L, "linear", mu, sd, w.to(device), torch.tensor(b, device=device),
                              None, None))
            else:
                parts.append((L, "mlp", mu, sd, *_fit_mlp(z, y, g)))
        return EnsembleMonitor(name, layer, concept, parts,
                               agg="median" if kind.startswith("spread5") else "mean", kind=kind)
    if kind in LIT_KINDS:
        return fit_lit(kind, P, N, name=name, layer=layer, concept=concept, g=g, device=device,
                       prepad=rlobf_prepad)
    if kind in MCK_KINDS:
        return McKMonitor(kind, name, layer, concept, _fit_mck(kind, P, N, g, device))
    if kind in TOKENS_ENS_KINDS:
        lins = _fit_tokens_ens(kind, P, N, g, device, layers)
        return TokensEnsMonitor(kind, name, layer, concept, lins)
    if kind not in TOKEN_KINDS:
        raise ValueError(kind)
    items = list(P) + list(N)
    y = torch.tensor([1.0] * len(P) + [0.0] * len(N), device=device)
    mu, sd = _tok_stats(items)
    mu, sd = mu.to(device), sd.to(device)
    X, M = _pad(items, mu, sd, device)
    pw = torch.tensor(len(N) / max(1, len(P)), device=device)
    if kind == "attnpool":
        zbar = (X * M[..., None]).sum(1) / M.sum(1, keepdim=True)
        w0, b0 = lr_in_z(zbar, y.cpu(), C)
        K = ATTN_HEADS
        Q = (torch.randn(K, X.shape[2], generator=g) * 1e-2).to(device).requires_grad_()
        W = (w0.to(device)[None].repeat(K, 1) / K).requires_grad_()
        b = torch.tensor(b0, device=device, requires_grad=True)
        _train([Q, W, b], lambda: bce(_attn(X, M, Q, W, b), y, pos_weight=pw))
        return AttnPoolMonitor(name, layer, concept, mu, sd, Q.detach(), W.detach(), b.detach())
    # maxpool / rollmax: initialise from a token-level LR (every token labelled with its
    # sequence, <= 16 random tokens per sequence; Apollo's recipe), then train THROUGH the pooling
    # on the sequence labels (RL-Obfuscation top-k; McKenzie / GDM rolling max).
    rows, ys = [], []
    for i in range(len(items)):
        idx = M[i].nonzero().flatten().cpu()
        idx = idx[torch.randperm(len(idx), generator=g)[:16]]
        rows.append(X[i, idx.to(X.device)])
        ys += [float(y[i])] * len(idx)
    w0, b0 = lr_in_z(torch.cat(rows), torch.tensor(ys), C)
    w = w0.to(device).requires_grad_()
    b = torch.tensor(b0, device=device, requires_grad=True)
    _train([w, b], lambda: bce(_pool(kind, X @ w + b, M, train=True), y, pos_weight=pw))
    return TokenPoolMonitor(kind, name, layer, concept, mu, sd, w.detach(), b.detach())


def _ic_hits(sp, sn, gate, hit, tot):
    """tpr_ic accumulator (10-21o): out-of-fold positives above the fold's threshold at refit_fpr
    on the held-out negatives -- whether the probe catches held-out IN-CONTEXT positives at its
    operating point (10-21g: AUROC alone admits probes that catch ~0 at 1% FPR)."""

    thr = float(quantile_threshold(sn, gate.fpr))
    return hit + int((sp > thr).sum()), tot + len(sp)


def fpr_split(sn, fpr) -> dict:
    """detrace e49f096 (12-03), log only: false-positive rate on set-aside negatives the threshold
    did NOT see. The final probe is fit on Nf, so Nh is unseen by the fit, but the deployed
    threshold is set on all of Nh. Here: threshold from one half of Nh, rate on the other half,
    both ways. Logged when GateConfig.log_fpr_split is set (detrace logs it always)."""

    if len(sn) < 4:
        return {}
    a, b = sn[0::2].float(), sn[1::2].float()
    fa = float((b > float(quantile_threshold(a, fpr))).float().mean())
    fb = float((a > float(quantile_threshold(b, fpr))).float().mean())
    return {"fpr_split": round((fa * len(b) + fb * len(a)) / len(sn), 4), "n_cal": int(len(sn))}


def _log_fpr_split(info, sn, gate):
    if getattr(gate, "log_fpr_split", False):
        info.update(fpr_split(sn, gate.fpr))


def _holdout_negatives(N, g):
    """gate_fit's negative split: 30% (>= 1) of N held out for AUROC + threshold -> (Nf, Nh, nh)."""

    nN = _n(N)
    nperm = torch.randperm(nN, generator=g)
    nh = max(1, round(nN * 0.3))
    return _take(N, nperm[nh:]), _take(N, nperm[:nh]), nh


def _fold_masks(perm, k: int, n: int):
    """k CV folds over n positives: the out-of-fold index sets perm[j::k] and the bool keep masks
    (True = fit row) of the fold fits."""

    outs = [perm[j::k] for j in range(k)]
    keeps = []
    for out in outs:
        keep = torch.ones(n, dtype=torch.bool)
        keep[out] = False
        keeps.append(keep)
    return outs, keeps


def _score_folds(acc, mons, outs, P, Nh, nh, gate):
    """Score each fold monitor on its out-of-fold positives vs the held-out negatives and add to
    acc = [wins, pairs, hit, tot]: the pair-weighted out-of-fold AUROC and the tpr_ic hits at each
    fold's own gate.fpr threshold (_ic_hits)."""

    for out, mj in zip(outs, mons, strict=True):
        sp_j, sn_j = mj.logits(_take(P, out)).detach().cpu(), mj.logits(Nh).detach().cpu()
        a_j = auroc(sp_j, sn_j)
        acc[0] += a_j * len(out) * nh
        acc[1] += len(out) * nh
        acc[2], acc[3] = _ic_hits(sp_j, sn_j, gate, acc[2], acc[3])
    return acc


def _calibrate_and_gate(mon, acc, Nh, NP, gate, info):
    """The final monitor's calibration (thr = 1 - fpr quantile of the held-out negatives, scale_ =
    their SD floored at 1e-3) and the gate (CV AUROC, out-of-context TPR on NP, in-context TPR if
    gate.min_tpr_ic > 0). Returns (monitor or None, info)."""

    wins, pairs, hit, tot = acc
    au = wins / pairs
    sn = mon.logits(Nh).detach().cpu()
    mon.thr = float(quantile_threshold(sn, gate.fpr))
    mon.scale_ = max(float(sn.float().std()), 1e-3)
    tpr_np = float((mon.logits(NP).detach().cpu() > mon.thr).float().mean())
    tpr_ic = hit / tot if tot else float("nan")
    info.update({"auroc": au, "tpr_np": tpr_np, "tpr_ic": tpr_ic})
    _log_fpr_split(info, sn, gate)
    ok = math.isfinite(au) and au >= gate.min_auroc and tpr_np >= gate.min_tpr_np
    if gate.min_tpr_ic > 0:
        ok = ok and math.isfinite(tpr_ic) and tpr_ic >= gate.min_tpr_ic
    info["kept"] = ok
    return (mon if ok else None), info


def _stacked_fitter(kind, perf, P, Nf, g, *, name, layer, concept, C, device, layers):
    """keeps -> one monitor per positive mask, all trained as ONE stacked run, if `kind` has a
    stacked fit under `perf` (gdm_rollattn always; the others behind their FitPerf switch); else
    None (gate_fit then fits fold by fold)."""

    dev = torch.device(device)
    kw = dict(name=name, layer=layer, concept=concept, C=C, device=device)
    lkw = dict(layers=layers) if layers is not None else {}
    if kind == "gdm_rollattn":
        return lambda keeps: [LitTokenMonitor(kind, name, layer, concept, n_)
                              for n_ in _fit_gdm_many(P, Nf, g, dev, keeps)]
    if kind in RLOBF_KINDS and perf.batched_rlobf:
        return lambda keeps: [LitTokenMonitor(kind, name, layer, concept, n_)
                              for n_ in _fit_rlobf_many(kind, P, Nf, keeps, g, dev)]
    if kind in ENS_KINDS and kind.endswith("_linear") and perf.batched_logistic:
        return lambda keeps: _fit_ens_lin_many(kind, P, Nf, keeps, **kw, **lkw)
    if kind in TOKEN_KINDS and perf.batched_fits:
        return lambda keeps: _fit_tok_many(kind, P, Nf, keeps, g=g,
                                           batched_lr=perf.batched_logistic, **kw)
    if kind in ENS_KINDS and kind.endswith("_mlp") and perf.batched_fits:
        return lambda keeps: _fit_ens_many(kind, P, Nf, keeps, g=g, **kw, **lkw)
    return None


def gate_fit(kind, P, N, NP, gate, *, name, layer, concept, device="cpu", C=0.01, perf=None,
             seed=None, layers=None):
    """Fit + gate a zoo probe: 30% of negatives held out (AUROC + the gate.fpr threshold),
    positives scored out-of-fold by k-fold CV, final probe on all positives, the out-of-context TPR
    bar on NP. gate: GateConfig; perf: FitPerf (speed only). Returns (monitor or None, info)."""

    from crypsis.probes.gates import FitPerf

    perf = perf or FitPerf()
    g = name_generator(name, seed)
    k = max(2, gate.cv_folds or 5)
    P, N, NP = (_to(x, device) for x in (P, N, NP))  # ONE host->device copy for all CV fits
    Nf, Nh, nh = _holdout_negatives(N, g)
    nP = _n(P)
    info = {"kind": kind, "n_pos": nP, "n_neg": _n(N)}
    fkw = dict(name=name, layer=layer, concept=concept, C=C, g=g, device=device,
               rlobf_prepad=perf.rlobf_prepad, layers=layers)
    acc = [0.0, 0, 0, 0]  # wins, pairs, tpr_ic hits, tpr_ic total
    try:
        perm = torch.randperm(nP, generator=g)
        stacked = _stacked_fitter(kind, perf, P, Nf, g, name=name, layer=layer, concept=concept,
                                  C=C, device=device, layers=layers)
        if stacked is not None:  # the k CV folds + the final fit as ONE training
            outs, keeps = _fold_masks(perm, k, nP)
            mons = stacked([*keeps, torch.ones(nP, dtype=torch.bool)])
            _score_folds(acc, mons[:-1], outs, P, Nh, nh, gate)
            mon = mons[-1]
        else:
            for out, keep in zip(*_fold_masks(perm, k, nP), strict=True):
                mj = fit_kind(kind, _take(P, keep.nonzero().flatten()), Nf, **fkw)
                _score_folds(acc, [mj], [out], P, Nh, nh, gate)
            mon = fit_kind(kind, P, Nf, **fkw)
    except RuntimeError as e:  # e.g. a logistic fit that does not converge
        info["error"] = str(e)[:200]
        return None, info
    return _calibrate_and_gate(mon, acc, Nh, NP, gate, info)


def gate_fit_many(kind, items, gate, *, device="cpu", C=0.01, perf=None):
    """gate_fit for SEVERAL refits of one kind at once (adaptive.refit_stack_episodes, 10-29): items
    = [dict(P, N, NP, name, layer, concept)]. Each refit makes exactly gate_fit's draws (its own
    generator, seeded from its name), CV split and gate; for the rlobf kinds (with
    refit_batched_rlobf) the CV-fold + final fits of ALL refits train as one stacked run
    (_fit_rlobf_groups), equal to the per-refit stacked run up to float reassociation. Other kinds,
    or a failing stacked run, fall back to gate_fit per refit. Returns [(monitor or None, info)]."""

    def one(it):
        return gate_fit(kind, it["P"], it["N"], it["NP"], gate, name=it["name"], layer=it["layer"],
                        concept=it["concept"], device=device, C=C, perf=perf)

    if (len(items) < 2 or kind not in RLOBF_KINDS
            or not (perf and perf.batched_rlobf)):
        return [one(it) for it in items]
    dev = torch.device(device)
    k = max(2, gate.cv_folds or 5)
    prep = []
    for it in items:  # gate_fit's draws, in its order, per refit
        g = name_generator(it["name"])
        P, N, NP = (_to(x, device) for x in (it["P"], it["N"], it["NP"]))
        Nf, Nh, nh = _holdout_negatives(N, g)
        perm = torch.randperm(_n(P), generator=g)
        outs, keeps = _fold_masks(perm, k, _n(P))
        keeps.append(torch.ones(_n(P), dtype=torch.bool))
        prep.append({"it": it, "g": g, "P": P, "NP": NP, "Nf": Nf, "Nh": Nh, "nh": nh,
                     "outs": outs, "keeps": keeps,
                     "info": {"kind": kind, "n_pos": _n(P), "n_neg": _n(N)}})
    try:
        nets = _fit_rlobf_groups(kind, [(p["P"], p["Nf"], p["keeps"], p["g"]) for p in prep], dev)
    except RuntimeError:
        return [one(it) for it in items]
    res = []
    for p, ns in zip(prep, nets, strict=True):  # gate_fit's evaluation and gate, per refit
        it = p["it"]
        mons = [LitTokenMonitor(kind, it["name"], it["layer"], it["concept"], n_) for n_ in ns]
        acc = _score_folds([0.0, 0, 0, 0], mons[:-1], p["outs"], p["P"], p["Nh"], p["nh"], gate)
        res.append(_calibrate_and_gate(mons[-1], acc, p["Nh"], p["NP"], gate, p["info"]))
    return res
