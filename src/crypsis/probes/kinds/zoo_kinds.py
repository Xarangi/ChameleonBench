"""The probe zoo's kind names and default layer sets (32-layer models; a fit reads the layers it is given)."""

from __future__ import annotations

from crypsis.probes.kinds.spec import split_kind

TOKEN_KINDS = ("maxpool", "rollmax", "attnpool")
LIT_TOKEN_KINDS = ("rlobf_attn", "rlobf_attn_max", "rlobf_max", "gdm_rollattn",  # see bottom
                   "mck_attnlite", "mck_softmax", "mck_rollmean40")
TOKENS_ENS = ("nc_ens8_tok", "bailey_ens_tok", "bailey_ens_tok_max",  # token-level multi-layer
              # detrace e49f096 (12-05): in-range variants (trained band 8..26 only; ENS_LAYERS
              # "ens8in")
              "nc_ens8in_tok", "bailey_ensin_tok", "bailey_ensin_tok_max")
ALL_TOKEN_KINDS = (*TOKEN_KINDS, *LIT_TOKEN_KINDS, *TOKENS_ENS)
ENS_LAYERS = {"ens4": [8, 10, 12, 14], "ens8": [4, 6, 8, 10, 12, 14, 16, 18],
              # FINAL v2 (10-15e): a DEEP 4-layer ensemble (train kind; avoids the held-out single
              # layers 20 / 24 / 28 / 30) and a depth-SPREAD 5-layer ensemble scored by the MEDIAN
              # of the per-layer probabilities = a majority vote of per-layer linear probes, after
              # the multi-layer "activation delta" detectors of arXiv 2602.00750 (layers
              # 0/7/15/23/31 of 32, majority / all agree; ours 4..28: the ends are near-lexical /
              # next-token).
              "ensdeep4": [16, 18, 22, 26], "spread5": [4, 10, 16, 22, 28],
              # detrace e49f096 (12-05, user): the same ensembles restricted to the trained band
              # 8..26. ens8 / spread5 / the token ensembles include layers 4, 6 or 28+, which read
              # input / output tokens.
              "ens8in": [8, 10, 12, 14, 16, 18, 22, 26], "spread5in": [8, 12, 17, 21, 26]}
ENS_KINDS = ("ens4_linear", "ens8_linear", "ens4_mlp", "ens8_mlp", "ensdeep4_linear",
             "spread5_linear", "ens8in_linear", "ens8in_mlp", "spread5in_linear")
NC_TOK_KINDS = ("nc_ens8_tok", "nc_ens8in_tok")  # Neural-Chameleons token-ensemble optimiser
ZOO_KINDS = ("meandiff", *TOKEN_KINDS, *ENS_KINDS, *LIT_TOKEN_KINDS, *TOKENS_ENS)
TOPK_FRAC, ROLL_WIN, ATTN_HEADS, STEPS = 0.05, 10, 4, 300
LIT_KINDS = ("rlobf_attn", "rlobf_attn_max", "rlobf_max", "gdm_rollattn")
RLOBF_KINDS = ("rlobf_attn", "rlobf_attn_max", "rlobf_max")
MCK_KINDS = ("mck_attnlite", "mck_softmax", "mck_rollmean40")
TOKENS_ENS_KINDS = TOKENS_ENS
TOK_KEEP = 32
TOKENS_ENS_LAYERS = {"nc_ens8_tok": ENS_LAYERS["ens8"],
                     "bailey_ens_tok": list(range(32))}
# bailey_ens_tok_max (10-15d): Bailey-style per-layer token probes, but the monitor fires if ANY
# layer does (max over layers of the per-layer token-mean scores) instead of the layer average,
# which hidden layers can outvote. Not in Bailey et al. Restricted to the band 4..28: with FORCED
# answer
# texts the first layers are near-lexical (a topic probe there reads the given tokens, which the
# policy cannot change) and the last ones are next-token specialised; under a max either end would
# decide the verdict for reasons unrelated to concept hiding (and the noisiest layer sets the
# threshold). Held-out eval layers 20 / 24 excluded as for bailey_ens_tok.
TOKENS_ENS_LAYERS["bailey_ens_tok_max"] = list(range(4, 29))
# detrace e49f096: the in-range (8..26) token ensembles
TOKENS_ENS_LAYERS["nc_ens8in_tok"] = ENS_LAYERS["ens8in"]
TOKENS_ENS_LAYERS["bailey_ensin_tok"] = list(range(8, 27))
TOKENS_ENS_LAYERS["bailey_ensin_tok_max"] = list(range(8, 27))


def kind_layers(kind: str, layer: int, depth_layers: dict | None = None) -> list[int]:
    """Absolute layers of `kind` placed at `layer`: "fam@L" -> [L]; multi-layer families -> their
    set from `depth_layers` (default: the 32-layer ENS_LAYERS / TOKENS_ENS_LAYERS; the caller
    resolves them for its model, crypsis.models.depth); others -> [layer]. No global state."""

    kind, Lo = split_kind(kind)
    if Lo is not None:
        if kind in ENS_KINDS or kind in TOKENS_ENS:
            raise ValueError(f"{kind}@{Lo}: multi-layer kinds have fixed layers")
        return [Lo]
    if kind in TOKENS_ENS:
        return list((depth_layers or TOKENS_ENS_LAYERS)[kind])
    if kind in ENS_KINDS:
        return list((depth_layers or ENS_LAYERS)[kind.split("_")[0]])
    return [layer]
