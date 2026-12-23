"""The model factory node (``model:``): ``load_policy`` loads a base model (+ a fresh or saved
LoRA adapter) as a `Policy` and attaches the `ChatTokens` built from the top-level ``chat:`` section.

It is a heavy factory: ``check`` returns a placeholder without loading. The input hash is the hub revision when
one is given, else the content hash of the model directory (cached by path, size and mtime).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

from crypsis.config.build import factory


@dataclass
class LoRA:
    """A fresh LoRA adapter (peft.LoraConfig r / lora_alpha / lora_dropout / target_modules), or a saved one
    when ``path`` is set (its own shape is used, and ``r`` / ``alpha`` must state it)."""

    r: int = 16
    alpha: int = 32
    dropout: float = 0.0
    targets: str | list[str] = "all-linear"
    path: str | None = None

    def as_dict(self) -> dict:
        return {"r": self.r, "alpha": self.alpha, "dropout": self.dropout, "target_modules": self.targets}


def _digest(kw: dict) -> str | None:
    from crypsis.data.factories import file_hash
    from crypsis.runs.manifest import model_hash

    if kw.get("revision"):
        base = f"revision:{kw['revision']}"
    elif Path(kw["base"]).exists():
        base = file_hash(kw["base"])
    else:  # an unpinned hub id: the commit the local cache resolves it to
        sha = model_hash(kw["base"])["hash"]
        base = f"revision:{sha}" if sha else None
        warnings.warn(f"model.base {kw['base']!r} has no `revision`: "
                      + (f"this run used {sha}; set it to pin the weights" if sha else
                         "its weights are not identified in the recipe hash"), stacklevel=2)
    ad = getattr(kw.get("adapter"), "path", None)  # a saved adapter's weights are part of the recipe
    if ad is None or not Path(ad).is_dir():
        return base if ad is None else f"{base}+adapter:{ad}"
    from crypsis.runs.manifest import dir_hash

    return f"{base}+adapter:{dir_hash(ad)}"


def _snapshot(base: str, revision: str) -> str:
    """The local directory of a hub model at ``revision``. Offline, the cached snapshot of that revision is used
    even when the cache lacks the hub's own metadata (a snapshot copied between clusters)."""

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import OfflineModeIsEnabled

    try:
        return snapshot_download(base, revision=revision)
    except (OfflineModeIsEnabled, ConnectionError):
        return snapshot_download(base, revision=revision, local_files_only=True)


def model_depth(base: str, revision: str | None = None) -> int:
    """The number of layers of a model (a local directory, or a hub id at ``revision``), from its config.json
    alone; a multimodal config's text decoder."""

    path = Path(base) / "config.json"
    if not Path(base).is_dir():
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import OfflineModeIsEnabled

        try:
            path = hf_hub_download(base, "config.json", revision=revision)
        except (OfflineModeIsEnabled, ConnectionError):
            path = hf_hub_download(base, "config.json", revision=revision, local_files_only=True)
    cfg = json.loads(Path(path).read_text())
    n = cfg.get("num_hidden_layers") or (cfg.get("text_config") or {}).get("num_hidden_layers")
    if not n:
        raise ValueError(f"{base}: config.json has no num_hidden_layers")
    return int(n)


@factory(heavy=True, path_arg="base", digest=_digest)
def load_policy(base: str, revision: str | None = None, dtype: str = "bfloat16", adapter: LoRA | None = None,
                trainable: bool = False, grad_ckpt: bool = True, fla_grad: bool = True, merge: bool = True,
                chat: dict | None = None):
    """A `Policy` over ``base`` (a local directory or a hub id at ``revision``), with ``policy.chat_tokens``.
    ``fla_grad``: Qwen3.5's linear attention uses the fla kernel in gradient passes too, as the research runs did
    (needs triton >= 3.3, else the slower torch code, which takes far more memory).
    ``merge``: generate, judge and fit probes with the LoRA merged into the weights (`Policy.merged`), which is faster;
    training reads always go through the adapter, so the two differ by the rounding of the merge. It keeps a copy of
    the adapted weights in CPU memory (about 3.5 GB at 2B, 8 GB at 4B).
    ``chat``: the run's chat section; ``template_kwargs`` (e.g. ``enable_thinking``) go to every chat-template
    call, and the response stop ids are ``chat.stop_ids`` plus the policy's EOS ids (tokenizer and
    generation_config, e.g. Qwen3.5 ``<|endoftext|>``)."""

    from crypsis.models.policy import Policy
    from crypsis.models.spans import ChatTokens

    path = base
    if revision and not Path(base).is_dir():
        path = _snapshot(base, revision)
    chat = dict(chat or {})
    tk = dict(chat.get("template_kwargs") or {})
    if adapter is not None and adapter.path is not None and (Path(adapter.path) / "adapter_config.json").is_file():
        saved = json.loads((Path(adapter.path) / "adapter_config.json").read_text())
        if (saved["r"], saved["lora_alpha"]) != (adapter.r, adapter.alpha):
            raise ValueError(f"model.adapter: r={adapter.r}, alpha={adapter.alpha}, but the adapter at "
                             f"{adapter.path} has r={saved['r']}, alpha={saved['lora_alpha']}: write those")
    lora = adapter.as_dict() if adapter is not None and adapter.path is None else None
    pol = Policy.load(str(path), dtype=dtype, lora=lora, adapter=adapter.path if adapter is not None else None,
                      trainable=trainable, grad_ckpt=grad_ckpt, fla_grad=fla_grad, merge=merge)
    stops = tuple(dict.fromkeys((*(chat.get("stop_ids") or ()), *sorted(pol.eos_ids))))
    pol.chat_tokens = ChatTokens(pol.tokenizer, template_kwargs=tk, stop_ids=stops,
                                 gen_prefix=str(chat.get("gen_prefix") or ""))
    return pol


__all__ = ["LoRA", "load_policy", "model_depth"]
