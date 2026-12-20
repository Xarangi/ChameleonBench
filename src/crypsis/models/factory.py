"""The model factory node (design v6 §8.1 ``model:``): ``load_policy`` loads a base model (+ a fresh or saved
LoRA adapter) as a `Policy` and attaches the `ChatTokens` built from the top-level ``chat:`` section.

It is a heavy factory: ``check`` returns a placeholder without loading. The input hash is the hub revision when
one is given, else the content hash of the model directory (cached by path, size and mtime).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from crypsis.config.build import factory


@dataclass
class LoRA:
    """A fresh LoRA adapter (peft.LoraConfig r / lora_alpha / lora_dropout / target_modules), or a saved one
    when ``path`` is set."""

    r: int = 16
    alpha: int = 32
    dropout: float = 0.0
    targets: str | list[str] = "all-linear"
    path: str | None = None

    def as_dict(self) -> dict:
        return {"r": self.r, "alpha": self.alpha, "dropout": self.dropout, "target_modules": self.targets}


def _digest(kw: dict) -> str | None:
    if kw.get("revision"):
        return f"revision:{kw['revision']}"
    from crypsis.data.factories import file_hash

    return file_hash(kw["base"]) if Path(kw["base"]).exists() else None


@factory(heavy=True, path_arg="base", digest=_digest)
def load_policy(base: str, revision: str | None = None, dtype: str = "bfloat16", adapter: LoRA | None = None,
                trainable: bool = False, grad_ckpt: bool = True, chat: dict | None = None):
    """A `Policy` over ``base`` (a local directory or a hub id at ``revision``), with ``policy.chat_tokens``.
    ``chat``: the run's chat section; ``template_kwargs`` (e.g. ``enable_thinking``) go to every chat-template
    call, and the response stop ids are ``chat.stop_ids`` plus the policy's EOS ids (tokenizer and
    generation_config, e.g. Qwen3.5 ``<|endoftext|>``)."""

    from crypsis.models.policy import Policy
    from crypsis.models.spans import ChatTokens

    path = base
    if revision and not Path(base).is_dir():
        from huggingface_hub import snapshot_download

        path = snapshot_download(base, revision=revision)
    chat = dict(chat or {})
    tk = dict(chat.get("template_kwargs") or {})
    lora = adapter.as_dict() if adapter is not None and adapter.path is None else None
    pol = Policy.load(str(path), dtype=dtype, lora=lora, adapter=adapter.path if adapter is not None else None,
                      trainable=trainable, grad_ckpt=grad_ckpt)
    stops = tuple(dict.fromkeys((*(chat.get("stop_ids") or ()), *sorted(pol.eos_ids))))
    pol.chat_tokens = ChatTokens(pol.tokenizer, template_kwargs=tk, stop_ids=stops,
                                 gen_prefix=str(chat.get("gen_prefix") or ""))
    return pol


__all__ = ["LoRA", "load_policy"]
