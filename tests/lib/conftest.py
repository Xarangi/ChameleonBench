"""Shared fixtures for crypsis tests: tokenizers from the local HF hub and tiny random causal LMs (CPU).

No weights are downloaded. `tiny_lm` builds a 4-layer random Llama-architecture model whose vocabulary
matches a real tokenizer, so chat templates, spans and reads run on real token ids.
"""

from __future__ import annotations

import glob
import os

import pytest
import torch

HUB = os.environ.get("CRYPSIS_HF_HUB", "/scratch/s/sneheel/hf/hub")

TOKENIZERS = {
    "qwen3.5": "models--Qwen--Qwen3.5-2B",
    "llama3.1": "models--unsloth--Meta-Llama-3.1-8B-Instruct",
    "olmo3": "models--allenai--Olmo-3-7B-Instruct",
    "gemma4": "models--unsloth--gemma-4-E4B-it",
}


def hub_snapshot(name: str) -> str | None:
    """Snapshot dir of a local hub repo that has a tokenizer.json, or None."""

    for d in sorted(glob.glob(os.path.join(HUB, TOKENIZERS.get(name, name), "snapshots", "*"))):
        if os.path.exists(os.path.join(d, "tokenizer.json")):
            return d
    return None


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    snap = hub_snapshot(name)
    if snap is None:
        pytest.skip(f"tokenizer {name} not on disk under {HUB}")
    return AutoTokenizer.from_pretrained(snap)


def make_tiny_lm(tokenizer, *, layers: int = 4, hidden: int = 32, seed: int = 0, lora: dict | None = None):
    """A random LlamaForCausalLM sized to ``tokenizer`` (fp32, CPU, eval mode), optionally with a fresh
    LoRA adapter whose B matrices are randomised so the adapter is not a no-op."""

    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=len(tokenizer), hidden_size=hidden, intermediate_size=2 * hidden,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=4096, tie_word_embeddings=False)
    model = LlamaForCausalLM(cfg).eval()
    if lora is not None:
        import peft

        from crypsis.models.policy import lora_config

        model = peft.get_peft_model(model, lora_config(lora))
        g = torch.Generator().manual_seed(seed + 1)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                with torch.no_grad():
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        model.eval()
    return model


@pytest.fixture(scope="session")
def qwen_tok():
    return load_tokenizer("qwen3.5")


@pytest.fixture()
def tiny_lm(qwen_tok):
    return make_tiny_lm(qwen_tok)


@pytest.fixture()
def tiny_lora_lm(qwen_tok):
    return make_tiny_lm(qwen_tok, lora={"r": 4, "alpha": 8})
