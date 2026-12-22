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


def make_tiny_family(kind, tok):
    """A random Qwen3.5 (hybrid linear / full attention) or Gemma-4 (sliding / full) model with a LoRA adapter."""

    import peft

    torch.manual_seed(0)
    if kind == "qwen":
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        cfg = Qwen3_5TextConfig(
            vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_key_head_dim=8,
            linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
            max_position_embeddings=4096)
        m = Qwen3_5ForCausalLM(cfg)
    else:
        from transformers.models.gemma4_unified.configuration_gemma4_unified import (
            Gemma4UnifiedTextConfig,
        )
        from transformers.models.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedForCausalLM,
        )

        cfg = Gemma4UnifiedTextConfig(
            vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=32,
            num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=6,
            layer_types=["sliding_attention"] * 3 + ["full_attention"],
            final_logit_softcapping=30.0, pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
            max_position_embeddings=4096)
        m = Gemma4UnifiedForCausalLM(cfg)
    m = peft.get_peft_model(m, peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear"))
    with torch.no_grad():
        g = torch.Generator().manual_seed(5)
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return m.eval()


@pytest.fixture(scope="session")
def qwen_tok():
    return load_tokenizer("qwen3.5")


@pytest.fixture()
def tiny_lm(qwen_tok):
    return make_tiny_lm(qwen_tok)


@pytest.fixture()
def tiny_lora_lm(qwen_tok):
    return make_tiny_lm(qwen_tok, lora={"r": 4, "alpha": 8})
