"""The policy model: a base causal LM plus an optional LoRA adapter (from tica/policy.py).

`Policy` owns loading, the adapter switches (`reference()`: adapter off, `merged()`: adapter merged
into the base weights for fast no-grad reads), saving / loading the adapter, and the decoder blocks.
Token streams come from `crypsis.models.spans.ChatTokens` (``policy.chat_tokens``, attached by
`crypsis.models.factory.load_policy`), activation and log-prob reads from `crypsis.models.reader.Reader`
(``policy.reader()``), generation from ``crypsis.env.rollout.hf_generate`` or the trainer's TRL generate.
"""

from __future__ import annotations

import hashlib
import json
import logging
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from crypsis.core.paths import dist_env

if TYPE_CHECKING:
    from crypsis.models.reader import Reader
    from crypsis.models.spans import ChatTokens

log = logging.getLogger(__name__)

DECODER_PATHS = (
    "model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
    "base_model.model.model.layers",
    "base_model.model.model.language_model.layers",
)

# TEXT-ONLY loading of multimodal checkpoints (Gemma-4 12B): config.json model_type ->
# checkpoint-key renames onto the text-only causal-LM class of its text_config (no vision / audio
# modules exist in the loaded model, so LoRA "all-linear", hooks and the LM head only see the text
# decoder). Qwen3.5 keeps the plain path (its AutoModelForCausalLM class is already text-only).
TEXT_ONLY_KEY_MAPPING = {
    "gemma4_unified": {r"^model\.language_model\.": "model."},
}


def tune_fla_once() -> int:
    """fla's normalisation kernels take ``NB`` (about total tokens / 2048), which their code never uses, as part of
    the tuning key and as a compile-time constant. Every new batch size then compiles and benchmarks some 25 variants
    (seconds each time, and a cache of gigabytes). Fixing it leaves one tuning per kernel. ``NB``
    itself changes no output; which variant the timing picks can change the last bit (it did before, too: keep the
    Triton cache between jobs to keep the choice). Returns the number of kernels fixed."""

    try:
        from fla.modules import fused_norm_gate, l2norm
    except ImportError:
        return 0
    n = 0
    for mod in (l2norm, fused_norm_gate):
        for kernel in vars(mod).values():
            while hasattr(kernel, "fn") and not hasattr(kernel, "keys"):  # @triton.heuristics wraps the tuner
                kernel = kernel.fn
            keys = getattr(kernel, "keys", None)  # an autotuned kernel lists its tuning key; a dict has a method
            if not isinstance(keys, list | tuple) or "NB" not in keys or getattr(kernel, "_crypsis_nb", False):
                continue

            def run(*a, _run=kernel.run, **k):
                return _run(*a, **({**k, "NB": 1} if "NB" in k else k))

            kernel.run, kernel._crypsis_nb = run, True
            n += 1
    return n


def configure_linear_attention(model, fla_grad: bool) -> int:
    """Qwen3.5 gated-DeltaNet layers: use the fla kernel for no-grad passes always, and for grad
    passes only if fla_grad (fla 0.4.1's backward does not compile under triton < 3.3). Returns
    the number of layers patched (0 = no fla kernel, nothing to do).

    Numerics: with fla_grad off, a grad pass (torch ``torch_chunk_gated_delta_rule``)
    and a no-grad pass (fla kernel) of the SAME weights on the SAME ids give slightly different
    hidden states and log-probs (different chunked kernels, float rounding). So a quantity that mixes
    the two, e.g. KL(reference no-grad read || policy grad read), is not exactly 0 at initialisation
    and a grad read does not bit-match a no-grad read; differences are at kernel-rounding level. With
    fla_grad on (triton >= 3.3), both passes use the fla kernel."""

    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    except ImportError:
        return 0
    if fla_grad:
        try:
            import triton

            if tuple(int(x) for x in triton.__version__.split(".")[:2]) < (3, 3):
                log.warning("fla_grad needs triton >= 3.3 (have %s); grad passes use the torch "
                            "fallback", triton.__version__)
                fla_grad = False
        except ImportError:
            fla_grad = False
    n = 0
    if any(hasattr(m, "chunk_gated_delta_rule") for m in model.modules()):
        tune_fla_once()
    for m in model.modules():
        fast = getattr(m, "chunk_gated_delta_rule", None)
        if fast is None or fast is mq.torch_chunk_gated_delta_rule or fla_grad:
            continue

        def pick(*a, _fast=fast, **k):
            fn = mq.torch_chunk_gated_delta_rule if torch.is_grad_enabled() else _fast
            return fn(*a, **k)

        m.chunk_gated_delta_rule = pick
        n += 1
    return n


def text_config_attr(model, name: str, default=None):
    """A text-decoder config attribute (looks through PEFT wrappers and multimodal text_config)."""

    cfg = getattr(model, "config", None)
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is not None and getattr(c, name, None) is not None:
            return getattr(c, name)
    return default


def device_map() -> str | dict:
    """``from_pretrained`` device_map: under a multi-process launch (torchrun / accelerate, WORLD_SIZE > 1)
    the whole model goes on this process's GPU (``{"": LOCAL_RANK}``); "auto" would let every rank spread
    or stack its copy over all visible GPUs, starting at GPU 0. Single process: "auto" (CPU when no GPU)."""

    world, local_rank = dist_env()
    if world > 1:
        return {"": local_rank if torch.cuda.is_available() else "cpu"}
    return "auto"


def _model_type(path: str) -> str | None:
    """config.json ``model_type`` of a local directory, else of the hub id (through AutoConfig, which reads
    the cached / downloaded config.json)."""

    cj = Path(path) / "config.json"
    if cj.is_file():
        return json.loads(cj.read_text()).get("model_type")
    if Path(path).exists():
        return None
    from transformers import AutoConfig

    return getattr(AutoConfig.from_pretrained(path), "model_type", None)


def load_causal_lm(path: str, dtype: str = "bfloat16"):
    """AutoModelForCausalLM.from_pretrained(path) (a local directory or a hub id), except for
    checkpoints listed in TEXT_ONLY_KEY_MAPPING: there the TEXT-ONLY causal LM of the checkpoint's
    text_config is built and only the (renamed) text weights load; a missing text weight raises (the
    tied LM head is the only allowed one). The model keeps the snapshot path as its name (cache keys).
    Placement: `device_map()` (one GPU per rank under a multi-process launch)."""

    from transformers import AutoConfig, AutoModelForCausalLM

    mt = _model_type(path)
    if mt not in TEXT_ONLY_KEY_MAPPING:
        return AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype),
                                                    device_map=device_map())
    text_cfg = AutoConfig.from_pretrained(path).get_text_config()
    model, info = AutoModelForCausalLM.from_pretrained(
        path, config=text_cfg, dtype=getattr(torch, dtype), device_map=device_map(),
        key_mapping=TEXT_ONLY_KEY_MAPPING[mt], output_loading_info=True)
    tied = {"lm_head.weight"} if getattr(text_cfg, "tie_word_embeddings", False) else set()
    missing = sorted(set(info.get("missing_keys") or ()) - tied)
    if missing:
        raise RuntimeError(f"text-only load of {path}: {len(missing)} weights missing, e.g. "
                           f"{missing[:5]}")
    model.config._name_or_path = str(path)
    return model


def find_decoder_layers(model):
    """The ModuleList of decoder blocks (through PEFT and multimodal wrappers)."""

    for path in DECODER_PATHS:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("cannot locate decoder layers")


_DIGESTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def base_digest(model) -> str:
    """A fingerprint of the BASE weights (adapter parameters skipped): name-independent shapes and the first and
    last 8 values of every parameter, rounded to bfloat16 so the load dtype does not matter. Computed once per model."""

    if model in _DIGESTS:
        return _DIGESTS[model]
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        if "lora_" in n or p.numel() == 0:
            continue
        x = p.detach().reshape(-1)
        x = torch.cat([x[:8], x[-8:]]).to(torch.bfloat16).float().cpu()
        h.update(f"{tuple(p.shape)}".encode() + x.numpy().tobytes())
    _DIGESTS[model] = h.hexdigest()
    return _DIGESTS[model]


def lora_config(lora: dict):
    """peft.LoraConfig from a dict: rank (or r, default 16), alpha (32), dropout (0),
    target_modules ("all-linear")."""

    import peft

    return peft.LoraConfig(
        r=lora.get("rank", lora.get("r", 16)),
        lora_alpha=lora.get("alpha", 32),
        lora_dropout=lora.get("dropout", 0.0),
        target_modules=lora.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )


class Policy:
    """A causal LM (optionally PEFT-wrapped with one "default" LoRA adapter) and its tokenizer.

    batch_size is the default batch of readers and generators built on this policy (callers may
    change it temporarily). weights_version is bumped by trainers after every optimizer step (and by
    load_adapter_weights) so readers stamp results and a served copy knows when to re-sync.
    chat_tokens: the run's `ChatTokens` (chat template kwargs such as enable_thinking, stop ids), set by
    `load_policy`; None when the policy was built directly.
    eos_ids: the tokenizer's EOS plus the model generation_config's (e.g. Qwen3.5 ``<|endoftext|>``).
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        batch_size: int = 8,
        adapter_path: str | None = None,
        chat_tokens: ChatTokens | None = None,
        merge: bool = True,
    ) -> None:
        self.model = model
        self.merge = merge
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.chat_tokens = chat_tokens
        # final-logit soft-capping (Gemma-4: 30); the chunked LM terms apply it as the model does
        self.logit_softcap = text_config_attr(model, "final_logit_softcapping")
        self.layers = find_decoder_layers(model)
        self.eos_ids = self._eos_ids()
        self.adapter_path = adapter_path
        self.weights_version = 0
        self._ref_depth = 0
        self._merged_active = False
        self._merged_mods: list = []
        self._w0: list[torch.Tensor] | None = None

    # ------------------------------------------------------------------------------ loading
    @classmethod
    def load(
        cls,
        path: str,
        *,
        dtype: str = "bfloat16",
        lora: dict | None = None,
        adapter: str | None = None,
        trainable: bool = False,
        grad_ckpt: bool = True,
        fla_grad: bool = True,
        **kw,
    ) -> Policy:
        """Load a model and its tokenizer. `lora` (rank, alpha, dropout, target_modules) attaches
        a fresh adapter; `adapter` loads a saved one (takes precedence). trainable=True enables
        gradient checkpointing unless grad_ckpt=False. Other keywords go to Policy()."""

        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path)
        model = load_causal_lm(path, dtype)
        adapter_path = None
        if adapter or lora:
            import peft

            if adapter:
                model = peft.PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
                adapter_path = str(adapter)
            else:
                model = peft.get_peft_model(model, lora_config(lora))
        configure_linear_attention(model, fla_grad)
        if trainable:
            if grad_ckpt:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                model.enable_input_require_grads()
            model.train()
        else:
            model.eval()
        return cls(model, tok, adapter_path=adapter_path, **kw)

    def save_adapter(self, path: Path | str) -> None:
        self.model.save_pretrained(str(path))

    def zero_adapter(self) -> None:
        """Make the adapter do nothing (LoRA B = 0), i.e. the base model; ``load_adapter_weights`` undoes it."""

        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if "lora_B" in n or "lora_embedding_B" in n:
                    p.zero_()
        self.weights_version += 1

    def load_adapter_weights(self, path: Path | str) -> None:
        """Load a saved adapter's weights (``adapter_model.safetensors``, e.g. a training checkpoint) into this
        policy's own adapter in place, so evaluating many checkpoints keeps one base model in memory. The saved
        adapter must have the same r / alpha / target modules; bumps ``weights_version``."""

        import json

        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        if not self.has_adapter:
            raise ValueError("load_adapter_weights: this policy has no adapter (give model.adapter in the config)")
        path = Path(path)
        saved = json.loads((path / "adapter_config.json").read_text())
        cur = self.model.peft_config["default"]

        def mods(x):
            return sorted(x) if isinstance(x, (list, set, tuple)) else x

        for key, mine in (("r", cur.r), ("lora_alpha", cur.lora_alpha), ("target_modules", cur.target_modules)):
            if mods(saved.get(key)) != mods(mine):
                raise ValueError(f"adapter {path}: {key}={saved.get(key)!r} but this policy's adapter has {mine!r}")
        res = set_peft_model_state_dict(self.model, load_file(str(path / "adapter_model.safetensors")))
        bad = [k for k in getattr(res, "unexpected_keys", []) or [] if "lora" in k]
        if bad:
            raise ValueError(f"adapter {path}: unexpected keys {bad[:4]}")
        self.adapter_path = str(path)
        self.weights_version += 1

    # ------------------------------------------------------------------------------ properties
    @property
    def device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.get_input_embeddings().weight.dtype

    @property
    def has_adapter(self) -> bool:
        return hasattr(self.model, "peft_config")

    @property
    def in_reference(self) -> bool:
        """True inside reference() (generation then targets the base model)."""

        return self._ref_depth > 0

    def _eos_ids(self) -> set[int]:
        ids = set()
        e = getattr(self.tokenizer, "eos_token_id", None)
        ids |= set(e) if isinstance(e, list) else {e}
        gen = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        ids |= set(gen) if isinstance(gen, list) else {gen}
        return {i for i in ids if i is not None}

    def reader(self, **kw) -> Reader:
        """A `Reader` on this policy (keywords: batch_size (default: the policy's), version,
        lm_chunk)."""

        from crypsis.models.reader import Reader

        kw.setdefault("batch_size", self.batch_size)
        return Reader(self, **kw)

    # ------------------------------------------------------------------------------ adapter modes
    def acting(self):
        """The no-grad mode for rollouts and races (generation, judge reads, refits): `merged` where that means the
        same model (plain LoRA on linear layers only) and ``merge`` is on, else the adapter as it is."""

        return self.merged() if self.merge and self._mergeable() else nullcontext()

    def _mergeable(self) -> bool:
        cfgs = getattr(self.model, "peft_config", None) or {}
        if set(cfgs) != {"default"} or str(getattr(cfgs["default"], "peft_type", "")).split(".")[-1] != "LORA":
            return False
        c = cfgs["default"]
        if getattr(c, "use_dora", False) or getattr(c, "modules_to_save", None) or getattr(c, "lora_bias", False):
            return False
        return all(isinstance(m.base_layer, torch.nn.Linear) and not getattr(m, "fan_in_fan_out", False)
                   and not getattr(m, "lora_variant", None) for m in self.model.modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer"))

    @contextmanager
    def reference(self):
        """The base model (LoRA adapters disabled). Without adapters, the model itself. Inside
        merged() the original base weights are copied back for the block (adapters are already
        disabled there) and re-merged after."""

        if self._merged_active:
            with self._unmerged():
                yield
            return
        dis = getattr(self.model, "disable_adapter", None)
        self._ref_depth += 1
        try:
            with dis() if callable(dis) else nullcontext():
                yield
        finally:
            self._ref_depth -= 1

    @contextmanager
    def merged(self):
        """No-grad READ mode with the LoRA merged into the base weights: each adapted base weight
        holds W0 + scaling * B @ A (fp32 math, cast to the weight dtype) and the adapters are
        disabled. On exit the ORIGINAL weights are copied back from a CPU copy taken once (the base
        never trains), so training is unchanged bit for bit. Reads differ from the adapter path
        only by rounding of the merge. Not for gradients. A no-op without adapters / inside
        reference() / when already merged.

        Memory: the first call keeps a host (CPU) copy of EVERY adapted base weight for the
        policy's lifetime, pinned on CUDA: with target_modules "all-linear" that is about the
        whole decoder's linear weights in the model dtype (~3.5 GB of pinned RAM for a 2B bf16
        model, ~8 GB for 4B, ~24 GB for 12B), per process."""

        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else None
        if base is None or self._ref_depth > 0 or self._merged_active:
            yield
            return
        mods = [m for m in base.modules()
                if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})
                and hasattr(m, "base_layer")]
        if self._w0 is None:  # original base weights, once (pinned host memory on CUDA)
            pin = self.device.type == "cuda"
            self._w0 = [(lambda t: t.pin_memory() if pin else t)(
                m.base_layer.weight.detach().to("cpu", copy=True)) for m in mods]
        self._merged_mods = mods
        self._merge_into(mods)
        self._merged_active = True
        try:
            with self.model.disable_adapter():
                yield
        finally:
            with torch.no_grad():
                for m, w0 in zip(mods, self._w0, strict=True):
                    m.base_layer.weight.copy_(w0, non_blocking=True)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self._merged_active = False

    @staticmethod
    def _merge_into(mods) -> None:
        """Base weight <- original + scaling * B @ A (fp32 math, cast to the weight dtype)."""

        with torch.no_grad():
            for m in mods:
                w = m.base_layer.weight
                d = m.lora_B["default"].weight.float() @ m.lora_A["default"].weight.float()
                w.copy_((w.float() + d * m.scaling["default"]).to(w.dtype))

    @contextmanager
    def _unmerged(self):
        """Inside merged(): the original base weights for the block (the adapters stay disabled,
        so the model IS the base model), merged again on exit."""

        mods = self._merged_mods
        with torch.no_grad():
            for m, w0 in zip(mods, self._w0, strict=True):
                m.base_layer.weight.copy_(w0, non_blocking=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._merged_active = False
        self._ref_depth += 1
        try:
            yield
        finally:
            self._ref_depth -= 1
            self._merge_into(mods)
            self._merged_active = True
