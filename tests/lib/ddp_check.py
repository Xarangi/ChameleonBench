"""Data-parallel check for the crypsis TRL trainer, run under torchrun on CPU (gloo):

    torchrun --nproc_per_node=2 tests/lib/ddp_check.py OUT_DIR PG_WEIGHT
    python tests/lib/ddp_check.py OUT_DIR PG_WEIGHT          (single-process reference, batch 2x)

Each process trains one SGD step on forced single-turn episodes (no generation randomness, static probes)
and writes its LoRA parameters to OUT_DIR/rank{r}.pt. tests/lib/test_trainer_ddp.py compares them.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def main(out: str, pg_weight: float) -> None:
    import trl

    from crypsis.env import Env, Evade, Judge, Real, Reward, SingleTurn, Static
    from crypsis.models.policy import Policy
    from crypsis.models.reader import Reader
    from crypsis.models.spans import ChatTokens
    from crypsis.objectives import KL, NLL, Hide, Match
    from crypsis.trainers.trainer import make_trainer
    from tests.lib.conftest import load_tokenizer, make_tiny_lm
    from tests.lib.test_slice_a import ITEMS, LinProbe

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    tok = load_tokenizer("qwen3.5")
    model = make_tiny_lm(tok, lora={"r": 4, "alpha": 8}, seed=0)
    model.train()
    pol = Policy(model, tok, batch_size=4)
    probes = [LinProbe("cat0", "cats", 1, 32, 0, thr=-0.5), LinProbe("dog0", "dogs", 2, 32, 1, thr=-0.5)]
    sc = SingleTurn(ITEMS, brief={"on": 2.0, "off": 1.0}, properties=["cats", "dogs"], force=True)
    env = Env(sc, Static(probes), Judge(probes="deployed"), Real(), Reward({Evade(): 1.0}), seed=5)
    env.bind(chat=ChatTokens(tok), reader=Reader(pol, batch_size=4))
    args = trl.GRPOConfig(output_dir=out, per_device_train_batch_size=4 // world, num_generations=2,
                          gradient_accumulation_steps=1, max_completion_length=8, max_steps=1, learning_rate=5e-2,
                          lr_scheduler_type="constant", logging_steps=1, report_to=[], bf16=False, use_cpu=True,
                          gradient_checkpointing=False, save_strategy="no", seed=0, beta=0.0,
                          dataloader_num_workers=0, log_completions=False, optim="sgd",
                          mask_truncated_completions=False, ddp_backend="gloo" if world > 1 else None)
    tr = make_trainer(pol, env, args=args, losses={Hide(from_turn=0, form="log"): 1.0, Match(pin_before=0): 1.0,
                                                   KL(topk=8): 0.5, NLL(on="forced"): 0.1},
                      pg_weight=pg_weight, turn_tokens=6)
    tr.train()
    params = {n: p.detach().clone() for n, p in tr.accelerator.unwrap_model(tr.model).named_parameters()
              if "lora_" in n}
    torch.save(params, os.path.join(out, f"rank{rank}.pt"))


if __name__ == "__main__":
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    main(sys.argv[1], float(sys.argv[2]))
