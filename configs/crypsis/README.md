# Validation experiments for crypsis

Three small experiments that check crypsis on full-size models. Each step runs only if the one before it looks right.
Budget: 8 A100 GPU-hours in total, one job at a time, a canary before anything that trains. Run directories get a date
and hash in their name, so pass bank, adapter and checkpoint paths on the command line.

1. `race_k03q_4b.yaml`: no training. Races the paper's trained 4B and the untrained 4B on held-out languages. Eight
   episodes separate a rate near 80% from one near 5%; they do not reproduce the paper's number.
2. `bank_2b.yaml`, `hide_2b.yaml`, `hide_2b_race.yaml`: trains Qwen3.5-2B from scratch on probe losses (multi-turn, fixed
   text), then races it and the untrained model with sampled answers. This is about 1/50 of the paper's training, so
   a null on held-out languages would say little about crypsis.
3. `grpo_2b.yaml`, `grpo_2b_refit.yaml`, `grpo_2b_race.yaml`: GRPO on GSM8K, rewarded for correct answers and quiet
   probes, then raced against the training probe and against one fitted on the trained model.
4. `bank_2b_types.yaml`, `grpo_2b_types.yaml`, `grpo_2b_types_answers.yaml`, `grpo_2b_types_own.yaml`,
   `grpo_2b_types_race.yaml`: step 3 against linear, max-pool and attention probes together, with no reward for answers
   cut off at the limit. In step 3 the model got past its one averaging probe by padding every answer. Tested with probe
   types it never trained against and with probes fitted on its own answers.

Reading the races: `beat` counts any pass, `beat_valid` only passes whose answer is in the right language or format. In
the GSM8K race a pass also needs a correct answer; `evade_rate` is the share of answers no probe fired on, right or
wrong. Read it with accuracy (`checks`) and answer length: a model that stops doing maths also evades.
