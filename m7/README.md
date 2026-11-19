# M7 — QLoRA support routing

```bash
python m7/train.py --steps 60 --output m7/results/run-01
python m7/prompt_baseline.py --run m7/results/run-01
```

Requires the same CUDA environment as M3 plus PEFT. This runnable implementation
uses PEFT directly; it does not claim an Unsloth measurement. Qwen3-0.6B is pinned
to the same revision as M3/M4, loaded in NF4 with double quantization and BF16 compute.
The base model's Apache-2.0 licence and model card should accompany redistribution.

The script saves fixed author-written synthetic train/validation/test splits,
baseline predictions, hyperparameters, loss per step, validation loss, training
time, peak PyTorch allocated memory and the adapter. Training masks prompt tokens
and updates LoRA on assistant answers only. It then loads the adapter from disk
with the original base revision and repeats the held-out test with identical decoding.
Run folders must be new, to prevent accidental overwrite.

This is a demonstration of learning internal ticket queue codes A17/B42/C93, not
a claim of improved general intelligence. Queue meanings are intentionally absent
from the prompt. The task could also be solved with a routing rule or a prompt
containing the mapping. There are only 24 training, 6 validation and 9 test cases;
three test cases are Italian. Do not tune against the test split. Production use
needs a larger independent real-world test set and comparison with those simpler
solutions. Adapter weights are a separate local artifact, not part of the course
presentation snapshot.

The second command evaluates the unchanged NF4 base with the queue meanings stated
in the system prompt. It saves a separate `prompt-baseline.json`, making the prompt
engineering alternative visible without retraining or changing the held-out cases.
