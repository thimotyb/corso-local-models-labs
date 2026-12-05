# M6 · Knowledge distillation

The labs follow the order of the course: a tiny next-token model first, then the
ticket routing benchmark, then two optional labs on real Gemma checkpoints.

## Lab · Distil a small next-token model

[Open the notebook](01_knowledge_distillation.ipynb). The lab trains a tiny
teacher and two smaller students on a synthetic next-token task. It uses
CUDA when available, falls back to CPU, and generates its data locally.
The saved execution uses an NVIDIA GeForce RTX 5060 Ti.

From the companion repository root:

```bash
python3 -m venv .venv-m6
source .venv-m6/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install notebook matplotlib
python -m notebook m6/
```

Open `01_knowledge_distillation.ipynb` and choose **Restart Kernel and Run All
Cells**. The first output shows which device was selected. For a CPU-only
setup, use `https://download.pytorch.org/whl/cpu` as the PyTorch index.

1. Read the synthetic ticket and the hard training label.
2. Train and freeze the larger teacher, then inspect its probability
   distribution at three temperatures.
3. Train the same small architecture twice, with the same initialization,
   prompts and labels. Add teacher probabilities to the second run.
4. Compare held-out loss, top-choice accuracy and agreement with the teacher.
   The bar chart compares the reference, teacher and two students on the same
   held-out ticket. Change temperature or the distillation weight and repeat.
5. Compare model size, single-ticket CPU latency and wrong top-queue counts.
   The final chart shows all three models. Use the supervised student as the
   same-size baseline for measuring the effect of distillation.

The output space is three routing tokens, so every teacher probability is
visible. For a causal LLM, the same distribution-matching idea applies across
completion token positions. The notebook also explains how to use teacher
completions as SFT data when only text outputs are available.

## Lab · Distil Qwen3.5-0.8B for ticket routing

From the repository root, use the CUDA environment from M3. Install PEFT
and cache the pinned models before running the standalone script.

```bash
python -m pip install peft==0.22.0
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
hf download google/gemma-4-E2B-it --revision 4742fe843cc01b9aed62122f6e0ddd13ea48b3d3

for setup in student-base qwen-hard qwen-soft gemma-soft; do
  python m6/benchmark_distiller.py --setup "$setup" \
    --output "m6/results/distillation/$setup.json" || break
done
```

- **Training inputs.** Both teachers score the 135 inputs in
  [distillation_transfer.json](distillation_transfer.json), built from 45
  independent messages and three surrounding message frames.
- **Hard targets.** Use the Qwen3.5 teacher's highest scoring allowed label
  and teach the Qwen3 student to emit that label followed by the stop token.
- **Soft targets.** Use the same loss plus KL divergence between the teacher
  and student distributions over the three allowed labels. Each teacher
  calculates its label scores from its own next-token logits. For a label
  with several tokens, sum their conditional log probabilities. Temperature
  2 softens the resulting class distribution. A hard-target weight of 0.5
  leaves the other half for the temperature-scaled KL term. The stop-token
  loss stays active in every training run.
- **Evaluation.** Keep all 120 original use case tickets out of training. Merge the
  LoRA updates into the BF16 student. As in the M4 memory comparison, time the warm, sequential
  requests from the formatted prompt to the decoded reply, then score exact
  label matches. Reload the merged student in a fresh process and sample additional device
  VRAM during model loading and warm inference, excluding the training peak.
- **Reading the output.** Compare `correct / tickets`, `hard_correct / 20`,
  `additional_peak_mib` and `median_label_latency_ms`. Check the prompt and
  dataset hashes against the M4 memory comparison. Student precision and parameter count stay
  fixed across all three training runs.

For a short view of the Qwen soft-target result:

```bash
jq '{model, precision, correct, tickets, hard_correct, additional_peak_mib, median_label_latency_ms}' \
  m6/results/distillation/qwen-soft.json
```

To continue training the BF16 student from the Qwen soft-target experiment,
export its merged checkpoint in the same run that evaluates it:

```bash
python m6/benchmark_distiller.py --setup qwen-soft \
  --export-checkpoint .models/m6-point6-bf16 \
  --output m7/results/unsloth-local/point6-reproduction.json
```

The export contains the student's weights, tokenizer and training metadata.
The M7 fine-tuning benchmark uses this complete checkpoint as its starting point.

## Optional lab · Read and distil Gemma logits

[Open the Gemma notebook](02_gemma_logits.ipynb). This example runs two real
checkpoints through Transformers: Gemma 3 1B IT is the teacher and Gemma 3
270M IT is the student. The first run downloads about 2.5 GB of weights.
Accept the access terms for both [the teacher](https://huggingface.co/google/gemma-3-1b-it)
and [the student](https://huggingface.co/google/gemma-3-270m-it) on Hugging Face.
Then run these commands in the same environment:

```bash
python -m pip install transformers==4.57.3
hf auth login
python -m notebook m6/
```

In the notebook, read the raw scores from the last position of a forward pass.
Then align the scores with the reference continuation, verify that both
tokenizers assign the same IDs, and perform one student update using the
teacher's full distribution. The before/after loss demonstrates the effect
of one update on that example. The first notebook shows how to compare
students on held-out data.

## Optional lab · Use distillation frameworks

[Open the framework notebook](03_distillation_frameworks.ipynb). Run the
two TRL examples in a separate environment so the earlier notebooks can
keep their Transformers version:

```bash
python3 -m venv .venv-m6-trl
source .venv-m6-trl/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install notebook 'trl==1.14.2' 'transformers==5.12.0' 'datasets==4.7.0' 'pyarrow==21.0.0'
hf auth login
python -m notebook m6/
```

The notebook reuses the Gemma checkpoints from the Gemma logits lab. Run all
cells to train on teacher completions with `SFTTrainer` and compare
next-token distributions with `DistillationTrainer`. Both examples run
two optimizer steps and save their logs in the notebook.

The optional Axolotl section provides an offline KD YAML example and the
commands for dataset preprocessing and training. It uses a separate
[Axolotl installation](https://docs.axolotl.ai/docs/installation.html) and
a dataset of cached teacher log probabilities. The saved GPU execution covers TRL.
