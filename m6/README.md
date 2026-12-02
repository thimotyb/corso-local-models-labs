# M6 · Knowledge distillation

## 1. Distil a small next-token model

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

## 2. Read and distil Gemma logits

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

## 3. Use distillation frameworks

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

The notebook reuses the Gemma checkpoints from the previous lab. Run all
cells to train on teacher completions with `SFTTrainer` and compare
next-token distributions with `DistillationTrainer`. Both examples run
two optimizer steps and save their logs in the notebook.

The optional Axolotl section provides an offline KD YAML example and the
commands for dataset preprocessing and training. It uses a separate
[Axolotl installation](https://docs.axolotl.ai/docs/installation.html) and
a dataset of cached teacher log probabilities. The saved GPU execution covers TRL.
