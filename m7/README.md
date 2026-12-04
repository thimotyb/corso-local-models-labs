# M7 — Supervised fine-tuning of Qwen3.5-0.8B

## Main lab · BF16 LoRA with PEFT and Unsloth

Open [02_qwen35_bf16_lora.ipynb](02_qwen35_bf16_lora.ipynb) in VS Code or
Jupyter. This lab uses the pinned **Qwen3.5-0.8B BF16** text checkpoint from
M3 and M4. Both backends train LoRA on the original 16-bit base. They share
the same supervised labels, training loop and target layers. The notebook
merges and serves both adapters with standard Transformers.

Use an Unsloth CUDA kernel with Transformers 5, plus the companion's usual
CUDA environment for direct PEFT and serving. Follow the
[Unsloth Qwen3.5 guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune) and
the [Windows or WSL setup](https://unsloth.ai/docs/get-started/install/windows-installation).
In the Unsloth environment install the kernel and plot support.

```bash
python -m pip install ipykernel matplotlib
python -m ipykernel install --user --name m7-unsloth --display-name "Python (M7 Unsloth)"
```

By default the notebook uses `.venv-gpu/bin/python` for standard Transformers.
Set `M7_PEFT_PYTHON` to a different CUDA Python executable if needed. The
Qwen3.5 checkpoint must already be in the local Hugging Face cache.

- **Train and validate.** [routing_supervised.jsonl](routing_supervised.jsonl)
  holds 45 labeled original messages from the transfer pool in M6. Use 36
  for training and 9 for validation. The loss covers only the final queue
  label and stop token.
- **Measure after merge.** Benchmark all 120 use case tickets with the M4 route
  instructions, the two fixed examples, greedy decoding and the same output
  limit. The serving subprocess uses the same Transformers decoder and GPU
  memory sampling as M4.3. Merge before measuring, so merging allocations are
  outside the serving window. Keep training VRAM and inference VRAM separate.
- **Compare.** The notebook checks the prompt and evaluation hashes against
  M4.3 and plots the BF16 and quantized references, the M6 distilled student
  with Qwen soft targets, and both M7 fine-tuned variants.

The same [training and serving script](finetune_routing.py) also runs from
the terminal. Launch training and measurement separately. Use the Unsloth
environment for `train --backend unsloth` and the standard Transformers
environment for every `measure`.

```bash
python m7/finetune_routing.py train --backend peft --run m7/results/unsloth-local/my-peft
python m7/finetune_routing.py measure --backend peft --run m7/results/unsloth-local/my-peft
```

## Fine-tune the distilled student from M6

The original M6 experiment saved metrics and discarded its temporary
checkpoint. Regenerate the point-6 Qwen3-0.6B BF16 student with the same
Qwen3.5 soft targets and measure it before fine-tuning. Apply the same
24-step supervised LoRA recipe as the direct PEFT experiment, then measure
the merged student on the original use case tickets.

```bash
python m6/benchmark_distiller.py --setup qwen-soft \
  --export-checkpoint .models/m6-point6-bf16 \
  --output m7/results/unsloth-local/point6-reproduction.json
python m7/finetune_routing.py train --backend peft \
  --distilled-base .models/m6-point6-bf16 --run m7/results/unsloth-local/point10
python m7/finetune_routing.py measure --backend peft \
  --distilled-base .models/m6-point6-bf16 --run m7/results/unsloth-local/point10
```

The supervised examples come from M6's transfer pool, now with human team
labels. The 120 evaluation tickets remain held out from both training stages.
Use the reproduction report as the paired baseline. Point 6 in the figure
keeps the original reported M6 measurement.

## Explore the workflow in Unsloth Studio

1. Open **Addestra** (**Train**) and **Run settings**. Select
   **Qwen/Qwen3.5-0.8B** and **LoRA in 16-bit / BF16**. Check the actual
   model ID and precision. This is the BF16 experiment.
2. Upload [train.jsonl](studio/train.jsonl) in conversational `messages`
   format and preview a row. It contains the fixed system message, two
   demonstrations and a final ticket with its label. If supported, add
   [validation.jsonl](studio/validation.jsonl) as the evaluation split.
   Keep the 120 use case tickets for final scoring.
3. Match rank **8**, alpha **16**, dropout **0**, targets `q_proj` and
   `v_proj`, batch size **1**, accumulation **4**, sequence length **256**,
   learning rate **0.0001**, seed **42** and **24 optimizer steps** where
   exposed. Verify how the app masks loss: the notebook supervises only
   the final ticket reply. If your Studio configuration supervises all
   assistant turns, also learns the two demonstrations or changes sampling,
   treat it as a separate demonstration.
4. Watch the validation curve and save the LoRA adapter. For comparable
   serving measurements, reload and merge the adapter onto the same BF16
   base before running the common benchmark.

## Optional lab · Learn internal queue codes with QLoRA

[train.py](train.py) and [01_unsloth_qlora.ipynb](01_unsloth_qlora.ipynb)
show the smaller Qwen3-0.6B NF4 exercise with the invented queue codes
A17, B42 and C93. It has 24 training, 6 validation and 9 test examples.
Its saved results measure that separate task.

```bash
python m7/train.py --steps 60 --output m7/results/my-queue-codes
python m7/prompt_baseline.py --run m7/results/my-queue-codes
```

## Lab 4 experiment 1 · Quantize the distilled student

Use the exported student in `.models/m6-point6-bf16` from the
[distillation instructions](#fine-tune-the-distilled-student-from-m6).
Create one BF16 GGUF and quantize both compressed variants directly from it.
The converter needs the dependencies described in the
[llama.cpp model conversion guide](https://github.com/ggml-org/llama.cpp/tree/master/examples/model-conversion).
Use the CUDA build of llama.cpp. Build the `llama-quantize` target if the
build directory only contains the server.

```bash
LLAMA_SRC="$HOME/src/llama.cpp"
LLAMA_BIN="$LLAMA_SRC/build-cuda/bin"
STUDENT=".models/m6-point6-bf16"
GGUF_DIR=".models/m7-lab4-experiment-1"
mkdir -p "$GGUF_DIR"

python "$LLAMA_SRC/convert_hf_to_gguf.py" "$STUDENT" \
  --outtype bf16 --outfile "$GGUF_DIR/student-BF16.gguf"
for format in Q8_0 Q6_K; do
  "$LLAMA_BIN/llama-quantize" "$GGUF_DIR/student-BF16.gguf" \
    "$GGUF_DIR/student-$format.gguf" "$format" || break
done

python m7/quantize_distilled.py --checkpoint "$STUDENT" --gguf-dir "$GGUF_DIR" \
  --llama-server "$LLAMA_BIN/llama-server" --output m7/results/my-lab4-experiment-1
```

The evaluator starts its own llama.cpp server and stops it after each run.
It uses one slot, a 2,048-token context, prompt caching and all layers on GPU.
The [saved reports](results/lab4-experiment-1/) contain every prediction,
duration and memory summary plus hashes of the prompts and model files.
Compare the quantized variants with the BF16 **llama.cpp** row.

## Lab 4 experiment 2 · Quantize the distilled student with LoRA

Use the direct PEFT adapter from [point 10](#fine-tune-the-distilled-student-from-m6).
Merge it into the exact BF16 distilled student used for training, then convert
the merged checkpoint to a single BF16 GGUF. Produce Q8_0 and Q6_K directly
from that GGUF and benchmark all three formats with the experiment 1 settings.

```bash
set -e
LLAMA_SRC="$HOME/src/llama.cpp"
LLAMA_BIN="$LLAMA_SRC/build-cuda/bin"
STUDENT=".models/m6-point6-bf16"
LORA_RUN="m7/results/unsloth-local/point10"
GGUF_DIR=$(mktemp -d .models/m7-lab4-experiment-2.XXXXXX)
MERGED="$GGUF_DIR/merged"

python m7/finetune_routing.py merge --backend peft --distilled-base "$STUDENT" \
  --run "$LORA_RUN" --merged "$MERGED"
cp "$STUDENT"/{tokenizer.json,tokenizer_config.json,chat_template.jinja} "$MERGED/"
python "$LLAMA_SRC/convert_hf_to_gguf.py" "$MERGED" \
  --outtype bf16 --outfile "$GGUF_DIR/student-BF16.gguf"
for format in Q8_0 Q6_K; do
  "$LLAMA_BIN/llama-quantize" "$GGUF_DIR/student-BF16.gguf" \
    "$GGUF_DIR/student-$format.gguf" "$format"
done

python m7/quantize_distilled.py --checkpoint "$STUDENT" --lora-run "$LORA_RUN" \
  --merged-checkpoint "$MERGED" --gguf-dir "$GGUF_DIR" \
  --llama-server "$LLAMA_BIN/llama-server" --output m7/results/my-lab4-experiment-2
```

The [saved reports](results/lab4-experiment-2/) include the adapter and merged
weights hashes and the per-ticket predictions. Compare each quantized run
against the merged BF16 GGUF to measure the effect of quantization. Compare the
two experiments at Q6_K to see what the LoRA update changed in the same format.
