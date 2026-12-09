# M7 — Supervised fine-tuning of Qwen3.5-0.8B

## Lab · Fine-tune the reference with PEFT and Unsloth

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
  memory sampling as the M4 memory comparison. Merge before measuring, so merging allocations are
  outside the serving window. Keep training VRAM and inference VRAM separate.
- **Compare.** The notebook checks the prompt and evaluation hashes against
  the M4 memory comparison and plots the BF16 and quantized references, the M6 distilled student
  with Qwen soft targets, and both M7 fine-tuned variants.

The same [training and serving script](finetune_routing.py) also runs from
the terminal. Launch training and measurement separately. Use the Unsloth
environment for `train --backend unsloth` and the standard Transformers
environment for every `measure`.

```bash
python m7/finetune_routing.py train --backend peft --run m7/results/unsloth-local/my-peft
python m7/finetune_routing.py measure --backend peft --run m7/results/unsloth-local/my-peft
```

## Lab · Fine-tune the distilled student

The original M6 experiment saved metrics and discarded its temporary
checkpoint. Regenerate the point-6 Qwen3-0.6B BF16 student with the same
Qwen3.5 soft targets and measure it before fine-tuning. Apply the same
24-step supervised LoRA recipe as the direct PEFT experiment, then measure
the merged student on the original 120 tickets.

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

## Optional lab · Explore the workflow in Unsloth Studio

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

## Optional lab · Run Unsloth Studio on a temporary RunPod GPU

Use this route when the local computer cannot fit the training run in VRAM.
Studio runs on the Pod; the computer's browser is only the remote console. The
local Unsloth Desktop application does not redirect its training to a RunPod GPU.
This procedure uses the official [`unsloth/unsloth:latest` Docker image](https://hub.docker.com/r/unsloth/unsloth),
which includes Unsloth Studio, and exposes Studio on port `8000`.

### 1. Prepare the Pod in RunPod

1. In the RunPod Console, choose **Pods → Deploy Pod**, then select **My Templates**.
   In the course author's account, choose **M7 Unsloth Studio** (template ID
   `6y8jf8cznj`). It is saved there and ready to reuse. Template IDs are
   account-specific; create the same template in your own account with the
   command below if it does not appear in your list.
2. Select an available NVIDIA GPU. A 24 GB GPU is a practical starting point
   for this M7 Qwen3.5-0.8B exercise; check the current hourly price and stock
   before deploying. The model, sequence length and training settings determine
   actual VRAM use.
3. The template already selects `unsloth/unsloth:latest`, reserves 60 GB of
   container disk and exposes HTTP port `8000` for Studio. It does not expose
   JupyterLab's port `8888`.
4. The Studio login username is `unsloth`. Set `UNSLOTH_STUDIO_PASSWORD` in the
   Pod's environment if you want to choose a password. If you leave it unset,
   the image generates one and prints it in the Pod's **Logs** in the RunPod
   Console. If you expose JupyterLab separately, also set `JUPYTER_PASSWORD`.
5. Attach a network volume mounted at `/opt/unsloth-studio` if uploaded datasets,
   model cache and training outputs must survive Pod termination. The template
   sets `HF_HOME` under this directory so the Hugging Face cache shares the
   volume with Studio's outputs. Create and attach the volume in the same data
   center as the GPU. This follows the [official Unsloth Docker volume layout](https://hub.docker.com/r/unsloth/unsloth).
   Without a volume, files on the Pod's container disk are temporary.
6. Review the GPU hourly cost and storage, then deploy the Pod.

For a repeatable deployment from the companion repository, use the same
`scripts/runpodctl.py` wrapper as the M3 notebook. It reads `RUNPOD_API_KEY`
from this repository's `.env`; first confirm API access with `pod list`, then
choose a GPU ID from the live catalog and create the Pod from the saved template:

```bash
python scripts/runpodctl.py pod list
python scripts/runpodctl.py gpu list
python scripts/runpodctl.py pod create \
  --name m7-unsloth-studio \
  --template-id 6y8jf8cznj \
  --gpu-id "NVIDIA GeForce RTX 4090"
```

The example GPU is only a selection example: availability and hourly cost
change, so copy a currently available ID from `gpu list`. Save the Pod ID from
the create result and check readiness with
`python scripts/runpodctl.py pod get <POD_ID>`. Add
`--network-volume-id <VOLUME_ID> --volume-mount-path /workspace` to the create
command if you have created a network volume in the same data center and want
to keep model files and outputs after deleting the Pod. The saved template
redirects the Hugging Face cache into `/opt/unsloth-studio`, so use that as the
mount path. To choose a password,
set `UNSLOTH_STUDIO_PASSWORD` in the Pod environment in the Console; otherwise
read the generated password from the Pod's **Logs** tab.

To save the same template in your own RunPod account, run this once, then use
the returned ID in `pod create --template-id <TEMPLATE_ID>`:

```bash
python scripts/runpodctl.py template create \
  --name "M7 Unsloth Studio" \
  --image unsloth/unsloth:latest \
  --container-disk-in-gb 60 \
  --ports 8000/http \
  --env '{"HF_HOME":"/opt/unsloth-studio/.cache/huggingface"}'
```

### 2. Open Studio from your computer

Wait for the Pod container to be ready, then open its HTTP service on port
`8000` from the RunPod Console. The proxy URL follows
`https://<POD_ID>-8000.proxy.runpod.net`. Sign in as `unsloth` with the
`UNSLOTH_STUDIO_PASSWORD` you set, or the generated password shown in the Pod
logs. This browser connection sends the training work to the Pod's GPU; it does
not use the local computer's GPU.

### 3. Run the M7 exercise

Follow the [Studio walkthrough above](#optional-lab--explore-the-workflow-in-unsloth-studio):
select `Qwen/Qwen3.5-0.8B`, choose 16-bit/BF16 LoRA, upload
[`studio/train.jsonl`](studio/train.jsonl) and, when supported,
[`studio/validation.jsonl`](studio/validation.jsonl). Match the rank, alpha,
target modules, sequence length and optimizer settings there. Start training
and watch Studio's run log and loss curves. Save the adapter and, if needed,
export a merged model or GGUF. Mount a network volume at `/opt/unsloth-studio`
to preserve uploaded datasets, model cache and outputs across Pod deletion.

Screenshots from this RunPod Studio walkthrough:

![Unsloth Studio login page served by the RunPod Pod](screenshots/runpod-studio-login.png)

![Studio training configuration with Qwen3.5-0.8B, the train and validation files, and the M7 run settings](screenshots/runpod-studio-config.png)

![Advanced LoRA settings: rank 8, alpha 16, zero dropout, q_proj and v_proj targets, 24 steps, batch 1 with 4 accumulation steps, context 256 and learning rate 0.0001](screenshots/runpod-studio-parameters.png)

![Completed 24-step Qwen3.5-0.8B LoRA run and its training and evaluation curves](screenshots/runpod-studio-training-complete.png)

![Studio run history confirming completion, final training loss 0.1265 and duration 1 minute 53 seconds](screenshots/runpod-studio-history.png)

### Result from the RunPod test

Studio completed all **24/24 steps** with both M7 JSONL files loaded. The run
used Qwen3.5-0.8B, 16-bit LoRA, rank 8, alpha 16, dropout 0, `q_proj` and
`v_proj`, batch size 1, gradient accumulation 4, context length 256 and learning
rate `0.0001`. The RunPod preview reported an NVIDIA RTX 2000 Ada with 16 GiB;
Studio's history recorded **1m 53s** and final training loss **0.1265**. The
validation loss curve is visible in the completed-run screenshot. This confirms
that Studio can launch and finish the training job; it does not replace the
held-out ticket benchmark in the main lab.

Studio saved the trained model under
`/opt/unsloth-studio/outputs/Qwen_Qwen3.5-0.8B__project-m7-qwen35-08b-runpod-lora_1796427044`.
The test Pod has no network volume, so export or download this output before
deleting that Pod. The saved template itself does not reserve a GPU or start a
Pod. Its `HF_HOME` setting places the model cache under
`/opt/unsloth-studio/.cache/huggingface` when the volume is attached there.

### 4. Stop billing and keep or remove the results

Download or verify the adapter and exports before cleanup. Stop the Pod when
you will resume it later; terminate/delete it when the run is complete. A
separate network volume remains available after deleting the Pod and may
continue to incur storage charges until deleted. Remove the volume only after
you have copied any results you need. With the M3 wrapper, delete the temporary
Pod with `python scripts/runpodctl.py pod delete <POD_ID>`.

## Optional lab · Learn internal queue codes with QLoRA

[queue_codes_qlora.py](queue_codes_qlora.py) and [01_unsloth_qlora.ipynb](01_unsloth_qlora.ipynb)
show the smaller Qwen3-0.6B NF4 exercise with the invented queue codes
A17, B42 and C93. It has 24 training, 6 validation and 9 test examples.
Its saved results measure that separate task.

```bash
python m7/queue_codes_qlora.py --steps 60 --output m7/results/my-queue-codes
python m7/prompt_baseline.py --run m7/results/my-queue-codes
```

## Lab · Quantize the distilled student in llama.cpp

### Experiment 1 · Quantize the distilled student

Use the exported student in `.models/m6-point6-bf16` from the
[distillation instructions](#lab--fine-tune-the-distilled-student).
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

### Experiment 2 · Quantize the distilled student with LoRA

Use the direct PEFT adapter from [point 10](#lab--fine-tune-the-distilled-student).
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

## Lab · Loop the middle layers of the reference

`loop_routing.py` keeps Qwen3.5-0.8B frozen and runs layers 8-15 (the
"core") once, twice or three times per token. After each extra pass a gate
moves the hidden state towards the new result by `tanh(g)`, and each extra pass
has its own rank-8 LoRA on the MLP down projection of the core layers. The
gates start at 0, so the untrained adapter gives exactly the base model.

The same script also trains the plain LoRA of the first lab as the control,
and measures all four arms with the same uncached greedy decoding:

```bash
for arm in lora loop2 loop3; do
  python m7/loop_routing.py train --arm "$arm" --run "m7/results/loop/$arm"
done
for arm in base lora loop2 loop3; do
  python m7/loop_routing.py measure --arm "$arm" --run "m7/results/loop/$arm"
done
```

| Arm | Trainable parameters | Correct | Hard | Additional peak VRAM (MiB) | Median latency (ms) |
|---|---:|---:|---:|---:|---:|
| base | — | 88/120 | 19/20 | 1,645 | 206.6 |
| lora | 319,488 | 99/120 | 19/20 | 1,641 | 206.5 |
| loop2 | 294,913 | 97/120 | 19/20 | 1,647 | 287.7 |
| loop3 | 589,826 | 98/120 | 19/20 | 1,649 | 365.1 |

### Qwen4-35B-A3B with the published loop adapter

`loop_qwen4_speed.py` runs the first 30 HumanEvalFix problems (Python, with
tests; `data/humanevalpack-python-test.parquet` from `bigcode/humanevalpack`)
on Qwen4-35B-A3B at 1, 2 and 3 passes, with Jason Titus's v2.2 loop adapter
(`netprojects/Looped-Qwen4`, MIT). It records thinking tokens, decode speed,
time per task and whether the fixed function passes the tests. It needs the
patched llama.cpp described in [`patches/README.md`](patches/README.md), the
`Q4_K_XL` GGUF from `netprojects/Qwen4-35B-A3B-GGUF` (38.8 GB) and the loop
file `looped-qwen4-loop.gguf`, both under `.models/`. With 16 GB of VRAM the
experts of the MoE layers stay in system memory (`--n-cpu-moe 40`).

```bash
for t in 1 2 3; do
  python m7/loop_qwen4_speed.py --passes "$t" --tasks 30 --output "m7/results/loop-qwen4/t$t.json"
done
```

| Passes | Fixed | Thinking tokens (mean) | Generated tokens (mean) | Decode tok/s (median) | Time for 30 problems (s) |
|---|---:|---:|---:|---:|---:|
| 1 (stock) | 26/30 | 134 | 349 | 21.8 | 653 |
| 2 | 26/30 | 89 | 286 | 16.0 | 695 |
| 3 | 26/30 | 66 | 247 | 12.6 | 772 |

The loop halves the thinking but slows every token to 58% at three passes,
and the fixed function itself does not get shorter, so the 30 problems take
18% longer. Only the problems with long thinking finish sooner: Python/20 goes
from 1,652 thinking tokens and 113 s to 150 tokens and 39 s.
