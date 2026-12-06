# M3 — GPU sizing and measurement labs

These labs follow the M3 chapter of the course: which models fit on this GPU,
how prompt length changes speed and memory, the BF16 baseline for ticket
routing, and an optional repeat of that baseline on Runpod.

## Setup

Run from the companion repository with a CUDA-enabled Python environment containing
PyTorch, Transformers, Accelerate and bitsandbytes. The validated versions are
recorded in the saved JSON; install dependencies in your own virtual environment.

Validated setup (Linux/WSL, Python 3.12, NVIDIA driver supporting CUDA 12.8):

```bash
python3 -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r m3/requirements.txt
```

## Lab · Which models fit on this GPU?

```bash
python m3/sizing.py
```

`sizing.py` compares Qwen3.5-0.8B with Qwen3-8B using actual SM count and free
VRAM, two weight precisions and the BF16 full-attention KV component for 8 users
at 8192 tokens each. Qwen3.5 also keeps recurrent state in its linear-attention
layers, so that row is explicitly a cache lower bound. The script downloads
configuration metadata only, saves resolved revisions and distinguishes guaranteed
capacity failures from estimates that need runtime headroom and bandwidth measurements.

## Lab · How does prompt length change speed and memory?

```bash
python m3/benchmark.py --output m3/results/qwen3.5-context-scaling.json
```

This uses Qwen3.5-0.8B at a pinned revision. Its hybrid stack has linear-attention
and full-attention layers. Each exact-length synthetic prompt receives one warm-up
and three measured runs. A manual greedy loop measures prefill separately from the
following 63 decode steps (64 output tokens in total). The linear-attention layers
keep recurrent state, so allocated-memory measurements are more informative than
a KV-only estimate for this model. EOS does not stop this fixed-workload experiment.
Outputs are evidence of execution, not quality examples.
Timings include Python dispatch and per-token CPU synchronization; they measure this
implementation, not the maximum throughput achievable by a serving engine.
This checkpoint uses hybrid linear attention. In the recorded environment,
Transformers did not have compatible `causal-conv1d` and `flash-linear-attention`
kernels, so it used its reference PyTorch implementation; treat those timings
as measurements of this fallback path, not as the best possible Qwen3.5 speed.

Peak allocated and reserved memory are PyTorch allocator measurements, not total
device VRAM. Each run saves raw timings, generated text, model revision, GPU and
library versions. Do not run another GPU workload concurrently.

For M4's weight-memory/performance comparison, run the same script in separate
processes with `--precision int8` and `--precision nf4`. These are bitsandbytes
quantizations, not GGUF variants. Quality evaluation is a separate required step
before drawing conclusions about a useful quantization choice.

## Lab · The BF16 baseline for ticket routing

Use the CUDA Python environment above and the CUDA-enabled llama.cpp build
from [M2](../m2/README.md). Work from the repository root. Point `LLAMA_CPP`
to the llama.cpp checkout used to build your CUDA server. This lab uses
llama.cpp as its single GGUF serving runtime and records an original-precision
baseline; M2 already established why we chose it for the remaining GGUF labs.

```bash
LLAMA_CPP="$HOME/src/llama.cpp"
pip install -r "$LLAMA_CPP/requirements/requirements-convert_hf_to_gguf.txt"
SNAPSHOT="$(hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17)"
GGUF=".models/qwen3.5-0.8b/Qwen3.5-0.8B-BF16.gguf"
mkdir -p "$(dirname "$GGUF")"
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$SNAPSHOT" --outtype bf16 --outfile "$GGUF"
python m3/ticket_routing_all.py --gguf "$GGUF" \
  --llama-server "$(command -v llama-server)" \
  --output m3/results/qwen3.5-0.8b-serving/my-llama-bf16.json
```

BF16 is the original weight precision of this checkpoint. The conversion
packages the text model in GGUF for llama.cpp. The ticket workload is
text-only; it does not use Qwen3.5 vision inputs. The evaluator starts its own
llama.cpp server on port 18083. Use `--llama-port` if that port is in use.

The evaluator uses the same rendered prompts for all 120 use case tickets, a
2,048-token context and greedy generation. It prints progress and saves one
report containing exact accuracy, hard-ticket accuracy, speed, sampled device
VRAM and every ticket prediction. This is the original BF16 reference for the
ticket workload. Choose a new output filename for another run.

- `visible_output_tokens_s` is the sum of visible output tokens divided by
  total warm request time. It covers prefill, decode and the local HTTP
  call, including each complete response.
- `median_label_latency_ms` is the median time per warm request.
- `additional_peak_mib` subtracts idle device VRAM from the sampled peak
  during loading and routing.

Use this report as the original BF16 serving baseline. M4's precision
comparison uses one fixed Hugging Face Transformers setup for BF16, INT8 and
NF4, so it can attribute differences to the weight format. The M3 llama.cpp
serving timing is a separate measurement and should not be compared directly
with the Transformers timings.

### Optional check · Does the runtime matter?

The same BF16 weights can run in Ollama and llama.cpp. Ollama 0.40.17 cannot
load the GGUF converted above (its bundled llama.cpp expects an older tensor
layout for Qwen3.5), so both runtimes load the text weights of Ollama's
`qwen3.5:0.8b-bf16`. Start the Ollama service with no model loaded, then:

```bash
ollama pull qwen3.5:0.8b-bf16
# The first FROM line of the Modelfile is the text-weight blob.
BLOB="$(ollama show --modelfile qwen3.5:0.8b-bf16 | awk '/^FROM/ {print $2; exit}')"
GGUF=".models/qwen3.5-0.8b-ollama/qwen3.5-0.8b-bf16-ollama.gguf"
mkdir -p "$(dirname "$GGUF")" && cp "$BLOB" "$GGUF"
MODEL="--model-id Qwen/Qwen3.5-0.8B --model-revision 2fc06364715b967f1860aea9cf38778875588b17"
python m4/routing_memory.py --setup ollama-bf16 --gguf "$GGUF" $MODEL \
  --output m3/results/qwen3.5-0.8b-serving/runtime-check/my-ollama-bf16.json
python m4/routing_memory.py --setup llama-bf16 --gguf "$GGUF" $MODEL \
  --llama-server "$(command -v llama-server)" \
  --output m3/results/qwen3.5-0.8b-serving/runtime-check/my-llama-bf16.json
```

Both reports record the same `gguf_sha256` and `prompt_sha256`, so the runtime
is the only changed factor. On the RTX 5060 Ti the two runtimes gave the same
answer on all 120 tickets (89 correct, 19/20 hard, 3 invalid) and differed by
about 1 ms of median latency and 1 MiB of peak VRAM: see
[`runtime-check/`](results/qwen3.5-0.8b-serving/runtime-check/).

## RunPod template for the course GPU labs

The RunPod account now has a reusable **Corso Local Models GPU Lab** template (ID `8zyqost295`). It starts the pinned CUDA image used by the M3 experiment, which includes the CUDA-built `llama.cpp` server, JupyterLab, Python, PyTorch, the Hugging Face CLI and supporting tools. Its persistent `/workspace` volume keeps model files and reports when the Pod is stopped.

To launch it, open **Pods → Deploy → My Templates**, choose **Corso Local Models GPU Lab**, select an NVIDIA GPU, and deploy. Open JupyterLab from **Connect** on port `8889`. For the measured Qwen3.5-35B-A3B Q4_K_M run, select an A40 with 48 GB VRAM and retain the template's 60 GB container disk and 100 GB `/workspace` volume. The model is not downloaded automatically; this avoids a large download when a lab uses a smaller checkpoint.

Clone the companion repository in a JupyterLab terminal. For M3, use the local notebook on your laptop to control the template Pod; it uses SSH for the benchmark and saves the result on your laptop. For other modules, open the notebook in JupyterLab or use the module commands from a terminal. The M3 notebook deletes its benchmark Pod after downloading the JSON report; set `M3_KEEP_EXISTING_POD=true` before starting the local kernel only if a manually launched Pod is being reused for other labs. In that case, stop it from RunPod when finished to end GPU charges. Clone the repository in the Pod with:

```bash
cd /workspace
git clone https://github.com/thimotyb/corso-local-models-labs.git
cd corso-local-models-labs
```

Follow that module's README for its packages and model selection. Labs that pin conflicting library versions need their documented separate environments. The complete template settings, access instructions, M3 model selector and cleanup steps are in [`runpod-template.md`](runpod-template.md).

## Optional lab · Repeat the BF16 baseline on Runpod

Open [01_runpod_bf16_baseline.ipynb](01_runpod_bf16_baseline.ipynb) for the commented notebook.
Keep its Python kernel on the laptop. The remote cells run setup and the
benchmark over SSH on the Pod. The cells show timestamps, transfer progress
and remote command output as the run proceeds.

For new runs, the notebook documents the precompiled CUDA 12.8.1 image
`ghcr.io/ggml-org/llama.cpp:server-cuda-b12888` and how to pair its binaries
with the Runpod PyTorch base. The terminal walkthrough below builds the
archived revision from source for comparison with the saved local report.

Repeat the 120-ticket BF16 GGUF benchmark on one temporary GPU Pod. Use the
same GGUF bytes, llama.cpp source revision, tokenizer, prompts and evaluator
as the local run. The Pod runs both the evaluator and llama.cpp so network
latency between your laptop and the Pod stays outside the inference timings.

### 1. Authenticate from your laptop

Install Runpod CLI 3.1.1 or later. Work in the root of this companion repository.
Set `RUNPOD_API_KEY` in the local `.env` using the key from the Runpod console.
The wrapper passes the value to the CLI through its environment. An exported
`RUNPOD_API_KEY` takes precedence over the file. The Pod only needs your SSH
public key and the benchmark files.

```bash
runpodctl version
python3 scripts/runpodctl.py pod list
python3 scripts/runpodctl.py gpu list
```

`pod list` verifies access to the Pods API. An empty list is a valid result.
If it returns `unauthorized` or `forbidden`, check the key and its Pod
permissions in the console. The separate `user` command can be denied on
credentials that still have Pod access. Creating and terminating a Pod
requires write access. [Runpod CLI](https://docs.runpod.io/runpodctl/overview) ·
[API key settings](https://console.runpod.io/user/settings)

### 2. Register an SSH key and choose a GPU

Check which public SSH keys are registered. If yours is missing, add the
public file before creating the Pod. Generate a key with
`ssh-keygen -t ed25519` if you do not already have one.

```bash
python3 scripts/runpodctl.py ssh list-keys
python3 scripts/runpodctl.py ssh add-key --key-file ~/.ssh/id_ed25519.pub
```

Pick one available NVIDIA GPU in Secure Cloud. A GPU with at least 8 GiB is
a practical starting point for this small benchmark. Copy its exact ID from
`gpu list` and check its on-demand rate. Estimate compute cost as hourly
rate × minutes running ÷ 60, including setup and file transfer. The template's
disk can also incur storage charges. [Pod pricing](https://docs.runpod.io/pods/pricing)

### 3. Start the Pod and get the SSH connection

On the laptop, replace the example GPU ID with the available one you selected.
The PyTorch template provides CUDA 12.8 and SSH. This lab exposes TCP port 22
and keeps llama.cpp on loopback inside the Pod.

```bash
GPU_ID="NVIDIA GeForce RTX 4090"  # Replace with the ID you selected.
python3 scripts/runpodctl.py pod create \
  --name m3-bf16-baseline \
  --template-id runpod-torch-v280 --cloud-type SECURE \
  --gpu-id "$GPU_ID" --gpu-count 1 --min-cuda-version 12.8 \
  --container-disk-in-gb 30 --ports 22/tcp --ssh --wait
```

Save the returned Pod ID. If the SSH wait times out, check the Pod ID in the
error or in `pod list` before retrying. The existing allocation may still be
running.

```bash
POD_ID="replace-with-your-pod-id"
python3 scripts/runpodctl.py ssh info "$POD_ID"
```

Use the public IP, mapped external port and matching private key from the SSH
details. Direct SSH over TCP supports the SCP file transfers below.
[Runpod SSH guide](https://docs.runpod.io/pods/configuration/use-ssh)

### 4. Copy the BF16 model and run the benchmark

On the laptop, use the GGUF from the local BF16 baseline lab. Substitute the host, port
and key path from your SSH details. Record the SHA-256 shown before copying.

```bash
POD_HOST="root@PUBLIC_IP"
POD_PORT="EXTERNAL_SSH_PORT"
POD_KEY="$HOME/.ssh/id_ed25519"
GGUF=".models/qwen3.5-0.8b/Qwen3.5-0.8B-BF16.gguf"

sha256sum "$GGUF"
scp -i "$POD_KEY" -P "$POD_PORT" "$GGUF" "$POD_HOST:/workspace/"
ssh -i "$POD_KEY" -p "$POD_PORT" "$POD_HOST"
```

Run the following inside the Pod. Verify that the displayed GGUF hash agrees
with the laptop before starting the benchmark. The CUDA build uses the same
llama.cpp source revision as the archived BF16 baseline report. The Hugging Face
download populates the pinned tokenizer cache used to render the prompts.

```bash
nvidia-smi
sha256sum /workspace/Qwen3.5-0.8B-BF16.gguf
cd /workspace
apt-get update
apt-get install -y --no-install-recommends build-essential cmake git libcurl4-openssl-dev

git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout --detach 616c931e4b6ea7dc8d3f59e2e056d056ffcbd8af
# Non-interactive SSH shells may omit the template's CUDA bin directory.
export PATH="/usr/local/cuda/bin:$PATH"
nvcc --version
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-server --parallel 4
llama.cpp/build/bin/llama-server --version

git clone https://github.com/thimotyb/corso-local-models-labs.git
cd corso-local-models-labs
git checkout --detach 0de0aa6460de644c35a1d562fa26a007d4dea1b3
# Reuse the template's PyTorch while installing lab packages in a venv.
apt-get install -y --no-install-recommends python3-venv
python3 -m venv --system-site-packages /workspace/m3-lab2-venv
source /workspace/m3-lab2-venv/bin/activate
python3 -m pip install -r m3/requirements.txt
hf download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --include 'config.json' 'tokenizer*' 'chat_template.jinja' 'vocab.json' 'merges.txt'
python3 m3/ticket_routing_all.py \
  --gguf /workspace/Qwen3.5-0.8B-BF16.gguf \
  --llama-server /workspace/llama.cpp/build/bin/llama-server \
  --output /workspace/m3-runpod-llama-bf16.json
```

The evaluator starts a local server, checks that all layers are offloaded and records per-ticket answers,
latency and additional peak VRAM. [llama.cpp CUDA build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#cuda)

### 5. Retrieve the report and terminate the Pod

Return to the laptop shell. Copy the report first, then verify that it
contains all 120 ticket results. Once the copy is saved, terminate the Pod
by ID and check that it has disappeared from the list.

```bash
scp -i "$POD_KEY" -P "$POD_PORT" \
  "$POD_HOST:/workspace/m3-runpod-llama-bf16.json" ./m3-runpod-llama-bf16.json
python3 -c 'import json; r=json.load(open("m3-runpod-llama-bf16.json")); assert r["tickets"] == len(r["cases"]) == 120; print(r["gpu"], r["llama_gpu_offload"])'
python3 scripts/runpodctl.py pod delete "$POD_ID"
python3 scripts/runpodctl.py pod list
```

Termination removes the Pod and its local files. A Pod you only stop can
still incur volume-disk charges. [Pod pricing](https://docs.runpod.io/pods/pricing)

### 6. Compare the remote and local runs

Check `revision`, `gguf_sha256`, `dataset_sha256`, `prompt_sha256` and
the commit in `llama_version` against your local report. Record the GPU,
driver, build details and offload on both machines. Compare correct tickets,
median latency, visible tokens/s and additional peak VRAM. Record Pod setup
and transfer time separately to estimate rental cost without mixing them
into inference latency.

### Qwen3.5-35B-A3B · Q4_K_M measured results

The 22.3 GB GGUF was downloaded once to each environment and verified against the same SHA-256. Both runs used tokenizer revision `2508b2437e382c605eb0fc52b83f5545960f6b4a`, the same ticket and prompt hashes, greedy decoding and llama.cpp build `b12888` (`713fee7fb`).

| Setup | Correct | Hard tickets | Invalid | Median latency (ms) | Visible output tokens/s | Additional peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RunPod NVIDIA A40, 48 GB | 98/120 (81.7%) | 18/20 | 0 | 117.79 | 7.59 | 20,684 |
| Local RTX 5060 Ti, 16 GB | 99/120 (82.5%) | 18/20 | 0 | 2,340.98 | 0.43 | 14,582 |

Both reports contain all 120 per-ticket predictions. They agree on 119 tickets and differ on ticket 40. Overall accuracy is higher than the Qwen3.5-0.8B BF16 baseline (89/120), but the hard subset scored 18/20 versus 19/20 for the small model. The RunPod A40 is about 20 times faster per label in this setup.

- [RunPod A40 report](results/qwen35-35b-a3b-q4km/runpod-6sb2g5mlmc14y3.json)
- [Local RTX 5060 Ti report](results/qwen35-35b-a3b-q4km/local.json)
