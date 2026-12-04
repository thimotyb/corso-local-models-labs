# M3 — Measure context scaling on your GPU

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

```bash
python m3/benchmark.py --output m3/results/qwen3.5-context-scaling.json
python m3/sizing.py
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

`sizing.py` compares Qwen3.5-0.8B with Qwen3-8B using actual SM count and free
VRAM, two weight precisions and the BF16 full-attention KV component for 8 users
at 8192 tokens each. Qwen3.5 also keeps recurrent state in its linear-attention
layers, so that row is explicitly a cache lower bound. The script downloads
configuration metadata only, saves resolved revisions and distinguishes guaranteed
capacity failures from estimates that need runtime headroom and bandwidth measurements.

## Lab 2 · Run Qwen3.5-0.8B in original BF16 locally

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

## Lab 2 on Runpod

Open [01_runpod_lab2.ipynb](01_runpod_lab2.ipynb) for the commented notebook.
Keep its Python kernel on the laptop. The remote cells run setup and the
benchmark over SSH on the Pod.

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
  --name m3-lab2-bf16 \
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

On the laptop, use the GGUF from the local Lab 2. Substitute the host, port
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
llama.cpp source revision as the archived Lab 2 report. The Hugging Face
download populates the pinned tokenizer cache used to render the prompts.

```bash
nvidia-smi
sha256sum /workspace/Qwen3.5-0.8B-BF16.gguf
cd /workspace
apt-get update
apt-get install -y --no-install-recommends build-essential cmake git libcurl4-openssl-dev

git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout --detach 616c931e4b6ea7dc8d3f59e2e056d056ffcbd8af
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-server --parallel 4
llama.cpp/build/bin/llama-server --version

git clone https://github.com/thimotyb/corso-local-models-labs.git
cd corso-local-models-labs
git checkout --detach 0de0aa6460de644c35a1d562fa26a007d4dea1b3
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
