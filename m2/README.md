# M2 lab — Ollama and llama.cpp

| Material | What it covers |
| --- | --- |
| [`01_ollama_python.ipynb`](01_ollama_python.ipynb) | Ollama from Python: REST API, timings, options, JSON-schema output, `ollama` library, OpenAI-compatible endpoint, LiteLLM, loaded models. |
| [`02_llama_cpp_python.ipynb`](02_llama_cpp_python.ipynb) | llama.cpp from Python: start `llama-server`, `/props`, OpenAI SDK, chat template, tokens, raw completion, JSON schema, prompt cache, LiteLLM. |
| [`03_ticket_routing.ipynb`](03_ticket_routing.ipynb) | Route the same English and Italian tickets with Ollama's API, a Modelfile and llama.cpp. Inspect individual replies, then plot the errors across five passes. |
| [`ticket_routing_all.py`](ticket_routing_all.py) | Score the three M2 paths on all 120 labelled use case tickets, or compare Qwen/Gemma model sizes with one Ollama setup. |
| [`modelfiles/`](modelfiles/README.md) | Six Modelfile variants of one model and `compare_variants.py`. |
| This page and `benchmark.py` | Run the same GGUF in both runtimes and compare throughput. |

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r m2/requirements.txt
ollama pull gemma4:e2b
jupyter notebook m2/
```

Notebooks 02 and 03 need `llama-server` (build below, or a [release binary](https://github.com/ggml-org/llama.cpp/releases)) and a GGUF file. The default is `.models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf` (download command in [the Modelfile guide](modelfiles/README.md)). Set `LLAMA_SERVER` and `LLAMA_GGUF` to use other paths. Notebooks 01 and 02 include saved outputs from a CPU-only run.

For notebook 03, start Ollama and open `03_ticket_routing.ipynb` in Jupyter. Its setup cell checks for both local runtimes and the shared GGUF. The notebook starts its own llama.cpp server and displays the saved labels and scores at the end.

### Full-dataset accuracy for M4

The notebook deliberately uses six tickets so the prompts, labels and mistakes
are easy to inspect. To measure accuracy on the complete case-study dataset,
run the companion script from the repository root with Ollama available and
the same Q8_0 GGUF used in the notebook:

```bash
python m2/ticket_routing_all.py \
  --gguf .models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf \
  --llama-server "$(command -v llama-server)" \
  --gpu-layers all \
  --output m2/results/ticket-routing-all.json
```

It evaluates each of the 120 use case tickets once through Ollama's direct API,
Ollama's few-shot Modelfile and llama.cpp's chat API. It prints correct,
wrong-label and invalid-output counts and saves each prediction with the
dataset hash in the JSON report. Use the `correct`, `tickets` and `accuracy`
fields when recording this model's full-dataset result. Do not compare this
few-shot score with an M4 row unless that row uses the same prompt and
generation settings.

### Compare model sizes on the same tickets

Use the same script's **Ollama model-sweep mode** to compare size and model
family without also changing inference runtime. It sends the same system
prompt, two examples and each ticket to every candidate; it records exact
accuracy, per-ticket answers, the Ollama model digest, reported parameter
size, quantization and download size. It also writes an accuracy chart beside
the JSON report.

The default sweep compares Qwen3.5 at 0.8B, 2B, 4B and 9B, then adds
Gemma 4 at 12B. Qwen3.5 has no 1B or 12B tag; 9B is its largest model in
this sweep. The 12B Gemma row provides a cross-family comparison near the
top of the range. The
[Ollama model pages for Qwen3.5](https://ollama.com/library/qwen3.5) and
[Gemma 4](https://ollama.com/library/gemma4) list current tags and sizes.

Install the selected models once. The complete default list needs several
large downloads; use `--ollama-models` to select a smaller subset if needed.
Start Ollama with no model currently loaded, then run:

```bash
ollama pull qwen3.5:0.8b
ollama pull qwen3.5:2b-q4_K_M
ollama pull qwen3.5:4b-q4_K_M
ollama pull qwen3.5:9b
ollama pull gemma4:12b

python m2/ticket_routing_all.py \
  --ollama-models \
  --output m2/results/model-size-sweep.json
```

For a quick first pass, for example, use
`--ollama-models qwen3.5:0.8b qwen3.5:4b-q4_K_M gemma4:12b`.
The script requires all selected tags to be installed and no model already
loaded; it stops each tested model between candidates to release VRAM.

The report table and generated accuracy chart also include median request latency. The script times each complete local Ollama API call from immediately before the request until the full response arrives. It makes one warm-up request per model, excludes that request, then reports the median over the 120 ticket requests. This is end-to-end label latency, not model-only decode speed; it includes HTTP and prompt-processing time.

This compares instruction-tuned models using one runtime and one API-level
prompt. Qwen3.5's size series is the cleaner model-scaling comparison.
Gemma 4 is a cross-family comparison, so its score also reflects a different
architecture and tokenizer. The script records actual quantization because
model tags do not all use the same weight format. The 0.8B public tag does
not expose an explicit Q4_K_M variant in Ollama's current catalog, so its
reported quantization may differ from the explicit Q4_K_M tags used for the
2B and 4B rows. Treat the results as an accuracy comparison of practical local
Ollama models, not as a perfectly controlled parameter-count experiment.
For a strict quantization comparison, keep the exact model and runtime fixed
and vary only the weight format.

## Runtime comparison worksheet

This lab runs one local GGUF file through two inference runtimes, using the same prompt and comparable settings. Results depend on the host GPU, drivers, runtime versions and context allocation, so students record their own machine's measurements.

## Prerequisites

- For Ubuntu 22.04 on amd64, follow the exact install commands below. On other systems, use the official [Ollama Linux guide](https://docs.ollama.com/linux) and [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).
- Obtain a GGUF chat model whose licence permits the planned use. Check its model card, file name, quantization, size, chat template and supported context before downloading.
- Keep enough disk space for the file and RAM/VRAM for the model plus runtime buffers and KV cache. Begin with an 8K context; increase only if the model and machine can support it.
- This lab uses loopback addresses (`127.0.0.1`). Do not bind these development servers to a public interface.

## Install on Ubuntu 22.04 (amd64)

These commands install the current Ollama release and build llama.cpp from source. The CPU build works without an NVIDIA GPU or CUDA toolkit. Allow several minutes for the llama.cpp build.

### 1. Install and verify Ollama

```bash
sudo apt update
sudo apt install -y curl
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama
ollama --version
sudo systemctl status ollama --no-pager
curl http://127.0.0.1:11434/api/tags
```

The final command should return JSON from Ollama. The installer creates and starts the system service on Linux; the `systemctl` command ensures it is enabled after reboot.

### 2. Build and install llama.cpp for CPU

```bash
sudo apt update
sudo apt install -y build-essential cmake git
mkdir -p "$HOME/src"
cd "$HOME/src"
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -S . -B build
cmake --build build --config Release --parallel "$(nproc)"
echo 'export PATH="$HOME/src/llama.cpp/build/bin:$PATH"' >> "$HOME/.bashrc"
source "$HOME/.bashrc"
llama-cli --version
llama-server --version
```

The executables are built in `~/src/llama.cpp/build/bin`; the PATH line makes `llama-cli` and `llama-server` available in future Bash terminals.

### Optional: build llama.cpp with NVIDIA CUDA

This option assumes the NVIDIA driver and CUDA Toolkit are already installed. Verify them first:

```bash
nvidia-smi
nvcc --version
```

If both commands work, build a separate CUDA-enabled copy:

```bash
cd "$HOME/src/llama.cpp"
cmake -S . -B build-cuda -DGGML_CUDA=ON
cmake --build build-cuda --config Release --parallel "$(nproc)"
echo 'export PATH="$HOME/src/llama.cpp/build-cuda/bin:$PATH"' >> "$HOME/.bashrc"
source "$HOME/.bashrc"
llama-cli --version
```

The CUDA build directory is placed first in `PATH` by the last line added to `.bashrc`. For NVIDIA driver and toolkit installation, follow NVIDIA's [CUDA download instructions](https://developer.nvidia.com/cuda-downloads) for Ubuntu 22.04; the supported package and driver combination depends on the GPU and installed driver.

## Run the lab

Use the manual walkthrough to inspect both APIs, or jump to the
[automated GPU run](#automated-gpu-run) for the timing comparison. Run
**Ollama first**, collect its measurements, unload the model and stop Ollama.
Then start **llama-server**. Running one at a time keeps GPU memory and compute
available for the runtime being measured.

The two manual chat requests use the same billing ticket. Look for
`billing` at the start of each answer. The follow-up gives the runtimes
more tokens to generate for the decode comparison. Record the actual
output length for each run because 128 tokens is the upper limit.

### 1. Prepare the shared GGUF

Open a **client terminal** in the root of the labs repository. Set `GGUF` to
the local file used by both runtimes. Change the example path if needed.

```bash
GGUF="$(realpath -e .models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf)"
stat -c '%n (%s bytes)' "$GGUF"
sha256sum "$GGUF"
ollama --version
llama-server --version
export OLLAMA_HOST=127.0.0.1:11434
M2_RUN="$(mktemp -d)"
printf 'Results directory: %s\n' "$M2_RUN"
```

Record the model repository, quantization, CPU, GPU and available VRAM, and OS.
Keep this terminal open for the rest of the lab.

### 2. Start Ollama and collect its results

In the client terminal, check `curl -fsS http://127.0.0.1:11434/api/version`.
If it returns a version, use the running server. If the port is free, open a
**server terminal** and leave `OLLAMA_HOST=127.0.0.1:11434 ollama serve` running.
Check the API again before importing the model.

Back in the client terminal, import the GGUF. If `ollama list` already shows
`m2-same-gguf`, choose an unused alias and substitute it in the Ollama commands.

```bash
printf 'FROM %s\nPARAMETER num_ctx 8192\n' "$GGUF" > "$M2_RUN/Modelfile"
ollama create m2-same-gguf -f "$M2_RUN/Modelfile"

for run in 0 1 2 3; do
  curl -fsS http://127.0.0.1:11434/api/chat \
    -H 'Content-Type: application/json' \
    -d '{
      "model": "m2-same-gguf",
      "messages": [{"role": "user", "content": "Route this support ticket to billing, engineering, or sales. Ticket: My invoice was charged twice. Start with the queue label. Then write a reply of about 60 words explaining what support should verify and what the customer can expect next."}],
      "stream": false,
      "think": false,
      "keep_alive": "5m",
      "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 128}
    }' > "$M2_RUN/ollama-$run.json" || break
  if [ "$run" = 0 ]; then ollama ps; fi
done
```

Run 0 warms up the model. The `ollama ps` output after warm-up shows the active
model name and CPU/GPU placement. Check that all four requests returned
nonempty JSON files before moving on.

### 3. Unload Ollama's model and stop the server

Run `ollama stop m2-same-gguf` in the client terminal, then check `ollama ps`
to confirm the lab model is gone. If you started `ollama serve` in the server
terminal, press **Ctrl+C** there. If you used the system service and nobody
else is using it, run `sudo systemctl stop ollama`. Restore it with
`sudo systemctl start ollama` after the lab if it was running beforehand.

### 4. Start llama-server and collect its results

In the client terminal, print the absolute path with `printf '%s\n' "$GGUF"`.
Paste that path into the command below and run it in the **server terminal**.

```bash
llama-server -m "/absolute/path/to/model.gguf" -c 8192 -np 1 -ngl all \
  --alias m2-same-gguf --host 127.0.0.1 --port 8080
```

`-ngl all` requests full GPU offload. Use `-ngl 0` for CPU or a layer count
for partial offload. Record the actual backend and placement from the startup
log when available. If you have to reduce the context, use the same value in
both runtimes and repeat the Ollama measurements.

In the **client terminal**, wait for the health check to succeed. Check that
`model_path` matches the path in the Modelfile's `FROM` line. In an interactive
`llama-cli` session, the startup banner shows the loaded file and quantization
on builds that display `model` and `ftype`.

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/props |
  python3 -c 'import json, sys; print(json.load(sys.stdin)["model_path"])'

for run in 0 1 2 3; do
  curl -fsS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
      "model": "m2-same-gguf",
      "messages": [{"role": "user", "content": "Route this support ticket to billing, engineering, or sales. Ticket: My invoice was charged twice. Start with the queue label. Then write a reply of about 60 words explaining what support should verify and what the customer can expect next."}],
      "temperature": 0,
      "seed": 42,
      "max_tokens": 128,
      "chat_template_kwargs": {"enable_thinking": false},
      "stream": false
    }' > "$M2_RUN/llama-cpp-$run.json" || break
  printf '\nRun %s\n' "$run"
  python3 -c 'import json, sys; c = json.load(sys.stdin)["choices"][0]; print(c["message"].get("content") or "No answer text (finish_reason={})".format(c.get("finish_reason")))' \
    < "$M2_RUN/llama-cpp-$run.json" || break
done
```

Both chat requests disable Qwen3 thinking so the 128-token budget goes to
the visible answer. The loop prints the answer text for each run and saves the full JSON in
`$M2_RUN`. Check that all four runs completed. Press **Ctrl+C** in the server
terminal to stop `llama-server`.

### 5. Compare warm runs

The results are in the directory printed as **Results directory** in step 1.
From the same client terminal, run `ls -l "$M2_RUN"`. Use `ollama-1.json`
through `ollama-3.json` and `llama-cpp-1.json` through `llama-cpp-3.json`.
The `*-0.json` files are the warm-up runs.

From the repository root, print the token counts, timings and median decode
speed for both runtimes:

```bash
python3 m2/summarize_runs.py "$M2_RUN"
```

If you opened a new terminal, pass the results directory printed in step 1
in place of `"$M2_RUN"`.

If you have `jq`, inspect the decode fields for a single run directly:

```bash
jq '{eval_count, eval_duration}' "$M2_RUN/ollama-1.json"
jq '.timings | {predicted_n, predicted_ms, predicted_per_second}' "$M2_RUN/llama-cpp-1.json"
```

| What you measure | Ollama | llama.cpp |
| --- | --- | --- |
| Tokens generated | `eval_count` | `predicted_n` |
| Time spent generating those tokens | `eval_duration` in nanoseconds | `predicted_ms` in milliseconds |
| Generation speed in tokens/s | `eval_count / (eval_duration / 1e9)` | `predicted_per_second` |

For example, Ollama generated 128 tokens in 391,652,000 ns (0.391652 s),
or about **326.8 tokens/s**. In the corresponding llama.cpp run, 128 tokens
took 351.907 ms (0.351907 s), or about **360.9 tokens/s**.
Higher tokens/s means faster generation after processing the prompt. Model
loading and prompt processing have their own timings.

Copy the median from `summarize_runs.py` for each runtime into **Output
tokens/s** in the table below. The examples above show a single run.
Get placement from the `ollama ps` output in step 2 and the llama.cpp startup
log in step 4. Peak VRAM is available from the automated run's GPU samples.

Chat templates and caching can change input token counts even with the same
user message. The automated run sends identical formatted prompt text to both
runtimes. Record any differences in settings or placement when interpreting
results.

| Runtime | Model file / quant | Context | CPU/GPU placement | Prompt tokens | Output tokens | Prompt time | Generation time | Output tokens/s | Peak VRAM |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ollama |  | 8192 |  |  |  |  |  |  |  |
| llama.cpp |  | 8192 |  |  |  |  |  |  |  |

The purpose is to learn how to make a controlled measurement on the target machine, not to establish a universal winner. See the [Ollama API](https://docs.ollama.com/api/chat), [Ollama Modelfile reference](https://docs.ollama.com/modelfile), and [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) for version-specific options.

## Automated GPU run

`benchmark.py` implements the experiment using native raw-completion APIs so both
runtimes receive exactly the same formatted prompt. It requires an already
downloaded Qwen3-0.6B Q8_0 GGUF and a CUDA llama-server build:

From the repository root, set `GGUF` as in step 1. Make sure ports 11434
and 8080 are free before starting. Stop any lab servers still running, using
step 3 for Ollama. Choose a fresh output directory for each run.

```bash
python3 m2/benchmark.py --gguf "$GGUF" \
  --llama-server "$(command -v llama-server)" --output m2/results/run-local-01
```

Compare the `medians` values in `m2/results/run-local-01/results.json`. The
same directory contains the server logs.

It starts the servers sequentially on loopback, imports a temporary Ollama model
alias, saves warm-up and three repetitions with native timing fields and complete
outputs, captures placement and startup logs, then unloads/removes the alias and
stops its servers. It refuses to reuse existing servers or overwrite a run folder.
Do not run alongside another GPU job. Cache behavior and implementation details
can still differ; inspect prompt token counts before comparing prefill time.

## Lab · CUDA expert caching with llama.cpp and Qwen3.5 MoE

Run the sparse [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) GGUF on an NVIDIA GPU while keeping its expert tensors in host memory and caching frequently used experts in VRAM. This demonstrates GPU expert caching and CPU/RAM offload. The GGUF remains memory-mapped from disk, so the operating system may page weights from NVMe; this is not a dedicated SSD-to-GPU streaming engine like Strata.

### Requirements and setup

Use Linux with an NVIDIA GPU, a CUDA toolkit supported by the current [llama.cpp CUDA backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/CUDA.md), sufficient system RAM or NVMe-backed memory mapping for the chosen GGUF, and a recent llama.cpp build with the MoE cache option. Qwen3.5-35B-A3B is the sparse MoE variant; use a quantized GGUF and keep its quantization identical across runs.

Build llama.cpp with CUDA enabled:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

Set `MODEL` to the path of a compatible Qwen3.5-35B-A3B GGUF. First run without an expert cache to establish the baseline, keeping the MoE experts on the CPU and placing the remaining layers on the GPU:

```bash
MODEL=/path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf
./build/bin/llama-cli -m "$MODEL" -ngl 99 -cmoe -c 4096 -n 128 -p "Explain mixture-of-experts inference in three sentences."
```

Then repeat with a 4096 MiB device expert cache:

```bash
./build/bin/llama-cli -m "$MODEL" -ngl 99 -cmoe --moe-cache-mib 4096 -c 4096 -n 128 -p "Explain mixture-of-experts inference in three sentences."
```

Adjust `--moe-cache-mib` to fit the free VRAM after accounting for non-expert layers, the KV cache and compute buffers. Check the startup log to confirm the CUDA backend is active and that experts are placed on the host. If this build does not recognize `-cmoe` or `--moe-cache-mib`, update llama.cpp and inspect `llama-cli --help`; cache options can vary by version.

### Compare and record

Use the same prompt, context, generation length and sampling settings for each run. Record llama.cpp revision, GGUF source and quantization, GPU model and VRAM, system RAM, cold/warm status, time to first token, decode tokens/s, peak VRAM/RAM, and SSD reads where measurable. Compare no cache against several cache sizes. Expect cache benefits mainly during small-batch token generation; results depend on RAM bandwidth, PCIe transfer speed and the model's expert routing.

### Measured runs · local CUDA MoE cache

The Qwen3-Coder row is the original fallback measurement. At that time, Qwen3.5-35B-A3B was not available locally: its roughly 22 GB GGUF was downloading at about 1 MB/s, so the transfer was stopped. Once the full Qwen3.5 file had downloaded, the same local CUDA MoE-cache experiment was repeated with it. Both result rows are on the RTX 5060 Ti and use the same llama.cpp CUDA commit and 4,096 MiB expert cache.

The experiment uses a 2,048-token context and 16-token output limit, scores the same 120 M15 tickets with the M2 instructions and two examples, temperature 0 and seed 42, and excludes one warm-up request from latency. Accuracy is exact label match; latency is the full local HTTP request and response time.

| Model | Expert cache | Correct | Accuracy | Median latency | Mean latency | Baseline device use | Peak device use | Increase during run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-Coder 30B Q4_K_M | 4,096 MiB | 113/120 | 94.2% | 704 ms | 684 ms | 1,170 MiB | 6,682 MiB | 5,512 MiB |
| Qwen3.5-35B-A3B Q4_K_M | 4,096 MiB | 98/120 | 81.7% | 877.39 ms | 891.66 ms | 1,207 MiB | 7,445 MiB | 6,238 MiB |

Peak and baseline are total device readings from `nvidia-smi`, not process-isolated VRAM accounting. This run tests one cache size and has no uncached control, so it does not establish a speedup over the no-cache baseline.

The Qwen3-Coder row is the original fallback measurement; it stays here so the now-completed Qwen3.5 run can be compared on the same RTX 5060 Ti. The new report adds the hard-ticket score (18/20), zero invalid outputs, 2.24 visible output tokens/s and all 120 per-ticket predictions. It uses the same llama.cpp CUDA commit `616c931`, M2 prompt, 2,048-token context, 16-token limit, temperature 0, seed 42, one excluded warm-up and 4,096 MiB expert cache. Qwen3.5 scored 15 fewer tickets correctly and its median request latency was 173 ms higher than the Qwen3-Coder result. This compares two different models; it does not measure a cache speedup. The 22,285,080,384-byte GGUF came from [`bartowski/Qwen_Qwen3.5-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF) at revision `3d2a22d4eb631b9c8fd2be94599dc2fd84b4a595`, with SHA-256 `2f2df1e8b2e92b642c1850ea1734b341cc8ca5098c42cc0a8b8c436a8d4751ab`. The report and startup log are saved under [`results/moe-qwen35-35b-a3b/`](results/moe-qwen35-35b-a3b/).

Reproduce the Qwen3.5 measurement from the companion repository root:

```bash
python m2/moe_cache_benchmark.py \
  --gguf .models/qwen35-35b-a3b-q4km/Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf \
  --llama-server "$(command -v llama-server)" \
  --cache-mib 4096 --port 18085 \
  --output m2/results/moe-qwen35-35b-a3b/qwen35-35b-a3b-q4km-cache4096.json
```

[llama.cpp MoE cache documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) · [Qwen3.5 GGUF conversion support](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py) · [Reference SSD-streaming experiment on Hugging Face](https://huggingface.co/blog/moe-expert-streaming)

### Related implementation: Strata

[Strata documentation](https://strata.amperor.ai/docs/) · [Source code](https://github.com/amperor-org/amperor-strata)

Strata runs supported sparse MoE models from MLX checkpoints on Apple Silicon. It builds a paged expert store on the first load, keeps a configurable working set resident, and streams other experts from SSD. It is a comparison/reference implementation for local SSD streaming, not a CUDA runner.

Quick start on a compatible Mac:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'amperor-strata[mlx]'
strata bench --model mlx-community/Qwen3-30B-A3B-4bit --target-ram 16
```

The benchmark downloads the model, builds the expert store (cached under `~/.cache/strata`), then reports fit, throughput and fidelity. From Python, call `strata.load("mlx-community/GLM-4.5-Air-4bit", target_ram_gb=16)` and then `model.generate(prompt, max_tokens=256)` or iterate over `model.stream(prompt)`. A Hugging Face model ID or a local MLX model directory can be used. Check the [requirements and CLI options](https://strata.amperor.ai/docs/) before choosing a model.
