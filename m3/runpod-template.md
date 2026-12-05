# RunPod template · Corso Local Models GPU Lab

This template uses the pinned CUDA image already used by the M3 RunPod experiment. The image includes a CUDA-built `llama.cpp` server, JupyterLab, Python 3.11, PyTorch, the Hugging Face CLI, and supporting tools. The M3 notebook still prepares the exact pinned upstream llama.cpp build used for its reproducible benchmark.

## Template settings

- **Template name:** Corso Local Models GPU Lab
- **RunPod template ID:** `8zyqost295` (saved in the account that owns this template)
- **Container image:** `ghcr.io/n3k00oo/llama-open-webui@sha256:7c4a9e6b3f6764c3f52c94d4f161df73495a3bde84da0aa3a9541f95cec62f1c`
- **Ports:** `22/tcp` (SSH), `8889/http` (JupyterLab)
- **Container disk:** 60 GB
- **Persistent Pod volume:** 100 GB at `/workspace`
- **Startup environment:** `START_LLAMA_SERVER=False`, `START_SEARXNG=False`, `ENABLE_RAG_STACK=False`, `DISABLE_RAG_STACK=True`, `SYNC_VENV_TO_WORKSPACE=False`

The template keeps large models, reports and course files under `/workspace`, which survives stopping and restarting the same Pod. Terminating the Pod deletes its attached storage. Keep a copy of reports you need before termination.

## Launch and open the lab

1. In RunPod, open **Pods → Deploy** and select **My Templates → Corso Local Models GPU Lab**.
2. Select one NVIDIA GPU. For the measured Qwen3.5-35B-A3B Q4_K_M benchmark, use an **A40 with 48 GB VRAM**. The report measured 20,684 MiB of additional peak VRAM with full GPU offload. Smaller models can run on smaller GPUs.
3. Keep the template's 60 GB container disk and 100 GB `/workspace` volume for the 22.3 GB 35B-A3B GGUF and other lab artifacts.
4. Deploy the Pod. Open the **Connect** panel and select JupyterLab on port `8889`. JupyterLab uses a generated access token; read it in the Pod logs or, from a terminal, with `tail -n 50 /workspace/logs/jupyterlab.log`.
5. In a JupyterLab terminal, clone the companion lab repository once:

   ```bash
   cd /workspace
   git clone https://github.com/thimotyb/corso-local-models-labs.git
   cd corso-local-models-labs
   ```

6. Open the notebooks in the relevant module directory. Install that lab's `requirements.txt` in the image's `/venv` only when its README says to. Several labs pin incompatible Transformers, PyTorch, or vLLM versions; use the documented isolated environment for those experiments rather than upgrading the shared base environment.
7. For the reproducible M3 comparison, run `m3/01_runpod_bf16_baseline.ipynb` in Jupyter on your laptop, using the local kernel. If you already launched the Pod from this template, set `M3_EXISTING_POD_ID` to its ID before starting the local Jupyter process and provide the matching SSH public key as `PUBLIC_KEY` when you deploy. The notebook verifies the Pod GPU, downloads the pinned llama.cpp CUDA layers and selected model, runs the same 120 tickets and saves the JSON report locally. The notebook deletes the benchmark Pod after saving the report, including a Pod launched manually from this template, to stop GPU charges. Set `M3_KEEP_EXISTING_POD=true` before starting the local notebook kernel only when you want to keep a manually launched Pod for other labs; it will remain billable until stopped.

## Model and GPU choices

The template does not download a model at boot. This avoids spending time and volume space on a model a lab may not use. Select a model in the M3 notebook with `M3_MODEL_KEY`; its candidates include Qwen3.5 0.8B BF16 and Q4_K_M GGUF models through Qwen3.5-35B-A3B Q4_K_M. The notebook prints each model's Hub repository and revision and checks the downloaded file hash before benchmarking.

The recorded A40 result for Qwen3.5-35B-A3B Q4_K_M was 98/120 tickets (81.7%), with 18/20 hard tickets correct, median label latency 117.79 ms, 7.59 visible output tokens/s and 20,684 MiB additional peak VRAM. It used the pinned llama.cpp build `b12888` (`713fee7fb`). These are workload-specific measurements, not a guarantee for other GPUs or models.

## Troubleshooting and cleanup

- If JupyterLab is still starting, check `/workspace/logs/jupyterlab.log` and the Pod logs.
- If SSH reports `Permission denied (publickey)`, set the `PUBLIC_KEY` environment variable when deploying the Pod to the contents of the matching local `.pub` file. Keep the private key on your computer.
- If the GPU is not visible, check `nvidia-smi` in a Jupyter terminal and make sure an NVIDIA GPU was selected.
- Stop the Pod when pausing. Terminate it when finished and after saving reports. The persistent volume is attached to that Pod; download needed results first. The M3 notebook saves its JSON report on the laptop, then terminates its benchmark Pod by default. Set `M3_KEEP_EXISTING_POD=true` only when you intentionally want to retain a manually launched Pod and its working files.
