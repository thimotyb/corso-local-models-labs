# Modelfile variants

A `Modelfile` is a recipe that turns a base model into a named Ollama model with its own defaults. It does **not** change the trained weights: variants made from the same `FROM` share the same weight blob on disk and differ only in their system message, example turns and parameters. Reference: [Ollama Modelfile docs](https://docs.ollama.com/modelfile).

## The examples

| Folder | Model name | What it shows |
| --- | --- | --- |
| `01-italian-assistant` | `m2-italian` | `SYSTEM` message and a lower `temperature`: a concise assistant that answers in Italian. |
| `02-deterministic` | `m2-deterministic` | `temperature 0` + `seed`: the same prompt gives the same answer. |
| `03-creative` | `m2-creative` | Higher `temperature`, `top_p`, `repeat_penalty`: more varied wording. |
| `04-long-context` | `m2-long-context` | `num_ctx 32768`: a larger context window, and more memory. |
| `05-few-shot-classifier` | `m2-classifier` | `MESSAGE` example turns + strict `SYSTEM`: answers with one label only. |
| `06-from-gguf` | `m2-qwen3-gguf` | `FROM` a local `.gguf` file downloaded from Hugging Face. |

Variants 01–05 start from `gemma4:e2b` (`ollama pull gemma4:e2b`). Change `FROM` to use another model.

## Main instructions

| Instruction | Purpose |
| --- | --- |
| `FROM` | Base: an Ollama model name, or a path to a `.gguf` file. Required. |
| `SYSTEM` | Default system message. |
| `MESSAGE user/assistant` | Example turns prepended to every conversation (few-shot). |
| `PARAMETER` | Defaults: `temperature`, `seed`, `top_p`, `top_k`, `num_ctx`, `num_predict`, `repeat_penalty`, `stop`. |
| `TEMPLATE` | Prompt format (chat template). Usually inherited from the base model or the GGUF. |
| `ADAPTER` | A LoRA adapter applied on top of the base weights (see M7). |

## Try it

From the repository root:

```bash
cd m2/modelfiles/01-italian-assistant
ollama create m2-italian -f Modelfile
ollama run m2-italian "What is a context window?"
cd -
```

Create all variants at once, with the names of the table:

```bash
for pair in 01-italian-assistant:m2-italian 02-deterministic:m2-deterministic \
            03-creative:m2-creative 04-long-context:m2-long-context \
            05-few-shot-classifier:m2-classifier 06-from-gguf:m2-qwen3-gguf; do
  (cd "m2/modelfiles/${pair%%:*}" && ollama create "${pair##*:}" -f Modelfile)
done
```

Inspect and manage them:

```bash
ollama list                              # all variants share the base weight blob
ollama show m2-italian                   # parameters, capabilities, system message
ollama show m2-italian --modelfile       # the effective Modelfile
ollama ps                                # loaded models: size, CPU/GPU, context
ollama rm m2-creative                    # remove a variant (the base stays)
```

Compare variants on the same prompt (standard library only):

```bash
python m2/modelfiles/compare_variants.py
python m2/modelfiles/compare_variants.py --models m2-deterministic m2-creative --repeat 3
python m2/modelfiles/compare_variants.py --models m2-classifier --prompt "Outlook non si apre dopo l'aggiornamento"
```

In our run `m2-italian` answered the English question in Italian, `m2-classifier` returned `software` for the Outlook ticket and `network` for a Wi-Fi ticket, and `m2-deterministic` gave the same text on every run.

## Importing a GGUF (variant 06)

Download the file first:

```bash
mkdir -p .models/qwen3-0.6b
curl -L -o .models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf \
  https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
cd m2/modelfiles/06-from-gguf && ollama create m2-qwen3-gguf -f Modelfile && cd -
```

Ollama copies the weights into its own store. Check which chat template it uses:

```bash
curl -s http://localhost:11434/api/show -d '{"model":"m2-qwen3-gguf"}' | python3 -c \
  'import json,sys; d=json.load(sys.stdin); print(d.get("template_source")); print(d["template"][:300])'
```

With Ollama 0.40.16, `template_source` was `gguf_chat_template`: the Jinja template embedded in the GGUF was used, and a `TEMPLATE` instruction we added was not applied. `ollama show --modelfile` printed `TEMPLATE {{ .Prompt }}` anyway, so do not rely on that line: check `/api/show`. Older versions, or GGUF files without an embedded template, need an explicit `TEMPLATE`.

The same file can be served by llama.cpp: see `m2/02_llama_cpp_python.ipynb`.

## Context and memory (variant 04)

`num_ctx` reserves the KV cache for that many tokens. Measured with `ollama ps` on a CPU-only machine:

| Model | `num_ctx` 8192 | `num_ctx` 32768 |
| --- | ---: | ---: |
| `m2-qwen3-gguf` (Qwen3-0.6B Q8_0) | 1.6 GB | 4.5 GB |
| `gemma4:e2b` | 6.5 GB | 6.5 GB |

For Qwen3-0.6B the growth matches the KV cache formula of M3 (28 layers × 8 KV heads × 128 dimensions × 2 × 2 bytes ≈ 112 KiB per token). The Gemma model reported the same size: how much the context costs depends on the architecture, so measure it on the model you will deploy.

## Exercises

1. Change `SYSTEM` in `01-italian-assistant` to answer in English and as a bulleted list; recreate with the same name and compare.
2. Run `compare_variants.py --models m2-creative --repeat 3`, then the same with `m2-deterministic`.
3. Add a fifth label (`printing`) to `05-few-shot-classifier` with one `MESSAGE` example, and test tickets about printers.
4. Override a default for one request: `ollama run m2-deterministic`, then `/set parameter temperature 1` inside the session.
5. Create `m2-qwen3-gguf` with `num_ctx 32768` and check `ollama ps`.
