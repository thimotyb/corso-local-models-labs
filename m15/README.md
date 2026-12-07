# Lab: compact local judges and decision models

Measure and compare small local models that **judge, classify or route** instead of writing text. The case is support-ticket triage with three typed questions per ticket:

| Question | Type | Answers |
| --- | --- | --- |
| Which team should handle this ticket? | choice | billing, engineering, sales |
| Does the customer need a resolution within 24 hours? | yes/no | yes, no |
| Does the customer explicitly ask for a refund or a credit back? | yes/no | yes, no |

`data/tickets.jsonl` has 120 synthetic tickets (no personal data): 100 built from templates and 20 hand-written to be hard (negations such as "I do not want a refund", refunds that are implied, urgency without keywords). Each ticket stores its correct answers.

## Backends compared

| Backend | What it is | Runs on |
| --- | --- | --- |
| `opendecider` | [OpenDecider](https://github.com/manjunathshiva/opendecider): small open-weight **decision model** that reads option probabilities in one forward pass (nano ~0.4B, small 4B). Apache-2.0. | CPU for nano; GPU advised for small |
| `llm` | A general **chat model** prompted to answer in JSON with probabilities, through any OpenAI-compatible endpoint (Ollama, vLLM, LiteLLM). | Ollama / GPU |
| `xgboost` | A classical **classifier**: TF-IDF words + gradient-boosted trees, trained on the labels (5-fold, out-of-fold predictions). | CPU |

All of them implement one small interface (`judge.py`): `judge(state, questions) -> Verdict` with typed answers and probabilities. Thresholds and routing are ordinary code (`decide`, `cascade.py`).

## Setup

From the repository root, with the virtual environment active:

```bash
pip install -r m15/requirements.txt
cd m15
python -m pytest -q          # 11 tests, no model download or key needed
```

## Run

```bash
python run_bench.py --backend xgboost     --label xgboost-tfidf
python run_bench.py --backend opendecider --label opendecider-nano          # downloads ~0.8 GB on first use
OPENDECIDER_MODEL=manjunathshiva/opendecider-small \
  python run_bench.py --backend opendecider --label opendecider-small       # needs: pip install "opendecider[small]", GPU advised

# general chat model through Ollama (or a LiteLLM gateway: set JUDGE_BASE_URL and use a logical model name)
JUDGE_MODEL=gemma4:12b python run_bench.py --backend llm --label gemma-12b

python report.py                                  # comparison table on the tickets every backend answered
python analyze.py                                # all numbers, by kind of ticket, reliability, cascade replay
```

Results are stored in `results/<label>.json`, one row per ticket, so any analysis can be re-run without calling a model again. Everything measured for the course is saved here:

| File | Content |
| --- | --- |
| `data/tickets.jsonl` | The 120 tickets with their correct answers (ids 0-99 template-built, 100-119 hand-written and hard). |
| `results/opendecider-nano.json`, `xgboost-tfidf.json`, `gemma-12b.json` | Per-ticket probabilities, latency and errors of each reference run. |
| `results/summary.json` | Every number used in the course (metrics, latency, accuracy by kind of ticket, reliability bins, cascade replay). Produced by `analyze.py`. |
| `results/REPORT.md`, `results/ERRORS.md` | The same results as readable tables, and the hand-written tickets each backend gets wrong. |
| `runs/environment.json` | Machine, library versions, model revision and provenance of each run. |

The `gemma-12b` file comes from an earlier run on a different (GPU) machine and covers 49 tickets; see `runs/environment.json`.

## Sweet-spot lab: the judges next to the Qwen routers (GPU machine)

`routing_sweetspot.py` measures the **team** question only, as the Qwen models of M3-M7 do, and records correct labels, median latency per ticket and additional peak device VRAM (sampled every 50 ms, as `m4/routing_memory.py`). `data/tickets_it.jsonl` is the Italian translation of the same 120 tickets (same labels and ids), built by `data/translate_it.py`.

```bash
cd m15
# OpenDecider-nano on the GPU, FP32 (evaluated precision) and BF16
python routing_sweetspot.py --backend opendecider --lang en --output results/routing/opendecider-en.json
python routing_sweetspot.py --backend opendecider --dtype bfloat16 --lang en --output results/routing/opendecider-en-bf16.json
# XGBoost on the CPU: use the CPU-only build in its own environment, because
# the default build opens a ~128 MiB CUDA context even with device='cpu'
python -m venv ../.venv-m15-cpu && ../.venv-m15-cpu/bin/pip install xgboost-cpu scikit-learn numpy python-dotenv
../.venv-m15-cpu/bin/python routing_sweetspot.py --backend xgboost --lang en --output results/routing/xgboost-en.json
# XGBoost on the GPU (default build)
python routing_sweetspot.py --backend xgboost --xgb-device cuda --lang en --output results/routing/xgboost-en-cuda.json
# Italian tickets
python routing_sweetspot.py --backend opendecider --dtype bfloat16 --lang it --output results/routing/opendecider-it-bf16.json
python routing_sweetspot.py --backend opendecider --dtype bfloat16 --lang it --question-lang it --output results/routing/opendecider-it-bf16-question-it.json
../.venv-m15-cpu/bin/python routing_sweetspot.py --backend xgboost --lang it --output results/routing/xgboost-it.json
../.venv-m15-cpu/bin/python routing_sweetspot.py --backend xgboost --lang it --train-lang en --output results/routing/xgboost-it-trained-en.json
cd .. && python m4/routing_memory.py --setup bf16 --dataset m15/data/tickets_it.jsonl --output m15/results/routing/qwen35-bf16-it.json
```

Reference results on the RTX 5060 Ti (team question, 120 tickets):

| Configuration | English | Italian | Median latency | Extra VRAM |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B BF16, Transformers (M4 reference) | 88 (19/20 hard) | 84 (16/20) | 152 ms | 1,665 MiB |
| OpenDecider-nano BF16, GPU | 112 (20/20) | 76 (13/20); 80 with the question in Italian | 20 ms | 1,016 MiB |
| OpenDecider-nano FP32, GPU | 111 (19/20) | 76 (13/20) | 18 ms | 1,786 MiB |
| XGBoost on TF-IDF, CPU, 5 folds | 103 (5/20) | 102 (7/20); 38 if trained on English | 0.45 ms | 0 MiB |
| XGBoost on TF-IDF, GPU, 5 folds | 105 (6/20) | – | 1.94 ms | 220 MiB |

The course draws these points on the sweet-spot chart of M7 (M15, section 7.3).

## Metrics

- **Accuracy**: share of correct top answers.
- **ECE** (expected calibration error, 10 bins): average gap between stated confidence and actual accuracy; 0 is perfect. A judge that says 0.9 should be right nine times in ten.
- **Brier score**: mean squared error of the probability vector; combines accuracy and calibration.
- **acc@c / cov@c**: accuracy and share of answers when confidence is at least `c` (0.7 by default). Coverage is how much work the judge can do alone; accuracy when confident says whether its confident answers can be trusted.

Accuracy alone hides the failure that matters in a routed system: a judge that is wrong *and certain* never triggers escalation.

## Exercises

1. Run the three backends and read `report.py`. Which one is best on accuracy? On calibration? On speed?
2. Open `data/tickets.jsonl` lines 101 to 120 (the hand-written tickets) and find which ones each backend gets wrong.
3. Tune a cascade offline: `cascade.replay([...], items, threshold)` on stored results shows, for each threshold, how accurate the automatic answers are and how many go to a person.
4. Rewrite a question in `run_bench.py` (for example make "urgent" compound) and measure the change.
5. Replace the tickets with 100 examples of your own domain and repeat. Keep the answers you stored, they are your evaluation set.

For a complete review and monitoring policy, continue with the separate M16
course module on human review and sampling. It distinguishes the low-confidence review queue from random audits of
high-confidence automatic decisions and shows how to report quality by segment.

## Notes

- Calibration is a property of a model *on a task*: re-measure when the model, the quantization or the wording of a question changes.
- A failure of the backend raises an error and is recorded as an error row; it is never converted into a "no".
- Model weights are downloaded from Hugging Face on first use. Apache-2.0 for the OpenDecider package; check the model card of each model you use.
