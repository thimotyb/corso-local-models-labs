"""Measure OpenDecider and XGBoost on the team-routing task, as the Qwen models in M3-M7.

The earlier modules route each ticket to a team with a Qwen model and record
correct labels, median request latency and additional peak device VRAM on the
same 120 tickets. This script records the same three numbers for the two
non-generative backends of M15, so they can be drawn on the same sweet-spot
chart, and repeats them on the Italian translation of the tickets.

    # OpenDecider-nano on the GPU, FP32 (as the model was evaluated) and BF16
    python routing_sweetspot.py --backend opendecider --lang en --output results/routing/opendecider-en.json
    python routing_sweetspot.py --backend opendecider --lang it --output results/routing/opendecider-it.json
    python routing_sweetspot.py --backend opendecider --dtype bfloat16 --lang en --output results/routing/opendecider-en-bf16.json
    python routing_sweetspot.py --backend opendecider --dtype bfloat16 --lang it --output results/routing/opendecider-it-bf16.json
    # Italian tickets with the question and team descriptions also in Italian
    python routing_sweetspot.py --backend opendecider --dtype bfloat16 --lang it --question-lang it --output results/routing/opendecider-it-bf16-question-it.json
    # XGBoost on TF-IDF features, CPU only (pip install xgboost-cpu), 5-fold out-of-fold predictions
    python routing_sweetspot.py --backend xgboost --lang en --output results/routing/xgboost-en.json
    python routing_sweetspot.py --backend xgboost --lang it --output results/routing/xgboost-it.json
    # The same classifier trained and run on the GPU (default xgboost build)
    python routing_sweetspot.py --backend xgboost --xgb-device cuda --lang en --output results/routing/xgboost-en-cuda.json
    # XGBoost trained on the English tickets and asked to route the Italian ones
    python routing_sweetspot.py --backend xgboost --lang it --train-lang en --output results/routing/xgboost-it-trained-en.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryFile

from judge import Choice
from metrics import TEAMS
from run_bench import QUESTIONS

HERE = Path(__file__).resolve().parent
DATA = {'en': HERE / 'data/tickets.jsonl', 'it': HERE / 'data/tickets_it.jsonl'}
SAMPLE_MS = 50
GPU_MEMORY = ['nvidia-smi', '-i', '0', '--query-gpu=memory.used', '--format=csv,noheader,nounits']
TEAM_QUESTION = {'en': [q for q in QUESTIONS if q.id == 'team']}
# The same question and team descriptions in Italian. The labels stay in
# English, because they are the values the router returns.
TEAM_QUESTION['it'] = [Choice('team', 'Quale team deve gestire questo ticket?', TEAMS, {
    'billing': 'Addebiti, rimborsi, fatture, abbonamenti',
    'engineering': 'Errori, crash, interruzioni del servizio, problemi di accesso, bug',
    'sales': 'Preventivi, piani, upgrade, sconti, contratti'})]


def load(lang: str) -> tuple[list[dict], bytes]:
    source = DATA[lang].read_bytes()
    return [json.loads(line) for line in source.splitlines() if line.strip()], source


def run_opendecider(items: list[dict], model_id: str, dtype: str, question_lang: str) -> tuple[list[dict], dict]:
    # Load the decision model on the GPU, in FP32 (its evaluated precision) or BF16.
    # Ask only the team question, so one call per ticket matches the single
    # routing label that the Qwen models generate in M3-M7.
    import torch
    from opendecider import load as load_model
    from opendecider_judge import OpenDeciderJudge

    model = load_model(model_id, device='cuda', dtype=dtype)
    judge = OpenDeciderJudge(model_id, model=model)
    question = TEAM_QUESTION[question_lang]
    judge.judge(items[0]['text'], question)                # warm-up, not timed
    rows = []
    for item in items:
        # Time the whole call; synchronize so queued GPU work is included.
        torch.cuda.synchronize()
        start = time.perf_counter()
        verdict = judge.judge(item['text'], question)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000
        answer = verdict['team']
        rows.append(dict(id=item['id'], team=item['team'], hard=item.get('hard', False),
                         answer=answer.value, confidence=max(answer.probabilities.values()),
                         latency_ms=latency_ms))
    import opendecider
    return rows, dict(model_id=model_id, device='cuda', dtype=dtype, question_lang=question_lang,
                      opendecider_version=opendecider.__version__, torch_version=torch.__version__)


def run_xgboost(items: list[dict], train_items: list[dict] | None, device: str) -> tuple[list[dict], dict]:
    # TF-IDF on single words and word pairs, then 120 boosted trees of depth 3,
    # as in baseline_xgboost.py. Without train_items every ticket is predicted
    # by a model fitted on the other four folds; with train_items one model is
    # fitted on that whole set (for example the English tickets) and asked to
    # route every ticket in items (for example the Italian ones).
    # On the CPU use the CPU-only build (pip install xgboost-cpu): the default
    # build opens a CUDA context of about 128 MiB even with device='cpu', which
    # a CPU router would not pay. device='cuda' needs the default build.
    import numpy as np
    import sklearn
    import xgboost
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedKFold
    from xgboost import XGBClassifier

    def fit(train):
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        model = XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.1, verbosity=0,
                              device=device)
        model.fit(vec.fit_transform([t['text'] for t in train]),
                  np.array([TEAMS.index(t['team']) for t in train]))
        return vec, model

    if train_items is None:
        y = np.array([TEAMS.index(i['team']) for i in items])
        splits = StratifiedKFold(5, shuffle=True, random_state=14).split(items, y)
        plan = [([items[k] for k in train], test) for train, test in splits]
        scheme = '5-fold stratified out-of-fold, random_state=14'
    else:
        plan = [(train_items, range(len(items)))]
        scheme = f'trained on all {len(train_items)} tickets of the training language'
    rows = {}
    for train, test in plan:
        vec, model = fit(train)
        model.predict_proba(vec.transform([items[0]['text']]))     # warm-up, not timed
        for k in test:
            # Time one ticket at a time: vectorize the text and predict, which
            # is the work a router does for each incoming ticket.
            item = items[k]
            start = time.perf_counter()
            proba = model.predict_proba(vec.transform([item['text']]))[0]
            latency_ms = (time.perf_counter() - start) * 1000
            probs = dict.fromkeys(TEAMS, 0.0)
            for col, cls in enumerate(model.classes_):
                probs[TEAMS[cls]] = float(proba[col])
            answer = max(probs, key=probs.get)
            rows[k] = dict(id=item['id'], team=item['team'], hard=item.get('hard', False),
                           answer=answer, confidence=probs[answer], latency_ms=latency_ms)
    return [rows[k] for k in sorted(rows)], dict(
        device=device, training=scheme, xgboost_version=xgboost.__version__,
        sklearn_version=sklearn.__version__,
        model_setup='TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); '
              'XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.1)')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backend', choices=['opendecider', 'xgboost'], required=True)
    parser.add_argument('--lang', choices=['en', 'it'], default='en', help='language of the routed tickets')
    parser.add_argument('--train-lang', choices=['en', 'it'],
                        help='xgboost only: train on all tickets of this language instead of 5 folds')
    parser.add_argument('--model-id', default='manjunathshiva/opendecider-nano')
    parser.add_argument('--xgb-device', choices=['cpu', 'cuda'], default='cpu',
                        help='xgboost only: train and predict on the CPU or on the GPU')
    parser.add_argument('--question-lang', choices=['en', 'it'], default='en',
                        help='opendecider only: language of the question and team descriptions')
    parser.add_argument('--dtype', choices=['float32', 'bfloat16'], default='float32',
                        help='opendecider only: weight precision on the GPU')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    items, source = load(args.lang)
    train_items = load(args.train_lang)[0] if args.train_lang else None

    # Device VRAM as in m4/routing_memory.py: the median of five idle readings,
    # then the peak sampled every 50 ms while the model loads and routes.
    idle = []
    for _ in range(5):
        idle.append(int(subprocess.check_output(GPU_MEMORY, text=True).strip()))
        time.sleep(SAMPLE_MS / 1000)
    idle_mib = statistics.median(idle)
    with TemporaryFile(mode='w+') as log:
        sampler = subprocess.Popen([*GPU_MEMORY, f'--loop-ms={SAMPLE_MS}'], stdout=log)
        try:
            if args.backend == 'opendecider':
                rows, extra = run_opendecider(items, args.model_id, args.dtype, args.question_lang)
            else:
                rows, extra = run_xgboost(items, train_items, args.xgb_device)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
        log.seek(0)
        samples = [int(line) for line in log if line.strip().isdigit()]
    # A CPU-only backend may leave device memory unchanged: report 0, not noise.
    peak_mib = max(samples)
    additional = max(0, peak_mib - idle_mib)

    report = dict(
        setup=f'{args.backend}-{args.lang}' + ('-bf16' if args.backend == 'opendecider' and args.dtype == 'bfloat16' else '')
              + ('-question-it' if args.backend == 'opendecider' and args.question_lang == 'it' else '')
              + ('-cuda' if args.backend == 'xgboost' and args.xgb_device == 'cuda' else '') + (f'-trained-{args.train_lang}' if args.train_lang else ''),
        backend=args.backend, lang=args.lang, train_lang=args.train_lang,
        question='team', dataset=DATA[args.lang].relative_to(HERE.parent).as_posix(),
        dataset_sha256=hashlib.sha256(source).hexdigest(),
        gpu=subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=name', '--format=csv,noheader'],
                                    text=True).strip(),
        sample_interval_ms=SAMPLE_MS, idle_samples_mib=idle, peak_device_mib=peak_mib,
        additional_peak_mib=additional, sampled_points=len(samples), tickets=len(rows),
        median_label_latency_ms=statistics.median(r['latency_ms'] for r in rows),
        correct=sum(r['answer'] == r['team'] for r in rows),
        hard_correct=sum(r['hard'] and r['answer'] == r['team'] for r in rows),
        invalid=sum(r['answer'] not in TEAMS for r in rows),
        **extra, cases=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('cases', 'idle_samples_mib')}, indent=2))


if __name__ == '__main__':
    main()
