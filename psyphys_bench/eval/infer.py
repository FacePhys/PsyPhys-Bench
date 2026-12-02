"""Run a model on PsyPhys-Bench through an OpenAI-compatible chat API (vLLM, SGLang, or a provider's endpoint).

    python -m psyphys_bench.eval.infer --model psyphys_bench/configs/models/qwen3.5-27b.yaml \
        --endpoint http://HOST:PORT/v1 --index INDEX_DIR --data DATA_DIR --out RUN_DIR
        [--tier signal|state|vv100|all] [--subset lite|full] [--limit-per-group N] [--dry-run]

--model is one of the paper's run configs (psyphys_bench/configs/models/, README there) or your own in that format;
--endpoint (repeatable) replaces the config's endpoints.

Requests are the paper's main setting: timestamped frames as an image list ('<t seconds>' before each frame), the
prompts of configs/prompts/signal.yaml (signal tier, one form) and state.yaml (state tier, three
forms: default, reversed option order, direct). One record per request is appended to
RUN_DIR/<tier>/predictions.jsonl; rerunning resumes, and a finished request whose content changed is an error.
Score with `python -m psyphys_bench.eval.score RUN_DIR --index INDEX_DIR --data DATA_DIR`.
"""
import argparse
import concurrent.futures as cf
import itertools
import json
import threading
import time
from pathlib import Path

import yaml

from psyphys_bench.eval import client as client_mod, data, prompts
from psyphys_bench.eval.schema import Frames

STYLES = {'signal': 'signal', 'state': 'state', 'vv100': 'signal'}


def tier_config(cfg, tier):
    """The config for one tier: `generation_by_tier[tier]` (vv100: the signal tier's) merged over `generation`."""
    extra = (cfg.get('generation_by_tier') or {}).get(STYLES[tier], {})
    return dict(cfg, generation={**(cfg.get('generation') or {}), **extra})


def plan(tier, args, style):
    samples = data.load(args.index, args.data, tier, args.subset, datasets=args.datasets, built_only=True)
    if data.load.skipped:
        print(json.dumps(dict(tier=tier, not_built=data.load.skipped)), flush=True)
    if args.limit_per_group:
        seen, kept = {}, []
        for s in samples:
            g = (s.dataset, s.task)
            seen[g] = seen.get(g, 0) + 1
            if seen[g] <= args.limit_per_group:
                kept.append(s)
        samples = kept
    out = []
    for s in samples:
        m = s.media[0].prebuilt
        fr = [Frames(items=tuple(m['frames']), duration_s=m['duration_s'])]
        for variant in prompts.variants(style, s.task):
            out.append((f'{s.sample_id}:{variant}', s, variant, fr))
    return out


def run_tier(tier, args, cfg, chat):
    style = prompts.load_style(STYLES[tier])
    items = plan(tier, args, style)
    too_many = [k for k, _, _, fr in items if len(fr[0].items) > cfg['max_images']]
    if too_many:
        raise SystemExit(f'{len(too_many)} requests exceed max_images={cfg["max_images"]}, e.g. {too_many[:3]}')
    out = args.out / tier
    path = out / 'predictions.jsonl'
    done = {}
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            done[r['key']] = r
    finished = {k for k, r in done.items() if r['status'] != 'request_error'}

    def request(item):
        _, s, variant, fr = item
        messages, spec = prompts.render(style, s.dataset, s.task, s.fields, fr, variant, s.prompt_vars)
        payload, fingerprint = chat.payload(messages)
        return payload, fingerprint, spec

    drift = [it[0] for it in items if it[0] in finished and done[it[0]]['request_sha256'] != request(it)[1]]
    if drift:
        raise SystemExit(f'{len(drift)} finished requests changed (e.g. {drift[:3]}); use a new RUN_DIR')
    todo = [it for it in items if it[0] not in finished]
    print(json.dumps(dict(tier=tier, requests=len(items), done=len(finished), todo=len(todo))), flush=True)
    if args.dry_run or not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    endpoints = itertools.cycle(chat.endpoints)
    local = threading.local()

    def bind():
        with lock:
            local.endpoint = next(endpoints)

    def one(item):
        k, s, variant, fr = item
        payload, fingerprint, spec = request(item)
        response = chat.send(local.endpoint, payload)
        record = dict(key=k, sample_id=s.sample_id, variant=variant, dataset=s.dataset, task=s.task,
                      answer_spec=spec, request_sha256=fingerprint, n_images=len(fr[0].items),
                      **response, time=round(time.time(), 3))
        with lock, path.open('a') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
        return response['status']

    counts = {}
    workers = len(chat.endpoints) * cfg.get('concurrency_per_endpoint', 8)
    with cf.ThreadPoolExecutor(workers, initializer=bind) as pool:
        for i, status in enumerate(pool.map(one, todo), 1):
            counts[status] = counts.get(status, 0) + 1
            if i % 500 == 0 or i == len(todo):
                print(json.dumps(dict(tier=tier, done=i, of=len(todo), **counts)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', type=Path, required=True, help='model config (psyphys_bench/configs/models/)')
    ap.add_argument('--endpoint', action='append', help='OpenAI-compatible base URL; replaces the config\'s endpoints')
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tier', choices=['signal', 'state', 'vv100', 'all'], default='all',
                    help="'all' = signal + state; 'vv100' = the VitalVideos subset rebuilt from vv100 videos")
    ap.add_argument('--subset', choices=['lite', 'full'], default='lite')
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--limit-per-group', type=int)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    cfg = yaml.safe_load(args.model.read_text())
    if args.endpoint:
        cfg['endpoints'] = args.endpoint
    if not args.dry_run:
        client_mod.OpenAIChat(cfg).check()
    for tier in (['signal', 'state'] if args.tier == 'all' else [args.tier]):
        tcfg = tier_config(cfg, tier)
        run_tier(tier, args, tcfg, client_mod.OpenAIChat(tcfg))


if __name__ == '__main__':
    main()
