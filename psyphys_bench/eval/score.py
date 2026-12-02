"""Score a model's predictions on PsyPhys-Bench.

    python -m psyphys_bench.eval.score RUN_DIR --index INDEX_DIR --data DATA_DIR

RUN_DIR/signal/ and RUN_DIR/state/ each hold predictions.jsonl (from psyphys_bench.eval.infer) and, optionally,
judge.jsonl (psyphys_bench.eval.judge). Writes RUN_DIR/scores.json:
  signal   '<dataset>/<task>' -> metrics of the lite split (subject-macro MAE and within-test-set Pearson r for the
           rates; UAR, balanced accuracy or nine-region mean recall otherwise), each with a 95% bootstrap interval
  state    '<dataset>/<task>' -> balanced accuracy per question form and their mean, with an interval that resamples
           whole subjects (one draw scored in all three forms); 'DAiSEE-balanced' is the identity-balanced subset
  vv100    VitalVideos heart rate and SpO2 on the subset rebuilt from the vv100 videos (when RUN_DIR/vv100/ exists)
  summary  the paper's numbers (psyphys_bench.eval.summary)
The rules are the paper's: an answer the parser cannot read goes to the judge's verdict when there is one, and an
unusable answer counts as wrong (categories) or takes the constant predictor's value (rates).
"""
import argparse
import collections
import json
import random
from pathlib import Path

from psyphys_bench.eval import answers, data, metrics, summary

NUMERIC = ('heart_rate', 'oxygen_saturation', 'respiration_rate')
CONSTANTS = Path(__file__).resolve().parents[1] / 'configs' / 'constants'
VARIANTS = {'signal': ('default',), 'state': ('default', 'direct', 'reversed')}


def constants():
    return (json.loads((CONSTANTS / 'constants-physiology.json').read_text()),
            json.loads((CONSTANTS / 'constants-classes-gaze.json').read_text()))


def latest_records(path):
    out = {}
    if Path(path).exists():
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                out[r['key']] = r
    return out


def read_judge(run_dir):
    path = Path(run_dir) / 'judge.jsonl'
    out = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get('label') is not None:
                    out[r['key']] = r['label']
    return out


def with_judge(parsed, label, spec=None):
    """A judge verdict counts only where the rules found a format error, never over a parsed answer."""
    status, value = parsed
    if status != 'format_error' or label is None:
        return parsed
    return 'valid', answers.option_value(spec, label) if spec else label


def parsed(rec, judged):
    return with_judge(answers.parse(rec, rec['answer_spec']), judged.get(rec['key']), rec['answer_spec'])


def signal_group(ds, task, items, phys, const):
    """Metric block of one signal test set; items: (row, status, value) in index order."""
    rng = random.Random(0)
    status = collections.Counter(s for _, s, _ in items)
    entry = dict(rows=len(items), **{k: round(v / len(items), 4) for k, v in status.items()})
    if task in NUMERIC:
        entry.update(metrics.numeric_metrics(items, phys[task]['median'], rng))
    elif task == 'gaze_direction':
        truth = [r['target']['coarse'] for r, _, _ in items]
        hits = [s == 'valid' and v['direction'] == t for (_, s, v), t in zip(items, truth)]
        entry.update(strict_direction_recall=metrics.direction_recall(items),
                     strict_direction_recall_ci95=metrics.balanced_hit_ci(truth, hits, rng),
                     constant_direction_recall=round(1 / len(set(truth)), 4))
    else:
        space = items[0][0]['target'].get('label_space') or ['open', 'closed']
        majority = const['majority'].get(f'{ds}/{task}') or const['majority']['eye_state']
        entry.update(metrics.class_metrics(items, space, majority))
        truth = [r['target']['label'] for r, _, _ in items]
        entry['strict_uar_ci95'] = metrics.balanced_hit_ci(
            truth, [s == 'valid' and v == t for (_, s, v), t in zip(items, truth)], rng)
        if task == 'eye_state':
            entry['strict_balanced_acc'] = entry.pop('strict_uar')
            entry['strict_balanced_acc_ci95'] = entry.pop('strict_uar_ci95')
            entry['constant_balanced_acc'] = entry.pop('constant_uar')
    return entry


def score_signal(run_dir, samples):
    records, judged = latest_records(run_dir / 'predictions.jsonl'), read_judge(run_dir)
    phys, const = constants()
    groups, missing = collections.defaultdict(list), collections.Counter()
    for s in samples:
        rec = records.get(f'{s.sample_id}:default')
        if rec is None:
            missing[s.dataset] += 1
            continue
        groups[(s.dataset, s.task)].append((dict(target=s.target, subject=s.subject, index_id=s.source_id),
                                            *parsed(rec, judged)))
    results = {f'{ds}/{task}': signal_group(ds, task, items, phys, const) for (ds, task), items in groups.items()}
    return results, dict(missing)


def state_items(run_dir, samples):
    """{(dataset, task): {variant: [(target, prediction or None, subject)]}}, DAiSEE-balanced included."""
    records, judged = latest_records(run_dir / 'predictions.jsonl'), read_judge(run_dir)
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    missing = collections.Counter()
    for s in samples:
        for variant in VARIANTS['state']:
            rec = records.get(f'{s.sample_id}:{variant}')
            if rec is None:
                missing[s.dataset] += 1
                continue
            status, value = parsed(rec, judged)
            item = (s.target[s.task], value if status == 'valid' else None, s.subject)
            out[(s.dataset, s.task)][variant].append(item)
            if s.dataset == 'DAiSEE' and 'daisee_balanced' in s.subsets:
                out[('DAiSEE-balanced', s.task)][variant].append(item)
    return out, dict(missing)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--boots', type=int, default=1000)
    ap.add_argument('--datasets', nargs='*', help='score only these datasets (default: all, every item must be built)')
    a = ap.parse_args()
    out = {}
    if (a.run_dir / 'signal' / 'predictions.jsonl').exists():
        sig = data.load(a.index, a.data, 'signal', 'lite', with_frames=False, datasets=a.datasets)
        out['signal'], out['signal_missing'] = score_signal(a.run_dir / 'signal', sig)
    if (a.run_dir / 'state' / 'predictions.jsonl').exists():
        st = data.load(a.index, a.data, 'state', with_frames=False, datasets=a.datasets)
        items, out['state_missing'] = state_items(a.run_dir / 'state', st)
        out['state'] = summary.state_datasets(items, a.boots)
    if (a.run_dir / 'vv100' / 'predictions.jsonl').exists():          # VitalVideos subset from the vv100 videos
        vv = data.load(a.index, a.data, 'vv100', with_frames=False)
        out['vv100'], out['vv100_missing'] = score_signal(a.run_dir / 'vv100', vv)
    out['summary'] = summary.summarize(out.get('signal'), out.get('state'))
    (a.run_dir / 'scores.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out['summary'], indent=1))


if __name__ == '__main__':
    main()
