"""Read a scored run as a leaderboard row, and optionally check it against one of the paper's runs.

    python -m psyphys_bench.eval.compare RUN_DIR                      the run's row in the README leaderboard's format
    python -m psyphys_bench.eval.compare RUN_DIR --paper qwen3.5-27b  plus every test set against that paper run

RUN_DIR must hold scores.json (python -m psyphys_bench.eval.score). With --paper (a name from configs/models/), each
test set, state dataset and state category is compared with the paper's value and 95% interval
(configs/paper_scores.json). Sampled decoding changes the answers from run to run, so a reproduction is judged by
whether its values fall inside the paper's intervals and give the same above-chance decisions, not by equality.
Exit status 1 if any value falls outside its interval or any above-chance decision differs.
"""
import argparse
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / 'configs' / 'paper_scores.json'
ROW = [('Emotion UAR', 'emotion'), ('Eye BA', 'eye_state'), ('Gaze recall', 'gaze'), ('HR MAE (r)', 'heart_rate'),
       ('RR MAE (r)', 'respiration_rate'), ('SpO2 MAE (r)', 'oxygen_saturation'), ('Attention', 'attention'),
       ('Drowsiness', 'drowsiness'), ('Recent exercise', 'recent_exercise')]
REFERENCE = ['0.138', '0.500', '0.125', '16.23', '5.70', '1.93', '0.500', '0.333', '0.500']   # constant / chance


def cell(entry):
    if not entry or (entry.get('mean') if 'mean' in entry else entry.get('value')) is None:
        return '-'
    if 'mean' in entry and entry.get('metric') == 'strict_subject_mae':
        r = entry.get('mean_pearson')
        return f"{entry['mean']:.2f} ({'c' if r is None else format(r, '+.2f')})"
    return f"{entry['mean'] if 'mean' in entry else entry['value']:.3f}"


def check(scores, paper):
    rows, bad = [], 0
    for g, ref in paper['signal'].items():
        got = (scores.get('signal') or {}).get(g, {}).get(ref['metric'])
        rows.append((g, ref['value'], ref['ci95'], got, None, None))
    for ds, ref in paper['state'].items():
        got = ((scores.get('state') or {}).get('datasets') or {}).get(ds) or {}
        rows.append((ds, ref['value'], ref['ci95'], got.get('mean_balanced_accuracy'), ref['above_chance'],
                     got.get('above_chance')))
    for c, ref in paper['categories'].items():
        got = ((scores.get('state') or {}).get('categories') or {}).get(c) or {}
        rows.append((c, ref['value'], ref['ci95'], got.get('value'), ref['above_chance'], got.get('above_chance')))
    print(f"\n{'test set / state':32s} {'paper':>8s} {'paper 95% CI':>18s} {'yours':>8s}  inside  above chance (paper/yours)")
    for name, value, ci, got, pa, ya in rows:
        inside = got is not None and ci[0] - 1e-9 <= got <= ci[1] + 1e-9
        same = pa is None or pa == ya
        bad += (not inside) + (not same)
        print(f"{name:32s} {value:8.3f} {str(ci):>18s} {'-' if got is None else format(got, '8.3f'):>8s}  "
              f"{'yes' if inside else 'NO':6s}  {'' if pa is None else f'{pa}/{ya}' + ('' if same else '  DIFFERENT')}")
    n = len(rows)
    print(f'\n{n - sum(1 for r in rows if r[3] is None)} of {n} compared; '
          f'{bad} outside the paper interval or with a different above-chance decision')
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--paper', help='a paper run to check against (name of a configs/models/ file)')
    a = ap.parse_args()
    scores = json.loads((a.run_dir / 'scores.json').read_text())
    runs = json.loads(PAPER.read_text())['runs']
    if a.paper and a.paper not in runs:
        raise SystemExit(f'unknown paper run {a.paper!r}; one of: {", ".join(sorted(runs))}')
    s = scores['summary']
    print('| Model | ' + ' | '.join(h for h, _ in ROW) + ' |')
    print('| --- |' + ' :-: |' * len(ROW))
    print('| *Constant predictor / chance* | ' + ' | '.join(REFERENCE) + ' |')
    print(f'| {a.run_dir.name} | ' + ' | '.join(cell(s.get(k)) for _, k in ROW) + ' |')
    if any(cell(s.get(k)) == '-' for _, k in ROW):
        print('\n"-": not scored, or a test set of it is incomplete (see the warnings of eval.score)')
    if a.paper and check(scores, runs[a.paper]):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
