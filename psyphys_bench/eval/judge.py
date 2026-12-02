"""Map answers the parser cannot read to an option or a number with a text-only judge model (the paper used
gpt-oss-20b, greedy decoding).

    python -m psyphys_bench.eval.judge RUN_DIR --endpoint http://HOST:PORT/v1 [--model gpt-oss-20b]
    python -m psyphys_bench.eval.judge RUN_DIR --report        (count what would be judged; no model needed)

Strict parsing decides first; only an answer it rejects as a format error reaches the judge. The judge sees the answer
text and the offered options (or, for a number, the field name and its plausible range), never the frames, the
question or the label. Verdicts go to RUN_DIR/<tier>/judge.jsonl and are read by the scorer; a rerun skips answers
already judged.
"""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from psyphys_bench.eval import answers

SYSTEM = ('You read one answer written by another model and report what it chose. '
          'Reply with the value alone, or NONE if the answer gives none.')
OPTION_TEMPLATE = """Options:
{options}

The answer:
<<<
{text}
>>>

Which option does the answer choose? Reply with the option text alone, or NONE."""
NUMBER_TEMPLATE = """The answer should give one number: {field} (between {low:g} and {high:g}).

The answer:
<<<
{text}
>>>

Which number does the answer give? Reply with the number alone, or NONE."""


def unparsed(path):
    latest = {}
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            latest[r['key']] = r
    out = []
    for rec in latest.values():
        spec = rec['answer_spec']
        if spec['format'] not in ('json_label', 'json_number') or answers.parse(rec, spec)[0] != 'format_error':
            continue
        text = answers.answer_text(rec).strip()
        if text:
            out.append((rec['key'], rec['variant'], spec, text))
    return out


def question(spec, text):
    if spec['format'] == 'json_number':
        low, high = spec['plausible']
        return NUMBER_TEMPLATE.format(field=spec['field'].replace('_', ' '), low=low, high=high, text=text[:6000])
    return OPTION_TEMPLATE.format(options='\n'.join(spec['options']), text=text[:6000])


def ask(endpoint, model, spec, text, timeout=300):
    body = dict(model=model, temperature=0, max_tokens=64,
                messages=[dict(role='system', content=SYSTEM), dict(role='user', content=question(spec, text))])
    req = Request(endpoint.rstrip('/') + '/chat/completions', data=json.dumps(body).encode(),
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)['choices'][0]['message'].get('content') or ''


def verdict(raw, spec):
    """What the judge named, or None. Naming several options, or no plausible number, is not a verdict."""
    if spec['format'] == 'json_number':
        low, high = spec['plausible']
        found = {float(x) for x in re.findall(r'(?<![\d.])\d+(?:\.\d+)?', raw) if low <= float(x) <= high}
        return found.pop() if len(found) == 1 else None
    text = raw.strip().lower()
    hit = [o for o in spec['options'] if re.search(r'(?<![a-z-])' + re.escape(o.lower()) + r'(?![a-z-])', text)]
    return hit[0] if len(hit) == 1 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--endpoint', action='append')
    ap.add_argument('--model', default='gpt-oss-20b')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    for tier in ('signal', 'state', 'vv100'):
        d = a.run_dir / tier
        out = d / 'judge.jsonl'
        done = {json.loads(l)['key'] for l in out.open()} if out.exists() else set()
        todo = [t for t in unparsed(d / 'predictions.jsonl') if t[0] not in done]
        print(json.dumps(dict(tier=tier, unparsed=len(todo) + len(done), todo=len(todo))), flush=True)
        if a.report or not todo:
            continue
        if not a.endpoint:
            raise SystemExit('--endpoint is required unless --report')

        def one(i_item):
            i, (key, variant, spec, text) = i_item
            raw = ask(a.endpoint[i % len(a.endpoint)], a.model, spec, text)
            return dict(key=key, variant=variant, field=spec['field'], format=spec['format'],
                        options=spec.get('options'), label=verdict(raw, spec), judge=a.model,
                        text_sha256=hashlib.sha256(text.encode()).hexdigest(), raw=raw[:400])

        with ThreadPoolExecutor(a.workers * len(a.endpoint)) as pool, out.open('a') as f:
            for r in pool.map(one, enumerate(todo)):
                f.write(json.dumps(r, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
