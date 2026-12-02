"""Check a build against the inputs and labels the paper evaluated.

    python -m psyphys_bench.check --index INDEX_DIR --data DATA_DIR [--datasets NAME ...]

Frames: every built frame is decoded and its pixel hash compared with index/input_sha256.jsonl (exact pixels; file
bytes are compared too and reported, but a different PNG or JPEG encoder may write other bytes for the same pixels).
index/known_frame_differences.json lists 14 frames (of 822,180 video frames) whose evaluated version differs from a
rebuild by one gray level at one pixel (CPU-dependent rounding when the evaluation rendered them); there the
rebuild's hash is accepted.
Labels: per dataset and task, the canonical label text (lines "item_id<TAB>label" sorted by item_id, numbers with two
decimals) is hashed and compared with index/label_sha256.json, for the lite split or the full pool, whichever was
built; a partial build of a group is reported but has no checksum to compare. Prints one line per dataset/task,
writes DATA_DIR/check_report.json, and exits with status 1 if any frame or complete label set differs.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def pixel_hash(path):
    data = Path(path).read_bytes()
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return hashlib.sha256(data).hexdigest(), hashlib.sha256(
        ('x'.join(map(str, im.shape)) + ':').encode() + im.tobytes()).hexdigest()


def fmt(v):
    return f'{v:.2f}' if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--datasets', nargs='*')
    a = ap.parse_args()
    items = {}
    for tier in ('signal', 'state'):
        with open(a.index / f'{tier}.jsonl') as f:
            for line in f:
                i = json.loads(line)
                if not a.datasets or i['dataset'] in a.datasets:
                    items[i['item_id']] = i
    built = {}
    if (a.data / 'labels.jsonl').exists():
        with open(a.data / 'labels.jsonl') as f:
            for line in f:
                r = json.loads(line)
                built[r['item_id']] = r['label']
    known = {(r['item_id'], r['frame']): r['rebuilt_pixel_sha256']
             for r in json.loads((a.index / 'known_frame_differences.json').read_text())}
    frames = collections.defaultdict(collections.Counter)
    bad_frames = collections.defaultdict(list)
    with open(a.index / 'input_sha256.jsonl') as f:
        for line in f:
            ref = json.loads(line)
            i = items.get(ref['item_id'])
            d = a.data / 'frames' / ref['item_id']
            if i is None or not (d / 'frames.json').exists():
                continue
            g = f"{i['dataset']}/{i['task']}"
            names = [n for n, _ in json.loads((d / 'frames.json').read_text())['frames']]
            got = [pixel_hash(d / n) for n in names]
            frames[g]['items'] += 1
            same_pixels = len(got) == len(ref['frames']) and all(
                p == r[1] or p == known.get((ref['item_id'], k)) for k, ((_, p), r) in enumerate(zip(got, ref['frames'])))
            frames[g]['pixels_equal' if same_pixels else 'pixels_differ'] += 1
            frames[g]['bytes_equal'] += len(got) == len(ref['frames']) and all(b == r[0] for (b, _), r in zip(got, ref['frames']))
            if not same_pixels:
                bad_frames[g].append(ref['item_id'])
    label_ref = json.loads((a.index / 'label_sha256.json').read_text())
    by_group = collections.defaultdict(list)
    for iid, i in items.items():
        by_group[f"{i['dataset']}/{i['task']}"].append(iid)
    report, differ = {}, 0
    for g in sorted(set(by_group) | set(frames)):
        ids = by_group[g]
        have = [x for x in ids if x in built]
        refs = label_ref.get(g, {})                              # 'full', and 'lite' (the paper's signal split)
        entry = dict(frames=dict(frames.get(g, {})), labels_built=len(have),
                     labels_expected={sub: ref['items'] for sub, ref in refs.items()})
        labels = 'partial, not compared'
        for sub, ref in refs.items():
            if len(have) == ref['items']:
                text = ''.join(sorted(f'{x}\t{fmt(built[x])}\n' for x in have))
                entry['labels_match'] = hashlib.sha256(text.encode()).hexdigest() == ref['sha256']
                entry['labels_compared'] = sub
                labels = f"{sub} {'match' if entry['labels_match'] else 'DIFFER'}"
                break
        if bad_frames.get(g):
            entry['frames_differ_examples'] = bad_frames[g][:5]
        differ += bool(bad_frames.get(g)) or entry.get('labels_match') is False
        report[g] = entry
        f = entry['frames']
        sizes = ', '.join(f'{sub} {n}' for sub, n in entry['labels_expected'].items())
        print(f"{g:34s} frames {f.get('pixels_equal', 0)}/{f.get('items', 0)} equal   "
              f"labels {len(have)} built ({sizes}): {labels}")
    (a.data / 'check_report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(f'{differ} dataset/task groups differ from the paper' if differ else
          'every built frame and every complete label set matches the paper')
    if differ:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
