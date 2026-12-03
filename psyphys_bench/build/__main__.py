"""Build PsyPhys-Bench's model inputs and labels from your own copies of the source datasets.

    python -m psyphys_bench.build --index INDEX_DIR --roots roots.yaml --out DATA_DIR
        [--tier signal|state|all] [--subset lite|full] [--datasets NAME ...] [--workers 8]

roots.yaml maps each dataset name of the index to the folder that holds it, laid out as its owners distribute it
(see docs/DATASETS.md); datasets without a root are skipped and reported. Output:
  DATA_DIR/frames/<item_id>/NN.png|jpg + frames.json   the frames sent to a model, with their timestamps
  DATA_DIR/labels.jsonl                                 {"item_id", "label"} for every built item
A rerun keeps frames already built (delete DATA_DIR/frames/<item_id> to rebuild one) and merges the labels.
  DATA_DIR/build_report.json                            what was built, skipped or failed, per dataset and task
Check the result against the paper's inputs and labels with `python -m psyphys_bench.check`.
"""
import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import yaml

from psyphys_bench.build import annotations, frames, ground_truth, images, labels, sources

PHYS = ('heart_rate', 'oxygen_saturation', 'respiration_rate')
DECODE = {'color': cv2.IMREAD_COLOR, 'reduced_color_4': cv2.IMREAD_REDUCED_COLOR_4}
_KEYS = {}


def keys_for(dataset, root):
    if dataset not in annotations.KEY_SUFFIXES:
        return None
    if dataset not in _KEYS:
        _KEYS[dataset] = sources.KeyIndex(root, annotations.KEY_SUFFIXES[dataset])
    return _KEYS[dataset]


def write_frames(out, items):
    """items: [(time_s, image)] where image is encoded bytes (JPEG) or an RGB array (written as PNG)."""
    out.mkdir(parents=True, exist_ok=True)
    listed = []
    for i, (t, im) in enumerate(items):
        if isinstance(im, bytes):
            name = f'{i:02d}.jpg'
            (out / name).write_bytes(im)
        else:
            name = f'{i:02d}.png'
            if not cv2.imwrite(str(out / name), im[..., ::-1]):
                raise OSError(out / name)
        listed.append([name, t])
    return listed


def build_video(item, root, out_dir):
    """Physiology and state items: frames from the source video; physiology labels from the contact sensors."""
    keys = keys_for(item['dataset'], root)
    path = sources.path_of(item['source'], root, keys)
    done = out_dir / item['item_id'] / 'frames.json'
    if done.exists():                                   # built before: keep the frames, recompute only the label
        listed = json.loads(done.read_text())['frames']
    else:
        listed = write_frames(out_dir / item['item_id'], frames.render(item, path))
    label = None
    if item['task'] in PHYS:
        reader = ground_truth.READERS[item['dataset']]
        label = labels.label(reader(path), item['task'], *item['window_s'])
    return listed, item.get('duration_s'), label


def build_image(item, root, out_dir):
    """Emotion, gaze and eye-state items."""
    done = out_dir / item['item_id'] / 'frames.json'
    if done.exists():
        return json.loads(done.read_text())['frames'], None, None
    keys = keys_for(item['dataset'], root)
    data = sources.read(item['source'], root, keys)
    if item['task'] in ('visual_emotion', 'acted_emotion'):
        member = item['source'].get('member') or item['source'].get('file') or ''
        rendered = images.emotion_clip(data, Path(member).suffix or '.mp4')
    elif item.get('normalization') and item['normalization']['warp'] is not None:
        n = item['normalization']
        rendered = images.normalized(data, n['warp'], DECODE[n['decode']], n['flip'])
    else:
        rendered = images.still(data)
    return write_frames(out_dir / item['item_id'], rendered), None, None


def build_one(job):
    item, root, out_dir = job
    try:
        fn = build_video if 'roi' in item else build_image
        listed, duration, label = fn(item, root, Path(out_dir))
        meta = dict(frames=listed, duration_s=duration)
        (Path(out_dir) / item['item_id'] / 'frames.json').write_text(json.dumps(meta))
        return item['item_id'], label, None
    except Exception as e:                       # reported per item, never dropped silently
        return item['item_id'], None, f'{type(e).__name__}: {e}'[:300]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--roots', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tier', choices=['signal', 'state', 'vv100', 'all'], default='all',
                    help="'all' = signal + state; 'vv100' = the VitalVideos subset read from vv100 videos")
    ap.add_argument('--subset', choices=['lite', 'full'], default='lite', help='signal tier only')
    ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit-per-group', type=int, help='smoke test: the first N items of every dataset/task')
    a = ap.parse_args()
    roots = yaml.safe_load(a.roots.read_text())
    tiers = ['signal', 'state'] if a.tier == 'all' else [a.tier]
    items, seen = [], collections.Counter()
    for tier in tiers:
        with open(a.index / f'{tier}.jsonl') as f:
            for line in f:
                i = json.loads(line)
                if tier == 'signal' and a.subset == 'lite' and not i['lite']:
                    continue
                if a.datasets and i['dataset'] not in a.datasets:
                    continue
                g = (i['dataset'], i['task'])
                seen[g] += 1
                if a.limit_per_group and seen[g] > a.limit_per_group:
                    continue
                items.append(i)
    known = set()
    for tier in tiers:
        with open(a.index / f'{tier}.jsonl') as f:
            known.update(json.loads(line)['dataset'] for line in f)
    for name in sorted(set(roots) - known):
        print(f'WARNING roots.yaml: {name!r} is not a dataset of the index; known names: {", ".join(sorted(known))}')
    a.out.mkdir(parents=True, exist_ok=True)
    report = collections.defaultdict(collections.Counter)
    errors = []
    by_ds = collections.defaultdict(list)
    for i in items:
        if i['dataset'] not in roots:
            report[f"{i['dataset']}/{i['task']}"]['skipped: no root'] += 1
        else:
            by_ds[i['dataset']].append(i)
    label_of = {}
    shipped = {}
    for path in sorted((a.index / 'labels').glob('*.jsonl')):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                shipped[r['item_id']] = r['label']
    frames_dir = a.out / 'frames'
    for ds, group in sorted(by_ds.items()):
        root = roots[ds]
        keys_for(ds, root)                       # index the dataset's files once, before forking workers
        order = sorted(group, key=lambda i: (json.dumps(i['source'], sort_keys=True), (i.get('frames') or [[0, 0]])[0][1]))
        with ProcessPoolExecutor(a.workers) as ex:              # items of one recording go to one worker, in order
            for iid, label, err in ex.map(build_one, [(i, root, frames_dir) for i in order],
                                          chunksize=max(1, min(64, len(order) // (4 * a.workers)))):
                label_of[iid] = label
                if err:
                    errors.append(dict(item_id=iid, error=err))
        failed = {e['item_id'] for e in errors if 'item_id' in e}
        for i in group:
            report[f"{ds}/{i['task']}"]['failed' if i['item_id'] in failed else 'built'] += 1
        # labels that come from annotation files are built per dataset, not per item
        for task in sorted({i['task'] for i in group}):
            builder = annotations.BUILDERS.get((ds, task))
            if builder:
                try:
                    label_of.update(builder(root, [i for i in group if i['task'] == task], keys_for(ds, root)))
                except Exception as e:
                    errors.append(dict(dataset=ds, task=task, error=f'labels: {type(e).__name__}: {e}'[:300]))
        for i in group:
            if i['item_id'] in shipped:
                label_of[i['item_id']] = shipped[i['item_id']]
        print(ds, dict(report_for(report, ds)), flush=True)
        write_labels(a.out, {i['item_id']: label_of.get(i['item_id']) for i in group})
    (a.out / 'build_report.json').write_text(json.dumps(
        dict(groups={k: dict(v) for k, v in sorted(report.items())}, errors=errors), indent=1) + '\n')
    print(json.dumps(dict(items=len(items), errors=len(errors), out=str(a.out))))


def write_labels(out, new):
    """Merge labels into OUT/labels.jsonl (after every dataset, so an interrupted build keeps what it finished)."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'labels.jsonl'
    labels = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                labels[r['item_id']] = r['label']
    labels.update({k: v for k, v in new.items() if v is not None})
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        for k, v in labels.items():
            f.write(json.dumps(dict(item_id=k, label=v)) + '\n')
    tmp.replace(path)


def report_for(report, ds):
    out = collections.Counter()
    for k, v in report.items():
        if k.split('/')[0] == ds:
            out.update(v)
    return out


if __name__ == '__main__':
    main()
