"""PsyPhys-Bench items as evaluation samples: the released index joined with the labels and frames you built.

    load(index_dir, data_dir, tier='signal', subset='lite')    signal tier: 'lite' (7,868) or 'full' (120,430)
    load(index_dir, data_dir, tier='state')                    state tier: all 3,850 state items
    load(index_dir, data_dir, tier='vv100')                    VitalVideos items rebuilt from the vv100 videos

Samples keep the index order; the scorer's bootstrap depends on it. data_dir is the output of `python -m psyphys_bench.build`:
  <data_dir>/labels.jsonl                      {"item_id", "label"}
  <data_dir>/frames/<item_id>/frames.json      {"frames": [[file name, time_s], ...], "duration_s"}
with_frames=False skips the frame check (scoring needs only labels).
"""
import json
from pathlib import Path

from psyphys_bench.eval.schema import Field, Media, Sample

PHYS_UNITS = {'heart_rate': 'bpm', 'oxygen_saturation': '%', 'respiration_rate': 'breaths/min'}
GAZE_OPTIONS = ('up-left', 'up', 'up-right', 'left', 'center', 'right', 'down-left', 'down', 'down-right')
EYE_OPTIONS = ('open', 'closed')
EMOTION_LABELS = {
    'DFEW': ('happy', 'sad', 'neutral', 'angry', 'surprise', 'disgust', 'fear'),
    'MAFW': ('anger', 'disgust', 'fear', 'happiness', 'neutral', 'sadness', 'surprise', 'contempt', 'anxiety',
             'helplessness', 'disappointment'),
    'CREMA-D': ('anger', 'disgust', 'fear', 'happy', 'neutral', 'sad'),
    'RAVDESS': ('neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised'),
}
STATE_LABELS = {
    'exercise_phase': ('before exercise', 'after exercise'),
    'drowsiness': ('alert', 'low vigilance', 'drowsy'),
    'engagement': ('distracted', 'engaged'),
    'road_attention': ('away from the road', 'on the road'),
}


def field_of(dataset, task):
    if task in PHYS_UNITS:
        return Field('number', unit=PHYS_UNITS[task])
    if task == 'gaze_direction':
        return Field('gaze', labels=GAZE_OPTIONS)
    if task == 'eye_state':
        return Field('class', labels=EYE_OPTIONS)
    if task in STATE_LABELS:
        return Field('class', labels=STATE_LABELS[task])
    return Field('class', labels=EMOTION_LABELS[dataset])


def target_of(dataset, task, label):
    """The scorer's target layout for one label."""
    if task in PHYS_UNITS:
        return {'value': float(label), 'unit': PHYS_UNITS[task]}
    if task == 'gaze_direction':
        return {'coarse': label}
    if task in STATE_LABELS:
        return {task: label}
    if task == 'eye_state':
        return {'label': label}
    return {'label': label, 'label_space': list(EMOTION_LABELS[dataset])}


def read_labels(data_dir):
    out = {}
    path = Path(data_dir) / 'labels.jsonl'
    if path.exists():
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                out[r['item_id']] = r['label']
    return out


def load(index_dir, data_dir, tier='signal', subset='lite', with_frames=True, datasets=None, tasks=None,
         built_only=False):
    """built_only: skip items whose label or frames were not built (counted in load.skipped) instead of failing."""
    labels = read_labels(data_dir)
    out = []
    load.skipped = {}
    with open(Path(index_dir) / f'{tier}.jsonl') as f:
        for line in f:
            item = json.loads(line)
            if tier == 'signal' and subset == 'lite' and not item['lite']:
                continue
            if (datasets and item['dataset'] not in datasets) or (tasks and item['task'] not in tasks):
                continue
            label = labels.get(item['item_id'])
            d = Path(data_dir) / 'frames' / item['item_id']
            if label is None or (with_frames and not (d / 'frames.json').exists()):
                if built_only:
                    g = f"{item['dataset']}/{item['task']}"
                    load.skipped[g] = load.skipped.get(g, 0) + 1
                    continue
                raise KeyError(f"{item['item_id']} ({item['dataset']}/{item['task']}): not built; run "
                               "python -m psyphys_bench.build, or restrict --datasets")
            prebuilt = None
            if with_frames:
                meta = json.loads((d / 'frames.json').read_text())
                prebuilt = dict(frames=[(str(d / name), t) for name, t in meta['frames']],
                                duration_s=meta.get('duration_s'))
            subsets = ('full', 'lite') if item.get('lite') else ('full',)
            if item.get('daisee_balanced'):
                subsets = subsets + ('daisee_balanced',)
            out.append(Sample(sample_id=item['item_id'], suite=tier, dataset=item['dataset'], task=item['task'],
                              subject=item['subject'], media=(Media(prebuilt=prebuilt),),
                              fields={item['task']: field_of(item['dataset'], item['task'])},
                              target=target_of(item['dataset'], item['task'], label), subsets=subsets,
                              source_id=item['item_id']))
    return out
