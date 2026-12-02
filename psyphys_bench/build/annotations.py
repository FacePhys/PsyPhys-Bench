"""Labels of the non-physiological items, from each dataset's own annotation files.

Each function takes the dataset root, the dataset's index items and, for content-keyed datasets, a KeyIndex, and
returns {item_id: label}. The rules are the benchmark's (Sec. 3.1 and the supplement's task card):
  DFEW, MAFW        official single-label split files (fold 1), label names in the datasets' code order
  Gaze360           GazeHub test labels (2DGaze = yaw, pitch in radians), nine regions by |yaw| >= 15, |pitch| >= 10
  Columbia Gaze     file name <id>_2m_<P>P_<V>V_<H>H.jpg: pitch = V, yaw = -H (gaze relative to the camera)
  CEW, ZJU          the class folder of each image
  MMPD (state)      the .mat field `exercise`
  DAiSEE            Labels/TestLabels.csv Engagement: 0-1 distracted, 2-3 engaged
  UTA-RLDD          file name 0 / 5 / 10 (10_1, 10_2: parts of one recording): alert / low vigilance / drowsy
  DROZY             KSS.txt (row = subject, column = test): 1-3 alert, 4-6 low vigilance, 7-9 drowsy
  DMD               per-frame gaze_on_road annotation; a window's label is its majority class (>= 90% of frames)
CREMA-D, RAVDESS, MPIIFaceGaze, RT-GENE and RT-BENE labels ship with the index (their licenses allow it).
"""
import collections
import csv
import io
import json
import math
import re
import tarfile
import zipfile
from pathlib import Path

from psyphys_bench.build import sources

DFEW_LABELS = ['happy', 'sad', 'neutral', 'angry', 'surprise', 'disgust', 'fear']
YAW_T, PITCH_T = 15.0, 10.0


def gaze_region(pitch_deg, yaw_deg):
    v = 'up' if pitch_deg >= PITCH_T else 'down' if pitch_deg <= -PITCH_T else ''
    h = 'left' if yaw_deg >= YAW_T else 'right' if yaw_deg <= -YAW_T else ''
    return '-'.join(x for x in (v, h) if x) or 'center'


def _zip(root, items):
    return zipfile.ZipFile(Path(root) / items[0]['source']['archive'])


def dfew(root, items, keys=None):
    z = _zip(root, items)
    by_clip = {}
    for r in csv.DictReader(io.TextIOWrapper(z.open('DFEW/EmoLabel_DataSplit/test(single-labeled)/set_1.csv'))):
        by_clip[f"{int(r['video_name']):05d}"] = DFEW_LABELS[int(r['label']) - 1]
    return {i['item_id']: by_clip[Path(i['source']['member']).stem] for i in items}


def mafw(root, items, keys=None):
    z = _zip(root, items)
    split = 'MAFW/MAFW/Train & Test Set/single/no_caption/set_1/test.txt'
    by_clip = dict(line.split() for line in io.TextIOWrapper(z.open(split)) if line.strip())
    return {i['item_id']: by_clip[Path(i['source']['member']).name] for i in items}


def gaze360(root, items, keys=None):
    if (Path(root) / 'Label' / 'test.label').exists():
        lines = (Path(root) / 'Label' / 'test.label').read_text().splitlines()
    else:
        with tarfile.open(Path(root) / 'Label.tar') as t:
            lines = t.extractfile('Label/test.label').read().decode().splitlines()
    by_member = {}
    for line in lines[1:]:
        path, label = line.split()
        yaw, pitch = (math.degrees(float(x)) for x in label.split(','))
        by_member[path.split('/Image/', 1)[1]] = gaze_region(round(pitch, 4), round(yaw, 4))
    return {i['item_id']: by_member[i['source']['member']] for i in items}


def columbia(root, items, keys):
    out = {}
    for i in items:
        name = Path(sources.path_of(i['source'], root, keys)).name
        m = re.fullmatch(r'\d{4}_2m_(-?\d+)P_(-?\d+)V_(-?\d+)H\.jpg', name)
        out[i['item_id']] = gaze_region(float(m[2]), -float(m[3]))
    return out


def _folder(root, items, keys, classes):
    return {i['item_id']: classes[Path(sources.path_of(i['source'], root, keys)).parent.name] for i in items}


def cew(root, items, keys):
    return _folder(root, items, keys, {'ClosedFace': 'closed', 'OpenFace': 'open'})


def zju(root, items, keys):
    return _folder(root, items, keys, {'closedEyesTest': 'closed', 'openEyesTest': 'open'})


def mmpd_exercise(root, items, keys):
    import scipy.io
    out = {}
    for i in items:
        m = scipy.io.loadmat(sources.path_of(i['source'], root, keys), variable_names=['exercise'])
        out[i['item_id']] = 'after exercise' if str(m['exercise'][0]) == 'True' else 'before exercise'
    return out


def daisee(root, items, keys=None):
    rows = csv.DictReader(open(Path(root) / 'Labels' / 'TestLabels.csv'))
    level = {r['ClipID'].strip(): int(r.get('Engagement', r.get(' Engagement'))) for r in rows}
    return {i['item_id']: 'engaged' if level[Path(i['source']['file']).name] >= 2 else 'distracted' for i in items}


def uta_rldd(root, items, keys):
    names = {'0': 'alert', '5': 'low vigilance', '10': 'drowsy'}            # 10_1, 10_2: parts of one recording
    return {i['item_id']: names[Path(sources.path_of(i['source'], root, keys)).stem.split('_')[0]] for i in items}


def drozy(root, items, keys=None):
    kss = [line.split() for line in open(Path(root) / 'KSS.txt') if line.strip()]
    out = {}
    for i in items:
        subject, test = map(int, Path(i['source']['file']).stem.split('-'))
        k = int(kss[subject - 1][test - 1])
        out[i['item_id']] = 'alert' if k <= 3 else 'low vigilance' if k <= 6 else 'drowsy'
    return out


def _dmd_frames(path):
    o = json.load(open(path))
    o = o.get('openlabel', o)
    out = {}
    for v in o['actions'].values():
        if v['type'].startswith('gaze_on_road/'):
            label = 0 if 'not_looking' in v['type'] else 1
            for iv in v.get('frame_intervals', []):
                for f in range(iv['frame_start'], iv['frame_end'] + 1):
                    out[f] = label
    return out


def dmd(root, items, keys=None, fps=30, window_s=3.0):
    names = ['away from the road', 'on the road']
    ann, out = {}, {}
    for i in items:
        video = Path(root) / i['source']['file']
        a = str(video).replace('_rgb_face.mp4', '_rgb_ann_distraction.json')
        if a not in ann:
            ann[a] = _dmd_frames(a)
        start = int(round(i['window_s'][0] * fps))
        frames = [ann[a][f] for f in range(start, start + int(window_s * fps))]
        label, n = collections.Counter(frames).most_common(1)[0]
        if n / len(frames) < 0.9:
            raise ValueError(f"{i['item_id']}: window is mixed")
        out[i['item_id']] = names[label]
    return out


BUILDERS = {('DFEW', 'visual_emotion'): dfew, ('MAFW', 'visual_emotion'): mafw,
            ('Gaze360', 'gaze_direction'): gaze360, ('ColumbiaGaze', 'gaze_direction'): columbia,
            ('CEW', 'eye_state'): cew, ('ZJU-Eyeblink', 'eye_state'): zju,
            ('MMPD', 'exercise_phase'): mmpd_exercise, ('DAiSEE', 'engagement'): daisee,
            ('UTA-RLDD', 'drowsiness'): uta_rldd, ('DROZY', 'drowsiness'): drozy, ('DMD', 'road_attention'): dmd}
KEY_SUFFIXES = {'ColumbiaGaze': ('.jpg',), 'CEW': ('.jpg',), 'ZJU-Eyeblink': ('.jpg',), 'UTA-RLDD': ('.mp4', '.mov'),
                'MMPD': ('.mat',), 'SUMS': ('.avi',)}
