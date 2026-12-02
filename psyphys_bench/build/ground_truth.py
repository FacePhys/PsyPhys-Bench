"""Contact-sensor ground truth of the six physiological test datasets, read from each dataset's own files.

Every reader returns {channel: (times_s, values)} with times on the video's frame clock (seconds from the first
frame) and values as float32, the representation the benchmark's labels were computed from. Channels:
  bvp   blood-volume pulse (heart rate)          resp  respiration belt (respiration rate)
  spo2  oximeter saturation in percent (SpO2)
`source` is the item's `source.file` from the index, joined to the dataset root by the caller.
"""
import csv
import json
from pathlib import Path

import numpy as np


def _f32(x):
    return np.asarray(x, dtype=np.float32)


def ubfc_rppg(video):
    """UBFC-rPPG DATASET_2: ground_truth.txt row 0 is the PPG, one sample per video frame; frame clock i / fps."""
    import cv2
    video = Path(video)
    gt = np.loadtxt(video.parent / 'ground_truth.txt')
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
    return {'bvp': (np.arange(gt.shape[1]) / fps, _f32(gt[0]))}


def cohface(video):
    """COHFACE: data.hdf5 next to data.avi, pulse and respiration at 256 Hz from the first frame."""
    import h5py
    with h5py.File(Path(video).with_name('data.hdf5'), 'r') as f:
        pulse, resp = f['pulse'][:], f['respiration'][:]
    t = np.arange(len(pulse)) / 256
    return {'bvp': (t, _f32(pulse)), 'resp': (t, _f32(resp))}


def mmpd(mat):
    """MMPD: GT_ppg in the .mat, one sample per frame at 30 fps."""
    import scipy.io as sio
    g = np.asarray(sio.loadmat(str(mat), variable_names=['GT_ppg'])['GT_ppg']).ravel()
    return {'bvp': (np.arange(len(g)) / 30, _f32(g))}


def pure(frames_dir):
    """PURE: frames in <seq>/<seq>/, packets in <seq>/<seq>.json; oximeter and camera share a nanosecond clock."""
    seq = Path(frames_dir)
    doc = json.loads((seq.parent / f'{seq.name}.json').read_text())
    t0 = doc['/Image'][0]['Timestamp'] / 1e9
    pk = doc['/FullPackage']
    t = np.array([p['Timestamp'] for p in pk], dtype=np.float64) / 1e9 - t0     # seconds first, then subtract
    return {'bvp': (t, _f32([p['Value']['waveform'] for p in pk])),
            'spo2': (t, _f32([p['Value']['o2saturation'] for p in pk]))}


def vitalvideo(video):
    """VitalVideos: <GUID>.json, the scenario whose RGB file is this video; timeseries are [milliseconds, value]."""
    video = Path(video)
    guid = video.stem.rsplit('_', 1)[0]
    doc = json.loads((video.parent / f'{guid}.json').read_text())
    name = video.stem
    rec = next(s['recordings'] for s in doc['scenarios'] if Path(s['recordings']['RGB']['filename']).stem == name)
    out = {}
    for key, ch in (('ppg', 'bvp'), ('spo2', 'spo2')):
        ts = np.asarray(rec[key]['timeseries'], dtype=np.float64)
        out[ch] = (ts[:, 0] / 1000, _f32(ts[:, 1]))
    return out


def sums(video):
    """SUMS (Summit Vitals): BVP.csv, RR.csv, SpO2.csv with Unix timestamps; frame clock from frames_timestamp.csv."""
    d = Path(video).parent

    def read(name, col):
        rows = list(csv.DictReader(open(d / name)))
        return np.array([float(r['timestamp']) for r in rows]), np.array([float(r[col]) for r in rows])

    t0 = float(next(csv.DictReader(open(d / 'frames_timestamp.csv')))['timestamp'])
    out = {}
    for name, col, ch in (('BVP.csv', 'bvp', 'bvp'), ('RR.csv', 'rr', 'resp'), ('SpO2.csv', 'spo2', 'spo2')):
        t, v = read(name, col)
        out[ch] = (t - t0, _f32(v))
    return out


READERS = {'UBFC-rPPG': ubfc_rppg, 'COHFACE': cohface, 'MMPD': mmpd, 'PURE': pure, 'VitalVideo': vitalvideo,
           'SUMS': sums}
