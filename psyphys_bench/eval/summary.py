"""The paper's summary numbers for one model.

Signal tier: per task the equal-weight mean over its test sets of the main metric, and for the rates the mean Pearson
r over the test sets whose answers vary.
State tier (the paper's Table 2 and Sec. 4.3):
    Attention       = mean(BA DMD, BA DAiSEE identity-balanced)
    Drowsiness      = mean(BA UTA-RLDD, BA DROZY)
    Recent exercise = BA MMPD
Each draw resamples whole subjects inside every dataset, scores all three question forms on that same draw, averages
the forms within a dataset and then the datasets with equal weight; the interval is the percentile interval of the
draws. One generator (seed 0) runs over the datasets in a fixed order, so every model sees the same draws. A category
is above chance when the lower end of its interval is.
"""
import collections

import numpy as np

from psyphys_bench.eval.data import STATE_LABELS

PERCEPTION = [
    ('emotion', 'strict_uar', ['DFEW/visual_emotion', 'MAFW/visual_emotion', 'CREMA-D/visual_emotion',
                               'CREMA-D/acted_emotion', 'RAVDESS/acted_emotion']),
    ('eye_state', 'strict_balanced_acc', ['CEW/eye_state', 'RT-BENE/eye_state', 'ZJU-Eyeblink/eye_state']),
    ('gaze', 'strict_direction_recall', ['Gaze360/gaze_direction', 'MPIIFaceGaze/gaze_direction',
                                         'ColumbiaGaze/gaze_direction', 'RT-GENE/gaze_direction']),
    ('heart_rate', 'strict_subject_mae', ['UBFC-rPPG/heart_rate', 'PURE/heart_rate', 'MMPD/heart_rate',
                                          'COHFACE/heart_rate', 'VitalVideo/heart_rate']),
    ('respiration_rate', 'strict_subject_mae', ['COHFACE/respiration_rate', 'SUMS/respiration_rate']),
    ('oxygen_saturation', 'strict_subject_mae', ['PURE/oxygen_saturation', 'VitalVideo/oxygen_saturation',
                                                 'SUMS/oxygen_saturation']),
]
CATEGORIES = {'attention': ['DMD', 'DAiSEE-balanced'], 'drowsiness': ['UTA-RLDD', 'DROZY'], 'recent_exercise': ['MMPD']}
CHANCE = {'attention': 0.5, 'drowsiness': 1 / 3, 'recent_exercise': 0.5}
DS_CHANCE = {'DMD': 0.5, 'DAiSEE': 0.5, 'DAiSEE-balanced': 0.5, 'UTA-RLDD': 1 / 3, 'DROZY': 1 / 3, 'MMPD': 0.5}
DS_TASK = {'DMD': 'road_attention', 'DAiSEE': 'engagement', 'DAiSEE-balanced': 'engagement',
           'UTA-RLDD': 'drowsiness', 'DROZY': 'drowsiness', 'MMPD': 'exercise_phase'}


def balanced_accuracy(items, labels):
    code = {c: i for i, c in enumerate(labels)}
    codes = np.array([code[t] for t, _, _ in items])
    hits = np.array([t == p for t, p, _ in items], float)
    count = np.bincount(codes, minlength=len(labels))
    return float(np.mean(np.bincount(codes, weights=hits, minlength=len(labels))[count > 0] / count[count > 0]))


def dataset_draws(per_variant, labels, gen, n):
    """n bootstrap values of the mean balanced accuracy over the forms, resampling whole subjects."""
    first = per_variant[0]
    index = collections.defaultdict(list)
    for i, (_, _, g) in enumerate(first):
        index[g].append(i)
    by_group = [np.asarray(v) for v in index.values()]
    code = {c: i for i, c in enumerate(labels)}
    codes = np.array([code[t] for t, _, _ in first])
    hits = [np.array([t == p for t, p, _ in v], float) for v in per_variant]
    draws = []
    for _ in range(n):
        idx = np.concatenate([by_group[k] for k in gen.integers(0, len(by_group), len(by_group))])
        count = np.bincount(codes[idx], minlength=len(labels))
        draws.append(float(np.mean([np.mean(np.bincount(codes[idx], weights=h[idx], minlength=len(labels))[count > 0]
                                            / count[count > 0]) for h in hits])))
    return np.array(draws)


def state_datasets(items, boots=1000, incomplete=()):
    """items: {(dataset, task): {form: [(target, prediction, subject)]}} in index order (score.state_items).
    incomplete: datasets with items not built or predictions missing; scored on what there is, flagged, and kept
    out of the categories (DAiSEE-balanced follows DAiSEE)."""
    incomplete = set(incomplete) | ({'DAiSEE-balanced'} if 'DAiSEE' in incomplete else set())
    gen = np.random.default_rng(0)
    datasets, draws = {}, {}
    for (ds, task), by_variant in items.items():
        per_variant = [by_variant[v] for v in sorted(by_variant)]
        if not per_variant or any(len(v) != len(per_variant[0]) for v in per_variant):
            continue                                    # a form is missing answers: no number for this dataset
        labels = STATE_LABELS[task]
        draws[ds] = dataset_draws(per_variant, labels, gen, boots)
        lo, hi = float(np.percentile(draws[ds], 2.5)), float(np.percentile(draws[ds], 97.5))
        datasets[ds] = dict(task=task, rows=len(per_variant[0]), forms=sorted(by_variant),
                            per_form={v: balanced_accuracy(by_variant[v], labels) for v in sorted(by_variant)},
                            mean_balanced_accuracy=float(np.mean([balanced_accuracy(v, labels) for v in per_variant])),
                            ci95=[lo, hi], chance=DS_CHANCE[ds], above_chance=lo > DS_CHANCE[ds],
                            complete=ds not in incomplete)
    categories = {}
    for name, members in CATEGORIES.items():
        if any(ds not in draws or ds in incomplete for ds in members):
            categories[name] = dict(value=None, ci95=None,
                                    missing=[ds for ds in members if ds not in draws or ds in incomplete])
            continue
        stat = np.mean([draws[ds] for ds in members], axis=0)
        lo, hi = float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))
        categories[name] = dict(value=float(np.mean([datasets[ds]['mean_balanced_accuracy'] for ds in members])),
                                ci95=[lo, hi], chance=CHANCE[name], above_chance=lo > CHANCE[name], datasets=members)
    return dict(datasets=datasets, categories=categories)


def summarize(signal, state):
    out = {}
    if signal:
        for task, key, groups in PERCEPTION:
            per = {g: signal[g] for g in groups if g in signal and key in signal[g] and signal[g].get('complete', True)}
            mean = float(np.mean([e[key] for e in per.values()])) if len(per) == len(groups) else None
            pearson = [e.get('answered_pearson') for e in per.values() if e.get('answered_pearson') is not None]
            out[task] = dict(metric=key, mean=mean, test_sets=len(per),
                             **({'mean_pearson': float(np.mean(pearson)) if pearson else None}
                                if key == 'strict_subject_mae' else {}))
    if state:
        out.update({name: c for name, c in state['categories'].items()})
    return out
