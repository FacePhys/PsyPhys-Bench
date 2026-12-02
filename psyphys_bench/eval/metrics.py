"""Signal-tier metrics (the code that produced the paper's numbers).

items: list of (row, status, value) with row = {'target', 'subject', 'index_id'}; status from answers.parse.
Two views: strict (all rows; an unusable answer is wrong for classes, replaced by the constant baseline for numbers
and gaze) and answered (usable answers only). The constant baseline is scored on the same rows.
"""
import collections
import math

import numpy as np

# Gaze convention (GazeHub): OpenCV camera axes, pitch > 0 up,
# yaw > 0 toward image left; coarse left/right as seen in the image, thresholds inclusive.
YAW_T, PITCH_T = 15.0, 10.0


def vector(pitch_deg, yaw_deg):
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    return [-math.cos(p) * math.sin(y), -math.sin(p), -math.cos(p) * math.cos(y)]


def pitch_yaw(v):
    x, y, z = np.asarray(v, dtype=float) / np.linalg.norm(v)
    return math.degrees(math.asin(-y)), math.degrees(math.atan2(-x, -z))


def coarse(pitch_deg, yaw_deg):
    v = 'up' if pitch_deg >= PITCH_T else 'down' if pitch_deg <= -PITCH_T else ''
    h = 'left' if yaw_deg >= YAW_T else 'right' if yaw_deg <= -YAW_T else ''
    return '-'.join(x for x in (v, h) if x) or 'center'


def angular_error(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def bootstrap_ci(per_subject, rng, n=1000):
    keys = list(per_subject)
    stats = [np.mean([per_subject[k] for k in rng.choices(keys, k=len(keys))]) for _ in range(n)]
    return [round(float(np.percentile(stats, 2.5)), 3), round(float(np.percentile(stats, 97.5)), 3)]


def detection_auc(items, threshold):
    """AUC of 'reading below threshold' from usable numeric answers (lower answer = more likely low); None if a class
    is missing. Ties get the average rank."""
    pairs = [(r['target']['value'] < threshold, -v) for r, s, v in items if s == 'valid']
    positives = sum(p for p, _ in pairs)
    if not positives or positives == len(pairs):
        return None
    order = sorted(range(len(pairs)), key=lambda i: pairs[i][1])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and pairs[order[j + 1]][1] == pairs[order[i]][1]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(r for r, (p, _) in zip(ranks, pairs) if p)
    return round((rank_sum - positives * (positives + 1) / 2) / (positives * (len(pairs) - positives)), 4)


def closed_f1(items):
    tp = sum(1 for r, s, v in items if s == 'valid' and v == 'closed' and r['target']['label'] == 'closed')
    fp = sum(1 for r, s, v in items if s == 'valid' and v == 'closed' and r['target']['label'] != 'closed')
    fn = sum(1 for r, s, v in items if r['target']['label'] == 'closed' and not (s == 'valid' and v == 'closed'))
    return round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else None


def numeric_metrics(items, constant, rng):
    truth = np.array([r['target']['value'] for r, _, _ in items])
    valid = np.array([s == 'valid' for _, s, _ in items])
    pred = np.array([v if s == 'valid' else constant for _, s, v in items], float)
    by_subject = collections.defaultdict(list)
    for (r, _, _), err in zip(items, np.abs(pred - truth)):
        by_subject[r['subject']].append(err)
    subject_mae = {k: float(np.mean(v)) for k, v in by_subject.items()}
    const_subject = collections.defaultdict(list)
    for r, _, _ in items:
        const_subject[r['subject']].append(abs(constant - r['target']['value']))
    out = dict(strict_mae=round(float(np.abs(pred - truth).mean()), 3),
               strict_subject_mae=round(float(np.mean(list(subject_mae.values()))), 3),
               strict_subject_mae_ci95=bootstrap_ci(subject_mae, rng),
               constant_mae=round(float(np.abs(constant - truth).mean()), 3),
               constant_subject_mae=round(float(np.mean([np.mean(v) for v in const_subject.values()])), 3),
               subjects=len(by_subject))
    if valid.any():
        p, t = pred[valid], truth[valid]
        out.update(answered_mae=round(float(np.abs(p - t).mean()), 3),
                   answered_rmse=round(float(np.sqrt(((p - t) ** 2).mean())), 3),
                   answered_pearson=round(float(np.corrcoef(p, t)[0, 1]), 3) if valid.sum() > 2 and p.std() > 0 else None,
                   answered_within_5=round(float((np.abs(p - t) <= 5).mean()), 3),
                   answered_pred_sd=round(float(p.std()), 3), answered_truth_sd=round(float(t.std()), 3))
    return out


def class_metrics(items, space, constant):
    truth = [r['target']['label'] for r, _, _ in items]
    pred = [v if s == 'valid' else None for _, s, v in items]

    def scores(p):
        recalls, f1s = [], []
        for c in space:
            tp = sum(1 for a, b in zip(truth, p) if a == c and b == c)
            n_true, n_pred = truth.count(c), sum(1 for b in p if b == c)
            if n_true:
                recalls.append(tp / n_true)
                f1s.append(2 * tp / (n_true + n_pred) if n_true + n_pred else 0.0)
        return dict(war=round(sum(a == b for a, b in zip(truth, p)) / len(truth), 4),
                    uar=round(float(np.mean(recalls)), 4), macro_f1=round(float(np.mean(f1s)), 4))

    out = {'strict_' + k: v for k, v in scores(pred).items()}
    out.update({'constant_' + k: v for k, v in scores([constant] * len(truth)).items()})
    answered = [(a, b) for a, b in zip(truth, pred) if b is not None]
    if answered:
        out['answered_war'] = round(sum(a == b for a, b in answered) / len(answered), 4)
    out['prediction_counts'] = dict(collections.Counter(b if b is not None else '<unusable>' for b in pred))
    return out


def direction_recall(items):
    """Mean per-direction recall of the 9-direction answer over the directions in the truth (an unusable answer is a
    miss): like UAR, it does not depend on how the directions are distributed (the paper's gaze metric)."""
    hits = collections.defaultdict(list)
    for r, s, v in items:
        hits[r['target']['coarse']].append(s == 'valid' and v['direction'] == r['target']['coarse'])
    return round(float(np.mean([np.mean(h) for h in hits.values()])), 4)


def balanced_hit_ci(labels, hits, rng, n=1000, groups=None):
    """95% percentile interval of the class-balanced hit rate (UAR, balanced accuracy, direction recall), resampling
    rows with replacement; classes absent from a resample are left out of its mean, as in the point estimate.
    groups (e.g. the subject of each row): resample whole groups instead of rows, for sets whose rows within a
    subject are not independent (a few dozen subjects, several clips each)."""
    gen = np.random.default_rng(rng.randrange(2 ** 32))
    codes = np.unique(np.asarray(labels), return_inverse=True)[1]
    hits = np.asarray(hits, float)
    by_group = None
    if groups is not None:
        index = collections.defaultdict(list)
        for i, g in enumerate(groups):
            index[g].append(i)
        by_group = [np.asarray(v) for v in index.values()]
    stats = []
    for _ in range(n):
        idx = (gen.integers(0, len(codes), len(codes)) if by_group is None else
               np.concatenate([by_group[k] for k in gen.integers(0, len(by_group), len(by_group))]))
        count = np.bincount(codes[idx], minlength=codes.max() + 1)
        got = np.bincount(codes[idx], weights=hits[idx], minlength=codes.max() + 1)
        stats.append(float(np.mean(got[count > 0] / count[count > 0])))
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def gaze_metrics(items, constant_vec, labels=None):
    """labels: optional index id -> alternative label vector (angular error only)."""
    const_dir = coarse(*pitch_yaw(constant_vec))
    errors, coarse_hits, answered = [], [], []
    for r, s, v in items:
        t = np.array(labels[r['index_id']] if labels else r['target']['vector'])
        fine = s == 'valid' and v['yaw'] is not None
        p = np.array(vector(v['pitch'], v['yaw'])) if fine else constant_vec
        errors.append(angular_error(p, t))
        if fine:
            answered.append(errors[-1])
        coarse_hits.append(s == 'valid' and v['direction'] == r['target']['coarse'])
    truth_dirs = [r['target']['coarse'] for r, _, _ in items]
    return dict(strict_angular_error=round(float(np.mean(errors)), 3),
                answered_angular_error=round(float(np.mean(answered)), 3) if answered else None,
                fine_answer_rate=round(len(answered) / len(items), 4),
                strict_direction_acc=round(float(np.mean(coarse_hits)), 4),
                constant_angular_error=round(float(np.mean([angular_error(constant_vec, np.array(
                    labels[r['index_id']] if labels else r['target']['vector'])) for r, _, _ in items])), 3),
                constant_direction_acc=round(float(np.mean([d == const_dir for d in truth_dirs])), 4))
