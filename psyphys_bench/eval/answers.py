"""Answer formats: how an answer is requested (the realised answer spec) and parsed back.

Every prediction record stores the answer spec realised for its request (format, JSON key, options in the order
shown, ...); the scorer parses with that stored spec and never re-derives it from configuration.
- strict (the scored view): the answer text with Markdown code fences removed must hold one JSON object (first '{' to
  last '}'); when that span is not valid JSON, the last balanced {...} in the text is used instead. {"unsupported":
  true} is a refusal; numbers must be finite int/float (not bool); labels must match an offered option exactly
  (case-insensitive). json_label with `label_map` shows the map's keys as options and reports the mapped label (the
  gaze regions).
- lenient (reported for reference only): exactly one plausible number / exactly one offered option named in the text.
Statuses: valid / refused / format_error / failed (not answered: truncated, request error, or empty with nothing in
`reasoning` either). A thinking model that never closes its reasoning block has its answer read from `reasoning`.
"""
import json
import math
import re

from psyphys_bench.eval import metrics

MULTI_FIELD = ()

PLAUSIBLE = {'heart_rate': (30, 240), 'oxygen_saturation': (50, 100), 'respiration_rate': (2, 80)}


def realise(answer_cfg, field_name, field, option_order='dataset'):
    """Answer spec for one request. answer_cfg comes from the prompt style; options follow option_order."""
    fmt = answer_cfg['format']
    spec = dict(format=fmt, field=field_name)
    if fmt == 'json_number':
        spec.update(key=answer_cfg['key'], plausible=list(PLAUSIBLE[field_name]))
    elif fmt == 'json_label' and answer_cfg.get('label_map'):
        label_map = dict(answer_cfg['label_map'])
        if set(label_map.values()) - set(field.labels):
            raise ValueError(f'label_map targets outside the field labels: {set(label_map.values()) - set(field.labels)}')
        names = list(label_map)
        spec.update(key=answer_cfg['key'], options=names[::-1] if option_order == 'reversed' else names,
                    label_map=label_map, field_type=field.type)
    elif fmt == 'json_label':
        labels = list(field.labels)
        spec.update(key=answer_cfg['key'], options=labels[::-1] if option_order == 'reversed' else labels)
    elif fmt == 'json_gaze':
        spec.update(keys=dict(answer_cfg['keys']), options=list(field.labels))
    elif fmt == 'letter_mcq':
        labels = list(field.labels)
        options = labels[::-1] if option_order == 'reversed' else labels
        spec.update(key=answer_cfg['key'], options=options, letters=[chr(65 + i) for i in range(len(options))],
                    field_type=field.type)
    else:
        raise ValueError('unknown answer format: ' + fmt)
    return spec


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def from_reasoning(record):
    """The server reported no content but the reasoning holds the output: the model never closed its <think> block."""
    return (record['status'] == 'empty' and not (record.get('answer') or '').strip()
            and bool((record.get('reasoning') or '').strip()))


def answer_text(record):
    """The model's answer text. A thinking model that never closes its <think> block leaves the content empty and the
    server's reasoning parser keeps the whole output, the answer included, in `reasoning`; an answer there counts
    (user decision 2026-11-07, docs/PROTOCOL.md). The raw record is unchanged: its status stays 'empty'."""
    return (record.get('answer') or '').strip() or (record.get('reasoning') or '')


def parse(record, spec):
    """(status, value) for a prediction record {'status', 'answer', 'reasoning'}."""
    if record['status'] != 'ok' and not from_reasoning(record):
        return 'failed', None
    text = answer_text(record).replace('```json', '').replace('```', '')
    i, j = text.find('{'), text.rfind('}')
    try:
        obj = json.loads(text[i:j + 1]) if 0 <= i < j else None
    except json.JSONDecodeError:
        obj = None
    if obj is None:                      # answers that repeat the JSON, or put text between two of them
        objs = _json_objects(text)       # (InternVL3.5-38B writes a stray </think> and the object twice)
        obj = objs[-1] if objs else None
    if not isinstance(obj, dict):
        return 'format_error', None
    if obj.get('unsupported') is True:
        return 'refused', None
    fmt = spec['format']
    if fmt == 'json_gaze':
        keys = spec['keys']
        angles = [obj.get(keys['yaw']), obj.get(keys['pitch'])]
        fine = all(_is_number(x) for x in angles)
        if 'direction' not in keys:          # angles-only prompt: the region follows from the angles with the ground
            if not fine:                      # truth's own thresholds, as the specialists' regions do
                return 'format_error', None
            yaw, pitch = float(angles[0]), float(angles[1])
            return 'valid', dict(direction=metrics.coarse(pitch, yaw), yaw=yaw, pitch=pitch)
        direction = str(obj.get(keys['direction'], '')).strip().lower()
        if direction not in spec['options'] and not fine:
            return 'format_error', None
        return 'valid', dict(direction=direction if direction in spec['options'] else None,
                             yaw=float(angles[0]) if fine else None, pitch=float(angles[1]) if fine else None)
    value = obj.get(spec['key'])
    if fmt == 'letter_mcq':
        letter = str(value).strip().upper().rstrip('.') if value is not None else ''
        if letter not in spec['letters']:
            return 'format_error', None
        return 'valid', option_value(spec, spec['options'][spec['letters'].index(letter)])
    if fmt == 'json_number':
        return ('valid', float(value)) if _is_number(value) else ('format_error', None)
    label = str(value).strip().lower() if value is not None else ''
    match = [o for o in spec['options'] if o.lower() == label]
    return ('valid', _mapped(spec, match[0])) if match else ('format_error', None)


def _mapped(spec, option):
    """Canonical value of a matched option (label_map / gaze field), else the option itself."""
    option = spec.get('label_map', {}).get(option, option)
    return dict(direction=option, yaw=None, pitch=None) if spec.get('field_type') == 'gaze' else option


def option_value(spec, option):
    """The value shape the scorer expects for a matched option: a dict for a gaze field, else the option itself."""
    return dict(direction=option, yaw=None, pitch=None) if spec.get('field_type') == 'gaze' else option


def parse_lenient(record, spec):
    status, value = parse(record, spec)
    if status != 'format_error':
        return status, value
    fmt = spec['format']
    if fmt == 'letter_mcq':
        raw = answer_text(record).replace('```json', '').replace('```', '').strip()
        bare = re.fullmatch(r'\W*([A-Z])\W*', raw)
        if bare and bare.group(1) in spec['letters']:
            return 'valid', option_value(spec, spec['options'][spec['letters'].index(bare.group(1))])
        low = raw.lower()
        found = [o for o in spec['options'] if re.search(r'(?<![a-z-])' + re.escape(o.lower()) + r'(?![a-z-])', low)]
        return ('valid', option_value(spec, found[0])) if len(found) == 1 else (status, None)
    text = answer_text(record).lower()
    if fmt == 'json_number':
        low, high = spec['plausible']
        numbers = {float(x) for x in re.findall(r'(?<![\d.])\d+(?:\.\d+)?', text) if low <= float(x) <= high}
        return ('valid', numbers.pop()) if len(numbers) == 1 else (status, None)
    if fmt == 'json_gaze':
        found = {o for o in spec['options'] if re.search(r'(?<![a-z-])' + re.escape(o) + r'(?![a-z-])', text)}
        return ('valid', dict(direction=found.pop(), yaw=None, pitch=None)) if len(found) == 1 else (status, None)
    found = [o for o in spec['options'] if re.search(r'(?<![a-z])' + re.escape(o.lower()) + r'(?![a-z])', text)]
    return ('valid', _mapped(spec, found[0])) if len(found) == 1 else (status, None)


def template_vars(spec, prompt_vars):
    """Extra template placeholders of an answer format (none for the formats used here)."""
    return {}


def _json_objects(answer):
    objs = []
    for m in re.findall(r'\{[^{}]*\}', answer):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict):
                objs.append(obj)
        except json.JSONDecodeError:
            pass
    return objs
