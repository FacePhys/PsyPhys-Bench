"""Prompt styles (configs/prompts/<name>.yaml): how a sample is asked.

A style gives a system prompt, how each frame is introduced (`frame_text`, e.g. '<{t:g} seconds>', or null for no
timestamp), and per task a question template, an answer format (answers.py) and optional variants. A task entry may
be overridden per dataset (`by_dataset`, any keys incl. `variants`), and a variant may override `template`,
`answer`, `frame_text` and set `option_order` (dataset | reversed). Without `variants` a task has one variant,
'default'; with them, every listed variant is a separate request of the same sample.

Template placeholders are filled from the sampled frames, never from configuration:
  {n} number of frames, {d} clip length in seconds rounded to 0.1, {fps} n / clip length, {options} the offered
  options joined with ', ' in the order realised for this request, {option_lines} the same options one per line,
  {lettered} the same options as 'A. x' lines. A system prompt may use {d} (clip length, 2 decimals).
render() receives (dataset, task, fields, frames) and never the Sample, so targets cannot enter a request.
Messages use an internal content list: {'type': 'text', 'text'} / {'type': 'image', 'path'}; client.py encodes it.
"""
from pathlib import Path

import yaml

from psyphys_bench.eval import answers

CONFIGS = Path(__file__).resolve().parents[1] / 'configs' / 'prompts'


def load_style(name):
    style = yaml.safe_load((CONFIGS / f'{name}.yaml').read_text())
    if style.get('name') != name:
        raise ValueError(f'prompt style file {name}.yaml declares name {style.get("name")!r}')
    return style


def task_entry(style, dataset, task, variant='default'):
    """The task entry with its dataset and variant overrides applied (plus 'option_order')."""
    entry = dict(style['tasks'][task])
    entry.update(entry.pop('by_dataset', {}).get(dataset, {}))
    chosen = dict((entry.pop('variants', None) or {}).get(variant) or {})
    entry['option_order'] = chosen.pop('option_order', 'dataset')
    entry.update(chosen)
    return entry


def variants(style, task, allowed=None):
    """Variant names of a task; `allowed` (a setting's `variants` list) keeps only the listed ones."""
    names = list(style['tasks'][task].get('variants') or {'default': {}})
    if allowed:
        names = [v for v in names if v in allowed or v == 'default']
        if not names:
            raise ValueError(f'none of the variants {allowed} exists for task {task}')
    return names


def answer_spec(style, dataset, task, fields, variant='default'):
    entry = task_entry(style, dataset, task, variant)
    (field_name, field), = fields.items()
    spec = answers.realise(entry['answer'], field_name, field, entry['option_order'])
    spec.update(style=style['name'], variant=variant)
    return spec


def render(style, dataset, task, fields, frames, variant='default', prompt_vars=None):
    """(messages, answer spec) for one request. frames: list of schema.Frames (one per media); prompt_vars: the
    sample's label-free template variables."""
    entry = task_entry(style, dataset, task, variant)
    spec = answer_spec(style, dataset, task, fields, variant)
    clip = frames[0]
    n, d = len(clip.items), clip.duration_s
    question = entry['template'].format(
        n=n, d=round(d, 1) if d else None, fps=round(n / d, 2) if d else None,
        options=', '.join(spec.get('options', [])), option_lines='\n'.join(spec.get('options', [])),
        lettered='\n'.join(f'{letter}. {o}' for letter, o in zip(spec.get('letters', []), spec.get('options', []))),
        **answers.template_vars(spec, prompt_vars or {}), **(prompt_vars or {}))
    frame_text = entry.get('frame_text', style.get('frame_text'))
    content = []
    # few-shot (P1b, 2026-11-16): worked examples go first, each as its own clip followed by its answer. The values
    # come from the TRAINING split via prompt_vars; no test label is ever in a request. `clip` stays frames[0], so
    # {n} and {d} keep describing the question's own clip.
    for shot, text in zip(frames[1:], (prompt_vars or {}).get('shot_answers', ())):
        for path, t in shot.items:
            if frame_text:
                content.append({'type': 'text', 'text': frame_text.format(t=t)})
            content.append({'type': 'image', 'path': path})
        content.append({'type': 'text', 'text': text})
    # images: false sends the question with no frames at all while {n} and {d} still describe the clip, so the text
    # is byte-identical to the setting it is the control for (experiment A's text-only arm, 2026-11-16).
    if entry.get('images', style.get('images', True)):
        for path, t in clip.items:
            if frame_text:
                content.append({'type': 'text', 'text': frame_text.format(t=t)})
            content.append({'type': 'image', 'path': path})
    content.append({'type': 'text', 'text': question})
    system = style.get('system')
    if system and '{d' in system:                   # a system prompt may state the clip length
        system = system.format(d=round(d, 2))
    messages = [{'role': 'system', 'content': system}] if system else []
    messages.append({'role': 'user', 'content': content})
    return messages, spec
