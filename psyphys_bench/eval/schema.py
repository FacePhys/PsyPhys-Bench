"""Data structures shared by the four parts (data, sampling, prompts, model) and the scorer.

A Sample's `target` is read only by the scorer: prompts.render() receives (dataset, task, fields, frames,
prompt_vars), never the
Sample, so labels cannot reach a model request by construction.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Field:
    """Answer field of a task. labels: option names in the dataset's order (class / gaze direction)."""
    type: str                      # 'number' | 'class' | 'gaze'
    labels: tuple = ()
    unit: str | None = None


@dataclass(frozen=True)
class Media:
    """One video or image of a sample. prebuilt: the frames built by psyphys_bench.build
    {'frames': [(path, time_s)], 'duration_s'}; source: unused here."""
    prebuilt: dict | None = None
    source: dict | None = None


@dataclass(frozen=True)
class Sample:
    sample_id: str                 # the index's item_id
    suite: str                     # 'signal' or 'state'
    dataset: str
    task: str
    subject: str
    media: tuple                   # tuple[Media, ...]; one entry now, more for paired-comparison questions later
    fields: dict                   # field name -> Field
    target: dict                   # ground truth, scorer only
    subsets: tuple
    meta: dict = field(default_factory=dict)
    source_id: str = ''            # for traceability only, never sent
    prompt_vars: dict = field(default_factory=dict)   # label-free text a prompt template may use


@dataclass(frozen=True)
class Frames:
    """Sampler output for one Media: image files with timestamps relative to the clip start, and the clip length."""
    items: tuple                   # ((path, time_s), ...)
    duration_s: float | None = None
