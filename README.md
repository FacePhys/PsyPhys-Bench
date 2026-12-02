# PsyPhys-Bench

**Can vision-language models perceive psychological and physiological states from faces?**

PsyPhys-Bench evaluates whether VLMs can read six signals from face and upper-body video and judge three states that
depend on them:

| Tier | Task | Test sets | Metric |
|---|---|---|---|
| Signal | Emotion | DFEW, MAFW, CREMA-D (visual and acted), RAVDESS | UAR |
| Signal | Gaze direction (nine regions) | Gaze360, MPIIFaceGaze, Columbia Gaze, RT-GENE | mean recall over regions |
| Signal | Eye state | CEW, RT-BENE, ZJU Eyeblink | balanced accuracy |
| Signal | Heart rate | UBFC-rPPG, PURE, COHFACE, MMPD, VitalVideos | subject-macro MAE and within-test-set Pearson r |
| Signal | Respiration rate | COHFACE, SUMS | subject-macro MAE and Pearson r |
| Signal | SpO2 (observability control) | PURE, VitalVideos, SUMS | subject-macro MAE and Pearson r |
| State | Attention | DMD (driver looking at the road), DAiSEE (engagement, identity-balanced) | balanced accuracy |
| State | Drowsiness | UTA-RLDD, DROZY | balanced accuracy |
| State | Recent exercise | MMPD | balanced accuracy |

Physiological labels are recomputed from the contact-sensor waveforms recorded with each video, every score is read
against a constant predictor or chance, and the splits are audited for identity shortcuts. The paper's main
evaluation uses the **lite split** of the signal tier (7,868 items) and the state tier (2,242 items, plus the official
DAiSEE test split kept as a shortcut audit), 10,110 items from 21 public datasets in total; the full signal pool has
120,430 items.

**What is released.** No video, frame or image of any source dataset is redistributed. This repository holds the
code that rebuilds every model input and label from your own copies of the datasets, checks the result against the
paper's inputs, runs a model through an OpenAI-compatible API and scores it with the paper's rules. The index (which
file, which frames, which crop, which window) will be released on Hugging Face as `FacePhys/PsyPhys-Bench` (coming
soon). The model of the paper, PsyPhys-VLM, is coming later.

## Install

```bash
pip install -e .          # Python >= 3.10
```

Exact pixel reproduction was verified with `opencv-python-headless==4.10.0.84` and `numpy==1.26.4` (pinned in
`pyproject.toml`); other OpenCV builds decode and resize the same frames, but can differ by a gray level.

## 1. Get the datasets and the index

Request each dataset from its owners; `docs/DATASETS.md` lists where, under which terms, and the folder layout the
builder expects. Then download the index (once it is released):

```bash
huggingface-cli download FacePhys/PsyPhys-Bench --repo-type dataset --local-dir psyphys-index
```

Write a `roots.yaml` mapping each dataset to its folder (`configs/roots.example.yaml`). Datasets without a root are
skipped, so you can start with a subset.

## 2. Build the inputs and labels

```bash
python -m psyphys_bench.build --index psyphys-index/index --roots roots.yaml --out psyphys-data
python -m psyphys_bench.check --index psyphys-index/index --data psyphys-data
```

`build` decodes the frames each item used, crops and resizes them as the evaluation did, and writes the labels: heart
rate, respiration rate and SpO2 from the contact sensors, the other labels from each dataset's own annotation
files. `check` compares every frame (pixel hash) and every dataset's labels (checksum) with what the paper evaluated.
Add `--subset full` to build the whole signal pool.

## 3. Run a model

Serve the model behind an OpenAI-compatible endpoint (for example `vllm serve`), copy
`psyphys_bench/configs/models/example.yaml`, and run:

```bash
python -m psyphys_bench.eval.infer --model my_model.yaml --index psyphys-index/index --data psyphys-data --out runs/my_model
python -m psyphys_bench.eval.judge runs/my_model --endpoint http://JUDGE_HOST:PORT/v1     # optional, see below
python -m psyphys_bench.eval.score runs/my_model --index psyphys-index/index --data psyphys-data
```

`infer` sends the paper's main-setting requests (timestamped frame lists, the prompts in
`psyphys_bench/configs/prompts/`, three question forms for every state item) and resumes where it stopped. `judge`
asks a text-only model (the paper used gpt-oss-20b, greedy) to map answers the strict parser rejects to an option or
a number; it sees only the answer and the options. `score` writes `scores.json` with every test set, the task means,
the state categories and their 95% subject-bootstrap intervals. Unusable answers count as wrong, or take the
constant predictor's value for the rates.

## Reproducibility

The release code was checked against the paper's internal pipeline:

- labels of all 124,280 items equal the paper's (11,447 physiological windows recomputed from the sensors, the rest
  from the datasets' annotation files);
- rebuilt frames equal the evaluated frames pixel for pixel, except 14 of 822,180 video frames that differ by one
  gray level at one pixel (`index/known_frame_differences.json`; the checker accepts them);
- the scorer reproduces the paper's numbers, intervals included, from the paper's own predictions.

Known limits of a rebuild from public copies are listed in `docs/DATASETS.md` (VitalVideos subset, the UTA-RLDD
mirror, Gaze360 preprocessing).

## License

Code: see `LICENSE`. The index and the labels shipped for CREMA-D, RAVDESS, MPIIFaceGaze, RT-GENE and RT-BENE are
under the terms in the Hugging Face dataset card; every source dataset stays under its own license, and its use
requires the owners' permission where they ask for it. The benchmark is for non-commercial research.
