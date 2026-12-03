<p align="center">
  <img src="assets/facephys_logo.png" alt="FacePhys" width="300"/>
</p>

<h1 align="center">PsyPhys-Bench</h1>

<p align="center">
  <em>Can Vision-Language Models Perceive Psychological and Physiological States from Faces?</em>
</p>

<p align="center">
  Yifei Li<sup>*</sup> &nbsp;·&nbsp; Juncheng Yan<sup>*</sup> &nbsp;·&nbsp; Naichuan Zheng<sup>*</sup> &nbsp;·&nbsp;
  Jack Tang<sup>*</sup> &nbsp;·&nbsp; Peiyu Wang<sup>*</sup> &nbsp;·&nbsp; Mingyu Zhang &nbsp;·&nbsp;
  Yiru Zhang &nbsp;·&nbsp; Yuntao Wang &nbsp;·&nbsp; Yuanchun Shi
</p>

<p align="center">
  <b>FacePhys Team</b><br/>
  <sup>*</sup>Equal contribution
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Paper-coming_soon-00A19F" alt="Paper"/>
  <a href="https://github.com/FacePhys/PsyPhys-Bench"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github" alt="Code"/></a>
  <a href="https://huggingface.co/datasets/FacePhys/PsyPhys-Bench"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Index-Hugging_Face-00A19F" alt="Hugging Face index"/></a>
  <a href="https://facephys.github.io/PsyPhys-Bench/"><img src="https://img.shields.io/badge/%F0%9F%8C%90_Project_Page-PsyPhys--Bench-00A19F" alt="Project page"/></a>
  <img src="https://img.shields.io/badge/Model-coming_later-lightgrey" alt="Model"/>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="PsyPhys-Bench overview" width="96%"/>
</p>

<p align="center">
  <em><b>PsyPhys-Bench evaluates signal perception and state recognition from faces and upper-body video.</b>
  Left: the input of each signal (one frame for gaze and eye state, 16 frames for emotion, 10 s for heart rate and
  SpO<sub>2</sub>, 30 s for respiration) and the three states that draw on them. Right: scores on the nine tasks.
  VLMs read emotion and eye state but not physiology.</em>
</p>

---

## Abstract

Vision-language models (VLMs) are increasingly used to infer human states from video. These states show through
different cues, from facial expressions of emotion to changes in pulse and breathing after physical exertion. Yet
existing human-centric benchmarks focus on facial cues, leaving VLMs' ability to perceive the full range of human
states untested. We introduce **PsyPhys-Bench**, a systematic evaluation of both kinds of cues: **10,110 test items
from 21 public datasets** that cover six facial and physiological signals, with physiological labels from contact
sensors, and three states that depend on these signals. Across **30 VLMs**, emotion and eye state are recognized well
above chance and gaze partly, but physiological estimates do not follow the contact sensors (**r ≤ 0.17**),
regardless of model size or thinking mode. States follow the same split: driver attention, which depends on gaze,
is judged above chance in nearly every run, while recent exercise, which depends on heart rate, is recognized in
almost none. Given the measured heart rate as text, three large VLMs do recognize recent exercise, so the failure
lies in perception. The pulse and breathing are present in the input frames but are lost in the visual encoder,
whose early layers suppress the small color change of the pulse, and no component before the language model
compares neighboring frames. **PsyPhys-VLM** adds skin-color averaging and frame comparison alongside the encoder of
a 2B VLM; on held-out datasets it reaches 4.9 bpm on heart rate and recognizes recent exercise from its own readings
at 60.9% balanced accuracy, against at most 52.7% for the VLMs.

## Two Tiers, Nine Tasks

| Tier | Task | Test sets | Label | Metric |
| --- | --- | --- | --- | --- |
| **Signal perception** | Emotion | DFEW, MAFW, CREMA-D (visual and acted), RAVDESS | dataset annotation | UAR |
| | Gaze direction | Gaze360, MPIIFaceGaze, Columbia Gaze, RT-GENE | measured angle → nine regions | mean recall over regions |
| | Eye state | CEW, RT-BENE, ZJU Eyeblink | dataset annotation | balanced accuracy |
| | Heart rate | UBFC-rPPG, PURE, COHFACE, MMPD, VitalVideos | contact BVP, 10 s windows | subject-macro MAE + Pearson r |
| | Respiration rate | COHFACE, SUMS | respiration belt, 30 s windows | subject-macro MAE + Pearson r |
| | SpO<sub>2</sub> (observability control) | PURE, VitalVideos, SUMS | pulse oximeter, 10 s windows | subject-macro MAE + Pearson r |
| **State recognition** | Attention | DMD (driver looking at the road), DAiSEE (engagement, identity-balanced) | per-frame gaze annotation / observer ratings | balanced accuracy |
| | Drowsiness | UTA-RLDD, DROZY | self-report / Karolinska Sleepiness Scale | balanced accuracy |
| | Recent exercise | MMPD | recorded before or after exercise | balanced accuracy |

The main evaluation uses the **lite split** of the signal tier (**7,868 items** from a pool of 120,430, at most 400
per test set, classes balanced and subjects spread evenly) and the **state tier** (**2,242 items**). Every numeric
estimate is read against a **constant predictor** that answers the training-set median, every class score against
chance, and intervals resample whole subjects.

<p align="center">
  <img src="assets/benchmark.png" alt="Tasks and test sets" width="92%"/>
</p>

<p align="center">
  <em><b>Tasks and test sets.</b> (a) Six signals and three states over 27 test sets. (b) Items per task in the lite
  split and the state tier.</em>
</p>

## Benchmark Construction

- **Labels from sensors, not from watching.** Heart rate and respiration rate are recomputed from the raw contact
  waveforms recorded with each video (spectral peak with a harmonic check), and SpO<sub>2</sub> is the oximeter mean.
  Quality control removes **2,007 of 13,454** candidate windows whose sensor signal is unreliable, whose heart rate
  disagrees with the device or beat-to-beat rate, or whose face is not visible.
- **Inputs matched to each signal.** Heart rate and SpO<sub>2</sub> get a fixed face crop at 6 fps over 10 s,
  respiration the head and upper chest at 2 fps over 30 s, all as lossless PNG with a timestamp before each frame,
  because chroma subsampling removes the color change of the pulse.
- **Audited splits.** Physiological corpora are held out whole. On the official DAiSEE test set, the 88 distracted
  clips come from 16 of 21 students, 25 from one person; PsyPhys-Bench pairs each with an engaged clip of the same
  student and session, and keeps the official split only as a shortcut audit.
- **Three phrasings per state question**, varying option order and answer format; their scores are averaged.

## Key Findings

| | Finding |
| :-: | --- |
| **r ≤ 0.17** | **Physiology stays at the constant predictor.** The best heart-rate error is 15.0 bpm against 16.2 for the constant, respiration 5.2 against 5.7 brpm, and no model's estimates correlate with the sensors above r = 0.17, whatever its size, provider or thinking mode. |
| **86 %** | **Answers come from a prior.** Qwen3.5-397B answers 72 bpm for 86% of heart-rate clips and Qwen3-VL-8B 12 breaths/min for all 365 respiration clips. Rewording the question, explaining how the pulse changes skin color, or adding labeled examples spreads the answers but leaves them uncorrelated with the sensor (\|r\| ≤ 0.33). |
| **41 / 44 vs 3 / 44** | **States follow the signals they depend on.** Whether a driver looks at the road is judged above chance in 41 of 44 runs; recent exercise, which shows in heart rate, in only 3, none by more than 0.03. |
| **0.53 → 0.72** | **The bottleneck is perception.** Given the sensor heart rate as text, InternVL3-78B rises from 0.527 to 0.715 on recent exercise, and Qwen3.8-27B and Qwen3.5-397B rise similarly. |
| **0.85 → ≤ 0.11** | **The encoder loses the pulse.** A training-free rPPG method recovers heart rate from the very frames the VLMs receive (r = 0.85). A linear decoder reads it from every VLM's patch embedding (r = 0.83-0.86) but not after the projector (r ≤ 0.11); the early attention and MLP branches partly cancel an injected pulse while natural variation in the same band buries what remains. |
| **±0.2 bpm** | **Answers ignore the temporal evidence.** Freezing or shuffling the frames barely changes the answers, and as an imposed facial flicker sweeps from 48 to 108 bpm, no model's mean answer moves by more than 0.2 bpm. |

<p align="center">
  <img src="assets/prior.png" alt="Answers from a prior" width="62%"/>
</p>

<p align="center">
  <em><b>Answers from a prior.</b> VLMs answer heart-rate questions with a few habitual values that do not follow the
  sensor; PsyPhys-VLM follows it on the same clips.</em>
</p>

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/pulse_maps.png" alt="Pulse maps" width="100%"/></td>
    <td width="50%" align="center"><img src="assets/interventions.png" alt="Changing the visual input" width="100%"/></td>
  </tr>
  <tr>
    <td><em><b>Where the pulse disappears.</b> Pulse power per patch through the layers: the rPPG specialists keep and
    strengthen it, the VLM encoders flatten it from their first layer (1 = no pulse).</em></td>
    <td><em><b>Changing the visual input.</b> Freezing or shuffling the frames, or imposing a facial flicker or torso
    sway at a set rate, leaves the answers where they were.</em></td>
  </tr>
</table>

## PsyPhys-VLM (coming later)

To test the diagnosis, PsyPhys-VLM keeps the frozen encoder of Qwen3-VL-2B for semantic tasks and adds the two
missing operations beside it from the source video: skin color averaged at source resolution, a pixel pathway that
differences neighboring face frames, and optical flow over the upper body. Removing the pixel pathway breaks heart
rate and removing the flow breaks respiration, so each rate depends on the operation the analysis assigns to it.

<p align="center">
  <img src="assets/psyphys_vlm.png" alt="PsyPhys-VLM" width="62%"/>
</p>

## Leaderboard

Main setting: lite split of the signal tier and the state tier. Rates are subject-macro MAE with the mean
within-test-set Pearson r in brackets (c: the same answer for every item, so r is undefined). Attention is the mean
of DMD and identity-balanced DAiSEE, Drowsiness the mean of UTA-RLDD and DROZY. 🧠 thinking on. Per-dataset results
and 95% intervals are in the paper's supplement.

<details>
<summary><b>All 44 general-VLM runs and PsyPhys-VLM</b> (click to expand)</summary>

| Model | Emotion UAR ↑ | Eye BA ↑ | Gaze recall ↑ | HR MAE (r) ↓ | RR MAE (r) ↓ | SpO₂ MAE (r) ↓ | Attention ↑ | Drowsiness ↑ | Recent exercise ↑ |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| *Constant predictor / chance* | 0.138 | 0.500 | 0.125 | 16.23 | 5.70 | 1.93 | 0.500 | 0.333 | 0.500 |
| *Companion model (coming later)* | | | | | | | | | |
| **PsyPhys-VLM (ours)** | 0.563 | 0.916 | 0.290 | 4.86 (+0.74) | 1.06 (+0.79) | 1.71 (-0.01) | 0.713 | 0.438 | 0.609 |
| *Proprietary VLMs (API)* | | | | | | | | | |
| Gemini-4-Argon | 0.532 | 0.896 | 0.401 | 17.06 (+0.17) | 5.58 (+0.12) | 2.21 (+0.05) | 0.613 | 0.450 | 0.392 |
| Gemini-3.8-Flash | 0.518 | 0.882 | 0.321 | 14.97 (+0.17) | 5.67 (+0.17) | 2.12 (+0.14) | 0.530 | 0.387 | 0.453 |
| Kimi-K3.1-Pro 🧠 | 0.496 | 0.781 | 0.212 | 15.68 (+0.09) | 6.15 (+0.04) | 2.09 (+0.02) | 0.661 | 0.356 | 0.468 |
| Qwen3.8-Max | 0.488 | 0.838 | 0.319 | 15.91 (+0.05) | 5.90 (+0.06) | 2.09 (+0.05) | 0.586 | 0.458 | 0.505 |
| Seed-2.1-Pro | 0.469 | 0.741 | 0.186 | 16.81 (+0.04) | 5.67 (+0.10) | 2.18 (+0.06) | 0.612 | 0.420 | 0.517 |
| *Open-weight VLMs* | | | | | | | | | |
| Qwen3.5-397B-A17B 🧠 | 0.478 | 0.824 | 0.240 | 15.59 (+0.10) | 6.37 (+0.01) | 2.16 (+0.02) | 0.570 | 0.448 | 0.498 |
| Qwen3.5-397B-A17B | 0.464 | 0.831 | 0.230 | 15.70 (+0.10) | 6.00 (+0.05) | 1.97 (+0.11) | 0.566 | 0.380 | 0.521 |
| Qwen3.5-27B | 0.453 | 0.810 | 0.233 | 16.45 (+0.08) | 6.64 (+0.10) | 2.18 (-0.02) | 0.551 | 0.402 | 0.514 |
| Qwen3.6-27B | 0.452 | 0.829 | 0.236 | 17.18 (+0.03) | 5.97 (+0.02) | 2.12 (+0.04) | 0.569 | 0.414 | 0.496 |
| Qwen3.5-27B 🧠 | 0.448 | 0.798 | 0.246 | 15.93 (+0.08) | 6.61 (-0.01) | 2.15 (-0.02) | 0.551 | 0.436 | 0.505 |
| Qwen3.5-122B-A10B | 0.447 | 0.827 | 0.214 | 16.29 (+0.07) | 6.76 (+0.03) | 2.10 (+0.05) | 0.580 | 0.435 | 0.515 |
| Qwen3.6-27B 🧠 | 0.447 | 0.812 | 0.221 | 16.82 (+0.03) | 6.66 (+0.01) | 2.09 (-0.03) | 0.576 | 0.435 | 0.511 |
| Qwen3.8-27B 🧠 | 0.443 | 0.808 | 0.220 | 16.49 (+0.07) | 6.07 (+0.01) | 2.16 (-0.00) | 0.532 | 0.495 | 0.506 |
| DeepSeek-V4.1-Flash 🧠 | 0.438 | 0.821 | 0.190 | 15.85 (+0.06) | 6.17 (+0.00) | 2.16 (+0.05) | 0.578 | 0.432 | 0.490 |
| Qwen3.8-27B | 0.437 | 0.817 | 0.223 | 15.92 (+0.05) | 5.58 (+0.13) | 2.04 (+0.11) | 0.569 | 0.374 | 0.514 |
| InternVL3.5-14B | 0.434 | 0.754 | 0.186 | 17.84 (+0.01) | 7.81 (-0.02) | 2.43 (+0.04) | 0.592 | 0.412 | 0.507 |
| Qwen3-VL-30B-A3B | 0.430 | 0.791 | 0.181 | 17.00 (+0.00) | 6.68 (+0.10) | 2.19 (c) | 0.541 | 0.398 | 0.476 |
| Qwen3.5-122B-A10B 🧠 | 0.430 | 0.797 | 0.206 | 16.09 (+0.04) | 6.68 (-0.07) | 2.12 (+0.03) | 0.614 | 0.436 | 0.501 |
| InternVL3.5-241B-A28B | 0.429 | 0.856 | 0.209 | 16.49 (+0.03) | 5.92 (-0.08) | 2.07 (+0.08) | 0.564 | 0.420 | 0.506 |
| InternVL3.5-241B-A28B 🧠 | 0.429 | 0.861 | 0.206 | 16.22 (+0.01) | 6.42 (-0.04) | 2.13 (+0.06) | 0.571 | 0.427 | 0.506 |
| Qwen3.6-35B-A3B 🧠 | 0.428 | 0.774 | 0.245 | 17.36 (-0.03) | 7.26 (-0.03) | 2.09 (+0.00) | 0.555 | 0.440 | 0.517 |
| InternVL3-8B | 0.425 | 0.793 | 0.157 | 17.74 (+0.02) | 6.74 (-0.02) | 2.54 (+0.02) | 0.526 | 0.399 | 0.505 |
| Qwen3.5-9B 🧠 | 0.425 | 0.740 | 0.193 | 16.14 (+0.05) | 6.15 (+0.05) | 2.23 (+0.01) | 0.561 | 0.441 | 0.513 |
| InternVL3.5-14B 🧠 | 0.424 | 0.772 | 0.191 | 15.82 (+0.01) | 6.34 (-0.01) | 2.02 (+0.03) | 0.582 | 0.420 | 0.491 |
| InternVL3.5-30B-A3B | 0.421 | 0.784 | 0.169 | 17.62 (-0.04) | 6.75 (+0.00) | 2.43 (-0.02) | 0.580 | 0.461 | 0.472 |
| DeepSeek-V4.1-Flash | 0.418 | 0.798 | 0.217 | 16.07 (+0.00) | 6.51 (+0.03) | 2.07 (+0.06) | 0.568 | 0.378 | 0.465 |
| InternVL3.5-38B 🧠 | 0.418 | 0.814 | 0.194 | 16.87 (+0.05) | 6.12 (-0.00) | 2.19 (-0.01) | 0.575 | 0.370 | 0.512 |
| MiniCPM-V-4.7-35B-A3B | 0.416 | 0.781 | 0.211 | 15.67 (+0.11) | 5.20 (+0.15) | 2.15 (-0.01) | 0.548 | 0.455 | 0.502 |
| InternVL3-78B | 0.415 | 0.844 | 0.232 | 18.39 (+0.02) | 6.58 (+0.05) | 2.39 (-0.01) | 0.570 | 0.391 | 0.527 |
| InternVL3-38B | 0.413 | 0.800 | 0.218 | 18.23 (+0.06) | 6.47 (+0.07) | 2.22 (+0.07) | 0.526 | 0.398 | 0.515 |
| Qwen3.6-35B-A3B | 0.413 | 0.794 | 0.197 | 18.52 (+0.04) | 5.79 (+0.08) | 2.16 (+0.02) | 0.573 | 0.383 | 0.515 |
| InternVL3.5-38B | 0.411 | 0.776 | 0.189 | 16.52 (+0.05) | 5.66 (-0.06) | 2.26 (+0.01) | 0.552 | 0.426 | 0.490 |
| Qwen3.5-9B | 0.402 | 0.802 | 0.209 | 16.11 (+0.01) | 6.10 (+0.07) | 2.30 (+0.00) | 0.570 | 0.401 | 0.509 |
| MiniCPM-V-4.7-35B-A3B 🧠 | 0.399 | 0.776 | 0.225 | 15.71 (+0.09) | 5.86 (+0.05) | 2.13 (-0.06) | 0.557 | 0.392 | 0.507 |
| InternVL3.5-30B-A3B 🧠 | 0.389 | 0.795 | 0.174 | 15.95 (+0.03) | 5.87 (-0.04) | 2.12 (-0.01) | 0.631 | 0.430 | 0.494 |
| Qwen3-VL-8B | 0.387 | 0.802 | 0.177 | 18.46 (+0.09) | 6.85 (c) | 2.28 (-0.05) | 0.546 | 0.413 | 0.506 |
| Qwen3.5-2B | 0.385 | 0.713 | 0.091 | 15.71 (+0.02) | 6.43 (-0.02) | 3.89 (-0.04) | 0.439 | 0.214 | 0.261 |
| InternVL3-14B | 0.384 | 0.777 | 0.183 | 16.91 (+0.05) | 6.72 (+0.02) | 2.29 (-0.00) | 0.543 | 0.338 | 0.514 |
| LLaVA-OneVision-2-8B | 0.380 | 0.806 | 0.177 | 20.09 (+0.04) | 10.06 (+0.04) | 2.19 (c) | 0.542 | 0.387 | 0.478 |
| InternVL3.5-8B | 0.379 | 0.791 | 0.156 | 17.79 (+0.03) | 6.92 (+0.08) | 2.48 (+0.01) | 0.564 | 0.376 | 0.521 |
| Keye-VL-2.0-30B-A3B 🧠 | 0.375 | 0.808 | 0.208 | 16.08 (+0.03) | 5.87 (-0.03) | 2.18 (+0.01) | 0.539 | 0.443 | 0.489 |
| Qwen3-VL-2B | 0.374 | 0.725 | 0.153 | 20.00 (-0.03) | 6.73 (+0.02) | 2.36 (-0.03) | 0.533 | 0.390 | 0.525 |
| Molmo2-8B | 0.361 | 0.803 | 0.227 | 15.91 (c) | 6.86 (-0.02) | 2.10 (+0.03) | 0.501 | 0.379 | 0.514 |
| InternVL3.5-8B 🧠 | 0.352 | 0.791 | 0.188 | 16.28 (+0.00) | 6.96 (+0.00) | 2.24 (-0.03) | 0.582 | 0.402 | 0.521 |

</details>

## Benchmark Index on Hugging Face

The index is at **[huggingface.co/datasets/FacePhys/PsyPhys-Bench](https://huggingface.co/datasets/FacePhys/PsyPhys-Bench)**. It lists every test item and how to rebuild it; it
contains no video, frame or image.

| File | Content |
| --- | --- |
| `index/signal.jsonl` | signal tier: 120,430 items; `"lite": true` marks the 7,868 of the main evaluation |
| `index/state.jsonl` | state tier: 3,850 items (MMPD, UTA-RLDD, DROZY, DMD, DAiSEE; `"daisee_balanced": true` marks the 176 scored pairs) |
| `index/vv100.jsonl` | the VitalVideos items rebuilt from the 100-subject academic release (702 items) |
| `index/labels/<dataset>.jsonl` | labels of CREMA-D, RAVDESS, MPIIFaceGaze, RT-GENE and RT-BENE, whose licenses allow sharing them |
| `index/input_sha256.jsonl`, `index/label_sha256.json`, `index/known_frame_differences.json` | what `check` compares a rebuild with |

Each item gives its test set, task and subject, the source file (a path under the dataset's root, an archive member,
or a content key where the path would reveal the label or the participant), and, for videos, the frames sent and
the crop. The [dataset card](https://huggingface.co/datasets/FacePhys/PsyPhys-Bench) describes every field. All other labels are derived from your copies of the
datasets by `build`.

Download it once (about 215 MB) into `psyphys-index/`; every command below takes `--index psyphys-index/index`:

```bash
pip install -U huggingface_hub
hf download FacePhys/PsyPhys-Bench --repo-type dataset --local-dir psyphys-index
# older huggingface_hub: huggingface-cli download FacePhys/PsyPhys-Bench --repo-type dataset --local-dir psyphys-index
```

or from Python:

```python
from huggingface_hub import snapshot_download
snapshot_download("FacePhys/PsyPhys-Bench", repo_type="dataset", local_dir="psyphys-index")
```

The files are JSON Lines and can be read directly:

```python
import json
items = [json.loads(line) for line in open("psyphys-index/index/state.jsonl")]
print(len(items), items[0]["dataset"], items[0]["task"], items[0]["source"])
```

## Quick Start

No video, frame or image of any source dataset is redistributed. You request each dataset from its owners; this
repository rebuilds every model input and label from your copies, checks them against what the paper evaluated, runs
a model and scores it.

```bash
pip install -e .        # Python >= 3.10; pins opencv-python-headless==4.10.0.84 for exact pixels

# 1. the index (see above) and your dataset folders (docs/DATASETS.md, configs/roots.example.yaml)
hf download FacePhys/PsyPhys-Bench --repo-type dataset --local-dir psyphys-index

# 2. build the inputs and labels, then check them against the paper's
python -m psyphys_bench.build --index psyphys-index/index --roots roots.yaml --out psyphys-data
python -m psyphys_bench.check --index psyphys-index/index --data psyphys-data

# 3. run a model behind an OpenAI-compatible endpoint (vLLM, SGLang, a provider API) and score it
python -m psyphys_bench.eval.infer --model psyphys_bench/configs/models/qwen3.5-27b.yaml --endpoint http://HOST:PORT/v1 \
    --index psyphys-index/index --data psyphys-data --out runs/qwen3.5-27b
python -m psyphys_bench.eval.judge runs/qwen3.5-27b --endpoint http://JUDGE_HOST:PORT/v1   # optional
python -m psyphys_bench.eval.score runs/qwen3.5-27b --index psyphys-index/index --data psyphys-data
```

- `build` decodes the frames each item used, crops and resizes them as the evaluation did, and derives the labels:
  heart rate, respiration rate and SpO<sub>2</sub> from the contact sensors, the others from each dataset's own
  annotation files. Datasets without a root are skipped; `--subset full` builds the whole signal pool.
- `check` compares every frame (pixel hash) and every dataset's labels (checksum) with the paper's, and exits with
  status 1 if anything differs.
- `infer` sends the paper's main-setting requests (`psyphys_bench/configs/prompts/`), three phrasings for every state
  item, and resumes where it stopped. `judge` maps answers the strict parser rejects to an option or a number with a
  text-only model (the paper used gpt-oss-20b, greedy). `score` writes `scores.json` with every test set, the task
  means, the state categories and their subject-bootstrap intervals.
- `psyphys_bench/configs/models/` holds the configs of the paper's 44 runs: the sampling and thinking settings sent
  with every request, and how each open model was served (weights revision, vLLM flags). A new model needs one more
  file in the same format. With one of these configs, the requests are identical to the paper's, byte for byte.
- A partial build or an interrupted run can be scored: `score` lists what is missing per test set, warns, and leaves
  every task mean and state category that is incomplete empty, so it never reports a number on fewer items than the
  paper's.

## Use a Coding Agent

The repository ships two agent skills in `.agents/skills/` (read by Codex; `.claude/skills` links to the same folder
for Claude Code):

| Skill | What the agent does |
| --- | --- |
| `psyphys-reproduce` | installs the package, downloads the index, writes `roots.yaml` for the datasets you have, builds and checks the inputs and labels, serves one of the paper's 44 runs as the paper did, runs and scores it, and compares every test set with the paper's interval |
| `psyphys-eval-model` | writes a config for your model, smoke-tests it, runs the main evaluation, judges unparsed answers, scores it and prints its leaderboard row |

Start the agent in the repository root and ask, for example:

```text
Reproduce the paper's qwen3.5-27b run of PsyPhys-Bench. My datasets are under /data (see docs/DATASETS.md);
a vLLM server with 4 GPUs is available.

Evaluate my model on PsyPhys-Bench. It is served by vLLM at http://localhost:8000/v1 as MyOrg/My-Model.
```

In Codex the skills can also be called by name (`$psyphys-reproduce`, `$psyphys-eval-model`). The agent asks where
your datasets are; it does not download them, since each needs its owner's agreement. `AGENTS.md` lists the rules it
follows. On Windows without symlink support, copy `.agents/skills/` to `.claude/skills/`.

`python -m psyphys_bench.eval.compare RUN_DIR [--paper RUN]` is the command both skills end with: it prints a run
as a leaderboard row and, with `--paper`, checks every test set against that paper run's 95% interval
(`psyphys_bench/configs/paper_scores.json`).

## Repository Structure

```
psyphys_bench/
  build/      ground-truth readers, label rules, frame and image rebuilding, annotation parsers
  check.py    frame and label verification against the published hashes
  eval/       requests (prompts, client), inference, judge, scoring, the paper's summary, comparison with the paper
  configs/    prompts, constant-predictor medians, the paper's 44 run configs (models/) and their scores, a chat template
.agents/skills/   agent skills (Codex; .claude/skills links here for Claude Code); AGENTS.md: rules for agents
docs/DATASETS.md   where to get each dataset and the folder layout the builder expects
configs/roots.example.yaml
```

## Reproducibility

The release code was checked against the paper's pipeline. Rebuilt from the source datasets, all **11,718** items of
the main evaluation have the same labels as the paper and the same frames, pixel for pixel; 14 of 822,180 video
frames differ by one gray level at one pixel (`index/known_frame_differences.json`, accepted by `check`). The
requests rendered from a rebuild have the same fingerprints as the paper's runs, and the scorer reproduces the paper's
numbers, intervals included. Known limits of a rebuild from public copies (the VitalVideos academic subset, the
UTA-RLDD mirror, Gaze360 preprocessing) are in `docs/DATASETS.md`.

## License

The code is under the Apache License 2.0. The index and the labels shipped for CREMA-D, RAVDESS, MPIIFaceGaze, RT-GENE and
RT-BENE follow the terms in the Hugging Face dataset card. Every source dataset stays under its own license; use them
only as their owners permit. PsyPhys-Bench is for non-commercial research and must not be used to identify people or
to build surveillance systems.

## Citation

```bibtex
@misc{psyphysbench2026,
  title  = {{PsyPhys-Bench}: Can Vision-Language Models Perceive Psychological and Physiological States from Faces?},
  author = {Li, Yifei and Yan, Juncheng and Zheng, Naichuan and Tang, Jack and Wang, Peiyu and
            Zhang, Mingyu and Zhang, Yiru and Wang, Yuntao and Shi, Yuanchun},
  year   = {2026},
  note   = {FacePhys technical report},
  url    = {https://facephys.github.io/PsyPhys-Bench/}
}
```
