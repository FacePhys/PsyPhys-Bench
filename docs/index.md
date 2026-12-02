---
title: PsyPhys-Bench
---

# PsyPhys-Bench

**Can vision-language models perceive psychological and physiological states from faces?**

[Code](https://github.com/FacePhys/PsyPhys-Bench) · Index on Hugging Face: coming soon · [Source datasets](DATASETS.md) · Model: coming later

PsyPhys-Bench asks VLMs to read six signals from face and upper-body video (emotion, gaze, eye state, heart rate,
respiration rate and SpO2) and to recognize three states that depend on them (attention, drowsiness and recent
exercise). It has 10,110 test items from 21 public datasets. Physiological labels come from contact sensors, every
score is read against a constant predictor or chance, and the splits are audited for identity shortcuts.

## Findings

- Across 30 VLMs, facial cues are read well above chance and gaze only partly, while heart-rate, respiration and
  SpO2 estimates do not follow the sensors (r ≤ 0.17), whatever the model size or thinking mode.
- Driver attention is judged above chance in nearly every run; recent exercise, which shows in heart rate, in almost
  none. Given the measured heart rate as text, large VLMs do recognize it.
- The pulse and the breath are present in the frames but are lost in the visual encoder. Its early layers partly
  cancel the small color change of the pulse, and no component before the language model compares neighboring
  frames.

## Leaderboard

Lite split of the signal tier and the state tier, main setting. Rates: subject-macro MAE with the mean within-test-set
Pearson r in brackets (c: the same answer for every item). States: balanced accuracy; Attention is the mean of DMD
and identity-balanced DAiSEE, Drowsiness the mean of UTA-RLDD and DROZY. † proprietary, through the provider's API.
Intervals and per-dataset results are in the paper's supplement.

| Model | Emotion UAR | Eye BA | Gaze recall | HR MAE (r) | RR MAE (r) | SpO2 MAE (r) | Attention | Drowsiness | Recent exercise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemini-4-Argon † | 0.532 | 0.896 | 0.401 | 17.06 (+0.17) | 5.58 (+0.12) | 2.21 (+0.05) | 0.613 | 0.450 | 0.392 |
| Gemini-3.8-Flash † | 0.518 | 0.882 | 0.321 | 14.97 (+0.17) | 5.67 (+0.17) | 2.12 (+0.14) | 0.530 | 0.387 | 0.453 |
| Kimi-K3.1-Pro † | 0.496 | 0.781 | 0.212 | 15.68 (+0.09) | 6.15 (+0.04) | 2.09 (+0.02) | 0.661 | 0.356 | 0.468 |
| Qwen3.8-Max † | 0.488 | 0.838 | 0.319 | 15.91 (+0.05) | 5.90 (+0.06) | 2.09 (+0.05) | 0.586 | 0.458 | 0.505 |
| Qwen3.5-397B-A17B (thinking) | 0.478 | 0.824 | 0.240 | 15.59 (+0.10) | 6.37 (+0.01) | 2.16 (+0.02) | 0.570 | 0.448 | 0.498 |
| Seed-2.1-Pro † | 0.469 | 0.741 | 0.186 | 16.81 (+0.04) | 5.67 (+0.10) | 2.18 (+0.06) | 0.612 | 0.420 | 0.517 |
| Qwen3.5-397B-A17B | 0.464 | 0.831 | 0.230 | 15.70 (+0.10) | 6.00 (+0.05) | 1.97 (+0.11) | 0.566 | 0.380 | 0.521 |
| Qwen3.5-27B | 0.453 | 0.810 | 0.233 | 16.45 (+0.08) | 6.64 (+0.10) | 2.18 (-0.02) | 0.551 | 0.402 | 0.514 |
| Qwen3.6-27B | 0.452 | 0.829 | 0.236 | 17.18 (+0.03) | 5.97 (+0.02) | 2.12 (+0.04) | 0.569 | 0.414 | 0.496 |
| Qwen3.5-27B (thinking) | 0.448 | 0.798 | 0.246 | 15.93 (+0.08) | 6.61 (-0.01) | 2.15 (-0.02) | 0.551 | 0.436 | 0.505 |
| Qwen3.5-122B-A10B | 0.447 | 0.827 | 0.214 | 16.29 (+0.07) | 6.76 (+0.03) | 2.10 (+0.05) | 0.580 | 0.435 | 0.515 |
| Qwen3.6-27B (thinking) | 0.447 | 0.812 | 0.221 | 16.82 (+0.03) | 6.66 (+0.01) | 2.09 (-0.03) | 0.576 | 0.435 | 0.511 |
| Qwen3.8-27B (thinking) | 0.443 | 0.808 | 0.220 | 16.49 (+0.07) | 6.07 (+0.01) | 2.16 (-0.00) | 0.532 | 0.495 | 0.506 |
| DeepSeek-V4.1-Flash (thinking) | 0.438 | 0.821 | 0.190 | 15.85 (+0.06) | 6.17 (+0.00) | 2.16 (+0.05) | 0.578 | 0.432 | 0.490 |
| Qwen3.8-27B | 0.437 | 0.817 | 0.223 | 15.92 (+0.05) | 5.58 (+0.13) | 2.04 (+0.11) | 0.569 | 0.374 | 0.514 |
| InternVL3.5-14B | 0.434 | 0.754 | 0.186 | 17.84 (+0.01) | 7.81 (-0.02) | 2.43 (+0.04) | 0.592 | 0.412 | 0.507 |
| Qwen3.5-122B-A10B (thinking) | 0.430 | 0.797 | 0.206 | 16.09 (+0.04) | 6.68 (-0.07) | 2.12 (+0.03) | 0.614 | 0.436 | 0.501 |
| Qwen3-VL-30B-A3B | 0.430 | 0.791 | 0.181 | 17.00 (+0.00) | 6.68 (+0.10) | 2.19 (c) | 0.541 | 0.398 | 0.476 |
| InternVL3.5-241B-A28B | 0.429 | 0.856 | 0.209 | 16.49 (+0.03) | 5.92 (-0.08) | 2.07 (+0.08) | 0.564 | 0.420 | 0.506 |
| InternVL3.5-241B-A28B (thinking) | 0.429 | 0.861 | 0.206 | 16.22 (+0.01) | 6.42 (-0.04) | 2.13 (+0.06) | 0.571 | 0.427 | 0.506 |
| Qwen3.6-35B-A3B (thinking) | 0.428 | 0.774 | 0.245 | 17.36 (-0.03) | 7.26 (-0.03) | 2.09 (+0.00) | 0.555 | 0.440 | 0.517 |
| InternVL3-8B | 0.425 | 0.793 | 0.157 | 17.74 (+0.02) | 6.74 (-0.02) | 2.54 (+0.02) | 0.526 | 0.399 | 0.505 |
| Qwen3.5-9B (thinking) | 0.425 | 0.740 | 0.193 | 16.14 (+0.05) | 6.15 (+0.05) | 2.23 (+0.01) | 0.561 | 0.441 | 0.513 |
| InternVL3.5-14B (thinking) | 0.424 | 0.772 | 0.191 | 15.82 (+0.01) | 6.34 (-0.01) | 2.02 (+0.03) | 0.582 | 0.420 | 0.491 |
| InternVL3.5-30B-A3B | 0.421 | 0.784 | 0.169 | 17.62 (-0.04) | 6.75 (+0.00) | 2.43 (-0.02) | 0.580 | 0.461 | 0.472 |
| InternVL3.5-38B (thinking) | 0.418 | 0.814 | 0.194 | 16.87 (+0.05) | 6.12 (-0.00) | 2.19 (-0.01) | 0.575 | 0.370 | 0.512 |
| DeepSeek-V4.1-Flash | 0.418 | 0.798 | 0.217 | 16.07 (+0.00) | 6.51 (+0.03) | 2.07 (+0.06) | 0.568 | 0.378 | 0.465 |
| MiniCPM-V-4.7-35B-A3B | 0.416 | 0.781 | 0.211 | 15.67 (+0.11) | 5.20 (+0.15) | 2.15 (-0.01) | 0.548 | 0.455 | 0.502 |
| InternVL3-78B | 0.415 | 0.844 | 0.232 | 18.39 (+0.02) | 6.58 (+0.05) | 2.39 (-0.01) | 0.570 | 0.391 | 0.527 |
| Qwen3.6-35B-A3B | 0.413 | 0.794 | 0.197 | 18.52 (+0.04) | 5.79 (+0.08) | 2.16 (+0.02) | 0.573 | 0.383 | 0.515 |
| InternVL3-38B | 0.413 | 0.800 | 0.218 | 18.23 (+0.06) | 6.47 (+0.07) | 2.22 (+0.07) | 0.526 | 0.398 | 0.515 |
| InternVL3.5-38B | 0.411 | 0.776 | 0.189 | 16.52 (+0.05) | 5.66 (-0.06) | 2.26 (+0.01) | 0.552 | 0.426 | 0.490 |
| Qwen3.5-9B | 0.402 | 0.802 | 0.209 | 16.11 (+0.01) | 6.10 (+0.07) | 2.30 (+0.00) | 0.570 | 0.401 | 0.509 |
| MiniCPM-V-4.7-35B-A3B (thinking) | 0.399 | 0.776 | 0.225 | 15.71 (+0.09) | 5.86 (+0.05) | 2.13 (-0.06) | 0.557 | 0.392 | 0.507 |
| InternVL3.5-30B-A3B (thinking) | 0.389 | 0.795 | 0.174 | 15.95 (+0.03) | 5.87 (-0.04) | 2.12 (-0.01) | 0.631 | 0.430 | 0.494 |
| Qwen3-VL-8B | 0.387 | 0.802 | 0.177 | 18.46 (+0.09) | 6.85 (c) | 2.28 (-0.05) | 0.546 | 0.413 | 0.506 |
| Qwen3.5-2B | 0.385 | 0.713 | 0.091 | 15.71 (+0.02) | 6.43 (-0.02) | 3.89 (-0.04) | 0.439 | 0.214 | 0.261 |
| InternVL3-14B | 0.384 | 0.777 | 0.183 | 16.91 (+0.05) | 6.72 (+0.02) | 2.29 (-0.00) | 0.543 | 0.338 | 0.514 |
| LLaVA-OneVision-2-8B | 0.380 | 0.806 | 0.177 | 20.09 (+0.04) | 10.06 (+0.04) | 2.19 (c) | 0.542 | 0.387 | 0.478 |
| InternVL3.5-8B | 0.379 | 0.791 | 0.156 | 17.79 (+0.03) | 6.92 (+0.08) | 2.48 (+0.01) | 0.564 | 0.376 | 0.521 |
| Keye-VL-2.0-30B-A3B | 0.375 | 0.808 | 0.208 | 16.08 (+0.03) | 5.87 (-0.03) | 2.18 (+0.01) | 0.539 | 0.443 | 0.489 |
| Qwen3-VL-2B | 0.374 | 0.725 | 0.153 | 20.00 (-0.03) | 6.73 (+0.02) | 2.36 (-0.03) | 0.533 | 0.390 | 0.525 |
| Molmo2-8B | 0.361 | 0.803 | 0.227 | 15.91 (c) | 6.86 (-0.02) | 2.10 (+0.03) | 0.501 | 0.379 | 0.514 |
| InternVL3.5-8B (thinking) | 0.352 | 0.791 | 0.188 | 16.28 (+0.00) | 6.96 (+0.00) | 2.24 (-0.03) | 0.582 | 0.402 | 0.521 |
| *Constant predictor / chance* | 0.138 | 0.500 | 0.125 | 16.23 | 5.70 | 1.93 | 0.500 | 0.333 | 0.500 |

## Use it

Get the datasets from their owners, download the index, then build, check, run and score with the code in the
repository (see its README):

```bash
python -m psyphys_bench.build --index psyphys-index/index --roots roots.yaml --out psyphys-data
python -m psyphys_bench.check --index psyphys-index/index --data psyphys-data
python -m psyphys_bench.eval.infer --model my_model.yaml --index psyphys-index/index --data psyphys-data --out runs/my_model
python -m psyphys_bench.eval.score runs/my_model --index psyphys-index/index --data psyphys-data
```

No video, frame or image of a source dataset is redistributed. The benchmark is for non-commercial research.
