---
name: psyphys-reproduce
description: Set up PsyPhys-Bench from scratch and reproduce the paper - install, download the index, rebuild the model inputs and labels from the user's copies of the source datasets, check the rebuild against the paper, serve one of the paper's 44 runs, run it, score it and compare every test set with the paper's interval. Use when the user asks to install, build, check, reproduce or verify PsyPhys-Bench results.
---

# Reproduce PsyPhys-Bench

Work from the repository root. Report progress in the user's language. The README is the reference for every
command; `docs/DATASETS.md` for the dataset layouts; `psyphys_bench/configs/models/README.md` for the run configs.

## Ground rules

- **The source datasets are the user's.** Each needs the owner's agreement; never request or download one on the
  user's behalf. Ask which datasets the user has and where, and build only those.
- **Never change prompts, frame building, scoring or the index** when the goal is to reproduce the paper. A changed
  request no longer matches the paper's fingerprint, and the comparison stops meaning anything.
- **Third-party services.** Some dataset agreements forbid sharing data with third parties, including cloud services
  (the VitalVideos academic agreement does). Before sending frames to a hosted API, confirm with the user that each
  dataset's terms allow it, or restrict the run with `--datasets`.
- Report what was run and its coverage (datasets, items, tiers). A partial build is never "the benchmark".

## 1. Install and get the index

```bash
python3 -m venv .venv && . .venv/bin/activate          # Python >= 3.10
pip install -e .                                       # pins numpy 1.26.4 and opencv-python-headless 4.10.0.84
pip install -U huggingface_hub
hf download FacePhys/PsyPhys-Bench --repo-type dataset --local-dir psyphys-index
```

Keep the pinned OpenCV: another build may decode some videos with small pixel differences, and `check` will
report them. The index is about 215 MB and holds no image.

## 2. Point to the datasets

Copy `configs/roots.example.yaml` to `roots.yaml` and keep one line per dataset the user has (dataset name ->
folder, laid out as in `docs/DATASETS.md`). Datasets left out are skipped and reported. Names must match the index
exactly (`UBFC-rPPG`, `ColumbiaGaze`, `ZJU-Eyeblink`, ...); `build` warns about a name it does not know and skips
that dataset.

## 3. Build and check

```bash
python -m psyphys_bench.build --index psyphys-index/index --roots roots.yaml --out psyphys-data --workers 8
python -m psyphys_bench.check --index psyphys-index/index --data psyphys-data
```

- Start with `--limit-per-group 2` to catch layout problems in minutes, then run without it. Reruns keep frames
  already built.
- The main evaluation (lite split of the signal tier plus the state tier, 11,718 items) takes about 40 GB.
  `--subset full` builds the whole signal pool of 120,430 items; only build it if the user asks.
- Read `psyphys-data/build_report.json`: per dataset and task, items built, skipped (no root) and failed, with the
  error of each failure. Fix the cause (usually the folder layout) before going on.
- `check` exits with status 1 if any built frame differs from the paper's pixels or any complete label set differs
  from its checksum. Lines saying `partial, not compared` mean only part of a test set was built, which is expected
  with `--limit-per-group` or missing datasets. 14 frames with a known one-gray-level difference are accepted.
- Known limits (VitalVideos `vv100` subset, UTA-RLDD mirror, Gaze360 preprocessing) are listed at the end of
  `docs/DATASETS.md`. VitalVideos copies from the current academic release are the `vv100` subset: build them with
  `--tier vv100` and run them with `--tier vv100`.

## 4. Serve the model of a paper run

Pick a config from `psyphys_bench/configs/models/` (44 runs; `-think` = thinking on). Its `serving` block records
how the paper served the open model: weights `repo` at `revision`, engine and version, GPUs per copy (`tp`),
`max_model_len` and extra `args`. Every vLLM server also used:

```bash
vllm serve <local copy of repo@revision> --served-model-name <served_model> --port 8000 \
    --tensor-parallel-size <tp> --dtype bfloat16 --max-model-len <max_model_len> --max-num-seqs 32 \
    --gpu-memory-utilization 0.85 --enforce-eager --limit-mm-per-prompt '{"image": 64}' <args>
```

- `preprocessor` (Molmo2): write those values over the model's `preprocessor_config.json` in a copy of the weights
  folder.
- InternVL3 configs pass `--chat-template psyphys_bench/configs/chat_templates/internvl3.jinja`.
- With more GPUs than `tp`, add data parallelism (`--data-parallel-size`) rather than raising `tp`.
- Check the server: `curl http://HOST:8000/v1/models` must list `served_model`.
- Proprietary runs (`api_key_env` set) need the user's key for that provider, exported in that variable, and the
  provider's OpenAI-compatible base URL as `--endpoint`.

## 5. Run, judge, score, compare

```bash
python -m psyphys_bench.eval.infer --model psyphys_bench/configs/models/qwen3.5-27b.yaml \
    --endpoint http://HOST:8000/v1 --index psyphys-index/index --data psyphys-data --out runs/qwen3.5-27b
python -m psyphys_bench.eval.judge runs/qwen3.5-27b --report
python -m psyphys_bench.eval.score runs/qwen3.5-27b --index psyphys-index/index --data psyphys-data
python -m psyphys_bench.eval.compare runs/qwen3.5-27b --paper qwen3.5-27b
```

- `infer --dry-run` first: it prints the number of requests without sending any. The main evaluation is 19,418
  requests (7,868 signal, 11,550 state: three phrasings per state item). For scale: Qwen3.5-27B served as two copies
  on four H20 GPUs took about 2.5 hours.
- `infer` resumes where it stopped. If it reports that finished requests changed, the config, prompts or frames
  differ from that run's: start a new `--out` instead of mixing them.
- Records in `<out>/<tier>/predictions.jsonl` have `status` ok | truncated | empty | request_error. Rerunning
  `infer` retries request errors. Many `truncated` answers mean `max_tokens` (or the server's context) is too small
  for the model's output.
- `judge --report` counts answers the strict parser rejected. If it is not zero, serve `openai/gpt-oss-20b` (text
  only, see `configs/models/judge-gpt-oss-20b.yaml`) and run `judge` with `--endpoint`; the paper used it with greedy
  decoding. Without judging, those answers count as wrong (classes) or as the constant predictor (rates).
- `score` warns about every test set with items not built or predictions missing and leaves the task means and state
  categories that depend on them empty.
- `compare --paper` prints the run as a leaderboard row, then every test set, state dataset and state category
  against the paper's value and 95% interval, and exits with status 1 on any value outside its interval or any
  different above-chance decision.

## 6. Judge the result

Most open models sample (temperature > 0), so answers differ from run to run and exact equality is not expected. A
reproduction matches when every value falls inside the paper's interval and every above-chance decision agrees.
With a partial build, compare only the test sets that were complete. If a value falls outside: rerun `check`, make
sure the config and server flags are the paper's (`serving`), and repeat the run once to see the run-to-run spread
before calling it a mismatch.

Report: the config, the server (engine, version, flags, GPUs), which datasets and tiers were built, `check` result,
request statuses, `compare` output, and anything that differed from the paper's setup.
