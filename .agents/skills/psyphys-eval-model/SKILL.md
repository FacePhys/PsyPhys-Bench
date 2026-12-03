---
name: psyphys-eval-model
description: Evaluate a new vision-language model on PsyPhys-Bench through an OpenAI-compatible chat API (vLLM, SGLang, LMDeploy or a hosted API) - write its model config, smoke-test it, run the main evaluation, judge unparsed answers, score it and place it next to the paper's leaderboard. Use when the user asks to benchmark or evaluate their own or another model on PsyPhys-Bench.
---

# Evaluate a model on PsyPhys-Bench

Work from the repository root and report in the user's language. This skill assumes a built and checked data
folder; if there is none, follow the `psyphys-reproduce` skill (steps 1-3) first.

## Ground rules

- The benchmark is the paper's main setting: the prompts in `psyphys_bench/configs/prompts/`, the frames as built,
  three phrasings per state item. Do not edit them to help a model; a changed setting is a different benchmark and
  must be reported as such.
- Labels never enter a request (the prompt renderer has no access to them). Do not add any.
- Some dataset agreements forbid sharing data with third parties, including cloud services (the VitalVideos
  academic agreement does). Before evaluating a hosted API, confirm with the user that each dataset's terms allow
  sending its frames, or restrict the run with `--datasets`, and report the restriction.

## 1. Serve the model

Any server with an OpenAI-compatible `/v1/chat/completions` that accepts several images per message works. Needs:

- up to **64 images in one request** (state tier); in vLLM: `--limit-mm-per-prompt '{"image": 64}'`;
- a context long enough for them: the paper's servers used 32,768 tokens (more for thinking runs). If the server
  rejects long requests, lower the image resolution in the model's processor settings, not the number of frames,
  and report it;
- `GET /v1/models` must list the name you put in `served_model`.

## 2. Write the model config

Copy the closest config in `psyphys_bench/configs/models/` (field reference in its README) to a new file, e.g.
`my-configs/my-model.yaml`:

```yaml
name: my-model                          # label of the run
served_model: MyOrg/My-Model            # the id the server reports at GET /v1/models
endpoints: ['http://localhost:8000/v1'] # or pass --endpoint to infer
api_key_env: null                       # name of an environment variable with the key, for a hosted API
max_images: 64
concurrency_per_endpoint: 16
timeout_s: 1800
retries: 3
generation: {max_tokens: 1024, temperature: 0.7, top_p: 0.8}   # the model card's recommended sampling
# system_prompt: in_user                # only if the chat template rejects a system message
```

- **Generation**: use the model card's recommended settings, as the paper did for every model. Main setting = thinking
  off where the model can switch it off (for example `chat_template_kwargs: {enable_thinking: false}` on Qwen-style
  templates) with `max_tokens: 1024`; a thinking run needs a much larger `max_tokens` (the paper used 16k-32k) and
  should be reported as a separate row.
- Whatever goes into `generation` is sent with every request and enters the request fingerprint; keep the config
  file with the results.

## 3. Smoke test

```bash
python -m psyphys_bench.eval.infer --model my-configs/my-model.yaml --index psyphys-index/index --data psyphys-data \
    --out runs/my-model-smoke --limit-per-group 2
python -m psyphys_bench.eval.judge runs/my-model-smoke --report
```

Open `runs/my-model-smoke/*/predictions.jsonl` and check:

- `status` is `ok` for (almost) all records. `request_error`: read `error` (too many images, context too short,
  wrong `served_model`, missing key). `truncated`: raise `max_tokens`. `empty`: no answer text; with a thinking model whose
  answer stays inside an unclosed think block, the scorer reads it from `reasoning`, so keep the server's reasoning
  parser on.
- `answer` holds the JSON object the prompt asks for. `judge --report` counts answers the strict parser rejected;
  a large share means the model ignores the output format, which the judge can partly recover.

Delete the smoke run afterwards; do not mix it into the main run.

## 4. Main run, judge, score

```bash
python -m psyphys_bench.eval.infer --model my-configs/my-model.yaml --index psyphys-index/index --data psyphys-data \
    --out runs/my-model --dry-run                     # request count, nothing sent
python -m psyphys_bench.eval.infer --model my-configs/my-model.yaml --index psyphys-index/index --data psyphys-data \
    --out runs/my-model
python -m psyphys_bench.eval.judge runs/my-model --report
python -m psyphys_bench.eval.judge runs/my-model --endpoint http://JUDGE_HOST:PORT/v1   # only if the report is not 0
python -m psyphys_bench.eval.score runs/my-model --index psyphys-index/index --data psyphys-data
python -m psyphys_bench.eval.compare runs/my-model
```

- The main evaluation is 19,418 requests (7,868 signal, 11,550 state). `infer` resumes after an interruption; rerun
  the same command until no request is left and none failed.
- The judge is `openai/gpt-oss-20b`, text only, greedy (`configs/models/judge-gpt-oss-20b.yaml`). It sees the answer
  text and the offered options, never the frames, the question or the label.
- `score` writes `runs/my-model/scores.json` and warns about every incomplete test set; incomplete task means and
  state categories stay empty instead of being computed on fewer items.
- `compare` prints the run as a row in the README leaderboard's format, under the constant predictor / chance row.

## 5. Read and report the result

- Classes (emotion UAR, eye state and state balanced accuracy, gaze nine-region recall): compare with chance on the
  reference row. A state category counts as recognized only when the lower end of its interval is above chance
  (`above_chance` in `scores.json`).
- Rates (HR, RR, SpO2): subject-level MAE next to the constant predictor's (16.23 bpm, 5.70 brpm, 1.93 %), and the
  Pearson r with the contact sensor in brackets (`c`: the model gave one answer to every item, r undefined). An MAE
  near the constant with r near 0 means the model does not read the signal, whatever its MAE.
- Per test set: `scores.json` -> `signal` and `state.datasets`, with 95% intervals.
- `--tier vv100` evaluates the VitalVideos items rebuilt from the current academic release; report it separately.

Report: model and server (engine, version, flags, GPUs), the config, the datasets and tiers covered, request
statuses and judge counts, the leaderboard row, per-test-set results with intervals, and every deviation from the
main setting.
