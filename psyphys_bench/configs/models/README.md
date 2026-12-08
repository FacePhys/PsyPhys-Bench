# Model configs

One file per run of the paper (44 runs of 30 VLMs; `-think` = thinking on), plus the text-only judge. The paper's
45th run, Skywork-R1V2-38B (thinking always on), was served with transformers and has no config here.

| Field | Use |
|---|---|
| `served_model` | the model id the server reports at `GET /v1/models` |
| `endpoints` | OpenAI-compatible base URLs; `infer --endpoint` replaces them |
| `api_key_env` | environment variable holding the API key (proprietary models) |
| `system_prompt: in_user` | the system text goes into the first user message (chat templates without a system role) |
| `system_prefix` | text put before the system prompt (InternVL3.5 thinking runs: the model card's thinking prompt) |
| `max_images`, `concurrency_per_endpoint`, `timeout_s`, `retries` | client settings |
| `generation` | sent with every request as given: sampling, `max_tokens`, the thinking switch |
| `generation_by_tier` | values that replace `generation` on one tier (six runs used a larger `max_tokens` on the signal tier) |
| `serving` | how the paper served the open model; not read by the code |

`serving` records the weights (`repo` at `revision`), the engine and version, the GPUs per copy (`tp`), the context
length and the model's extra flags. Every vLLM server also ran with `--dtype bfloat16 --gpu-memory-utilization 0.85
--enforce-eager --max-num-seqs 32 --limit-mm-per-prompt '{"image": 64}'`. `preprocessor` values were written over the
model's `preprocessor_config.json` (Molmo2: `max_crops` 2, so 60 frames fit its context). The InternVL3 template in
`../chat_templates/` differs from the model's own only in reading a system message given as a list of parts.

The request fingerprint (`request_sha256` in the predictions) covers `served_model`, `generation` and the messages,
so a run with one of these configs can be compared with the paper's request by request. Most open models
sample (temperature > 0), so their answers vary from run to run.
