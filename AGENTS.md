# Notes for coding agents

PsyPhys-Bench rebuilds its test inputs and labels from the user's own copies of 21 public datasets, runs a VLM
through an OpenAI-compatible API and scores it by the paper's rules.

- Skills: `.agents/skills/psyphys-reproduce` (install, build, check, reproduce a paper run) and
  `.agents/skills/psyphys-eval-model` (evaluate a new model). `.claude/skills` points to the same folder.
- Commands are in the README; run them from the repository root.
- The source datasets need their owners' agreements. Never download one for the user; ask where their copies are.
- Do not change prompts (`psyphys_bench/configs/prompts/`), frame building or scoring when results are to be compared
  with the paper or the leaderboard. Labels must never enter a model request.
- Some dataset agreements forbid sending data to third-party or cloud services; ask before evaluating a hosted API.
