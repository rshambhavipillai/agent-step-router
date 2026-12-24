# agent-step-router

An open-source router that picks the cheapest model tier able to handle each step
of an LLM agent's task, and avoids model switches that cost more than they save.
This is a portfolio project: clear code, honest results, a live demo.

## Working rules

- Work on one week of the plan at a time. Do not start the next until I say so.
- Propose a plan before creating or restructuring several files.
- Explain design choices briefly. I must be able to explain this code in interviews.
- Prefer simple code over clever code. Type hints on public functions.
- Write tests with each feature. Run `pytest` and `ruff check .` before saying it is done.
- Never invent, hard-code or estimate results. Every number in the README must come
  from a script in `scripts/` writing to `results/`.
- If the router loses to a baseline, report it. Do not tune on the test set.
- No paid API calls. Never commit secrets, `.env`, datasets or model weights.
- Ask before adding a dependency, and before any `git push`.

## Stack

Python 3.11, pandas, scikit-learn, LightGBM, matplotlib, pytest, ruff, GitHub Actions.
Demo: Streamlit or Gradio. Weeks 1-3 must run on a laptop CPU.

## Layout

    src/router/   features.py  models.py  policies.py  cost.py
    src/eval/     data.py  baselines.py  metrics.py  bootstrap.py
    scripts/      run_static.py  run_live.py
    demo/app.py   tests/   results/   README.md

## Data

TwinRouterBench (Apache-2.0) is cloned next to this repo, at `../TwinRouterBench`.
Read-only. Use `data/static/question_bank.jsonl`. Make the path configurable.

- 970 rows, one per agent step; 520 trajectories.
- Trajectory key: (`benchmark`, `instance_id`). Order: `step_index`.
- Router input: `messages`, and `functions` where present (BFCL only).
- Label: `target_tier` / `target_tier_id`: low=0, mid=1, mid_high=2, high=3.
- Label counts: low 689, mid 62, mid_high 49, high 170.

Steps per workload: swebench 336, bfcl 248, mtrag 193, qmsum 145, pinchbench 48.

### Traps

1. **Workload shortcut.** 168 of the 170 `high` labels are in swebench, and the other
   workloads are almost all `low`. A model can score well by only detecting the workload.
   Always include a "workload-only" baseline, and always report swebench separately.
2. **Leakage.** Never use `benchmark`, `scenario`, `total_steps`, `notes`, `id` or any
   other metadata as a feature. `total_steps` is unknown at routing time.
3. **Splitting.** Split by trajectory, stratified by workload. Never by row. swebench has
   only 40 trajectories, so use repeated grouped cross-validation.
4. **Accuracy misleads.** Always choosing `low` is 71% accurate. Report trajectory pass
   rate and cost. A step passes if predicted tier id >= label; a trajectory passes only
   if every step passes.
5. **Penalty direction.** Higher id = stronger model here. Under-provisioning is
   `pred < label` and must be penalised more. The AgentRouter paper numbers tiers the
   other way round. Unit-test this.

## Cost model

Per tier: input, cache_read, cache_write and output prices in USD per 1M tokens.
Read the benchmark's own rates from `../TwinRouterBench/main/pricing.py`, and its cache
rules from its grader, rather than typing them from memory.

- Same tier, same prefix, cache not expired: the prefix is billed as cache_read and only
  the new tokens as cache_write.
- First step, tier switch, changed prefix or expired cache: the whole prompt is billed as
  cache_write. The grader's logic is in `../TwinRouterBench/main/eval/section11.py`.
- The dataset has no output token counts. Reuse the grader's estimate and say so.
- Report every policy twice: cache-ignored and cache-aware.

Regression test, using high = 0.50 read / 6.25 write / 25 output and
low = 0.26 write / 0.50 output, a 20,000-token prefix and 500 output tokens per step:
two steps on warm high = $0.0450; low then back to high = $0.1430 (rounded).

## Plan

**Week 1: data and baselines.** Loader with validation, grouped splits, cost model,
metrics. Baselines: always-high, always-low, best single tier, random, workload-only,
oracle. Done when `python scripts/run_static.py` prints and saves the baseline table.

**Week 2: router.** Five features computed from `messages`/`functions` only: task type
(rules), reasoning depth, tool-call count, output format, context size. Logistic
regression, then LightGBM. Shuffled control: the router's own choices shuffled across
steps. 95% bootstrap intervals resampled by trajectory. Done when the README table is
generated from `results/`.

**Week 3: switching-aware policy.** Switch only when the expected saving over the next h
steps exceeds the cost of reloading the context both ways. Sweep context length and h.
Done when one chart shows where routing stops paying off.

**Week 4: real agent runs.** On Kaggle, not this laptop. Three open 4-bit models (about
3B, 8B, 14B). Prove one multi-step tool-calling task works first. Then 30 tasks x 4
policies: always-largest, router, switching-aware, shuffled. Save after every task and
resume cleanly. Report "estimated cost" from token counts.

**Week 5: publish.** Demo that replays saved runs with no API key. README: problem, main
chart, results table, quick start, limitations. Tag v1.0.

## References

- AgentRouter: https://arxiv.org/abs/2609.22951
- TwinRouterBench: https://arxiv.org/abs/2605.18859
- TurnCost (cache-aware cost): https://arxiv.org/abs/2610.15093
- RouteMatrix (shuffled control): https://arxiv.org/abs/2612.09311
