# agent-step-router

**Can AI agents send easy steps to a cheaper model without failing the task?**

AI agents finish a job in many small steps, and using the biggest model for every step
is expensive. This project trains a router that picks a model for each step, compares it
with simple rules, and runs three real models to measure what switching costs.

**[Try the live demo](https://agent-step-router.streamlit.app/)** (no login or API key)

![Demo: guess which Claude model solves a task, then watch the replay](docs/demo.gif)

## What I found

- **Start small, move up when the tests fail.** On five coding tasks, Haiku solved 3 and Sonnet all 5. Trying Haiku first and Sonnet only after a failure also solves all of them, for 53% less than always using Sonnet. It is a small sample.
- **Being careful pays off.** My first router passed 89% of tasks. Sending doubtful steps to a stronger model raised that to 94%, while still saving 63% of the cost.
- **A simple rule is just as good.** One fixed model per task type passes 93% and saves 66%, because almost all hard steps in this benchmark are coding steps.
- **Switching models is slow.** The new model must read the whole conversation again: about 15x slower for the next step at 4,000 tokens.
- **Small models are weaker.** The 3B model chose exactly the expected action in 45% of steps, the 14B model in 56%.

Savings are estimates from benchmark prices, compared with always using the strongest
model.

## Try it on your own work

[`switchcheck`](switchcheck/) is a small command-line tool for Claude Code users. It
shows whether past model switches saved money, compares models on your own tasks
and tests, and suggests a model from those results.

## How it works

A LightGBM classifier reads five simple clues from the messages (length, tool calls,
task words, code, step number) and predicts the cheapest model tier that is strong
enough. The careful version moves up a tier when it is unsure. A switching-aware policy
avoids changes that cost more than they save.

![Cost vs Quality](results/main_chart.png)

## Results

All numbers come from scripts in `scripts/` writing to `results/`.

### Three Claude models on five harder coding tasks

Real improvements to `switchcheck`, one attempt per model and task. The models saw a full
description, but not the tests.

| Strategy | Tasks solved | Total cost | Cost per solved task | Total time |
|---|---|---|---|---|
| Always Opus 5.6 | 5 of 5 | $1.33 | $0.27 | 156 s |
| Always Sonnet 5.6 | 5 of 5 | $0.63 | $0.13 | 138 s |
| Always Haiku 5.5 | 3 of 5 | $0.06 | $0.02 | 169 s |
| Haiku first, then Sonnet | 5 of 5 | $0.30 | $0.06 | 228 s |

The last row is calculated from the same attempts: Sonnet is paid for only where the
tests failed for Haiku. That needs good tests, and a second try takes extra time.
Five tasks from one project and one attempt each are a small sample, so this shows the
idea and does not rank the models. Costs are Claude Code's own estimates.

### Making the router more careful

One step sent to a model that is too weak fails the whole task. The first router did this
often on coding tasks. The careful router picks the cheapest tier it is confident about,
so a doubtful step goes to a stronger model. The confidence level is chosen on training
tasks only.

| Policy | Tasks passed | Cost saved | Passed vs rule (points) | Saved vs rule (points) |
|---|---|---|---|---|
| Simple rule (told the task type) | 93.1% | 65.6% | — | — |
| First router | 88.8% | 68.8% | -4.3 [-6.2, -2.5] | +3.2 [+0.4, +5.6] |
| **Careful router** | 93.7% | 63.0% | +0.6 [-0.7, +2.0] | -2.6 [-5.8, +0.1] |
| Careful, shuffled control | 88.7% | 52.0% | -4.4 [-7.1, -1.8] | -13.7 [-20.5, -7.5] |
| Logistic router | 94.0% | 53.3% | +1.0 [+0.2, +1.9] | -12.3 [-16.9, -7.9] |
| Careful logistic router | 94.0% | 54.3% | +1.0 [+0.2, +1.9] | -11.3 [-15.9, -7.1] |

On coding tasks (SWE-bench) the pass rate rose from 39.0% to 82.5%.
Overall the careful LightGBM router and the rule are within the margin of error on both
measures. The rule is told the task type; the router only reads the messages.

5-fold cross-validation repeated with five random splits, so the first router's numbers
differ slightly from the single-split table below. Brackets are 95% intervals from
resampling whole tasks. Reproduce with `python scripts/run_confidence.py`.

### All policies, single split

5-fold trajectory-grouped CV (stratified by workload).
Mean ± std across folds.
Savings are % of always-high cost.

#### All workloads

| Policy | StepPass | TrajPass | Exact | Cost(aw) | Savings |
|--------|----------|----------|-------|----------|---------|
| always_high | 100.0 | 100.0 | 17.5±2.7 | $4.28 | 0.0% |
| always_low | 71.1±3.9 | 85.4±3.6 | 71.1±3.9 | $0.17 | 96.0% |
| best_single_tier | 100.0 | 100.0 | 17.5±2.7 | $4.28 | 0.0% |
| random | 84.0±2.6 | 91.0±2.0 | 25.0±2.3 | $1.92 | 55.2% |
| workload_only | 96.0±1.1 | 93.1±2.4 | 78.8±3.5 | $1.47 | 65.7% |
| oracle | 100.0 | 100.0 | 100.0 | $1.19 | 72.2% |
| logistic | 96.7±1.1 | 94.0±2.3 | 72.4±2.7 | $1.97 | 54.2% |
| logistic_shuffled | 83.2±2.4 | 87.5±3.0 | 48.9±3.2 | $2.45 | 42.9% |
| logistic_switch_h3 | 96.7±1.1 | 94.0±2.3 | 72.4±2.7 | $1.97 | 54.2% |
| logistic_switch_h5 | 96.7±1.1 | 94.0±2.3 | 72.4±2.7 | $1.97 | 54.2% |
| lgbm | 91.4±2.8 | 88.1±3.4 | 76.9±2.2 | $1.36 | 68.3% |
| lgbm_shuffled | 79.7±4.4 | 86.7±2.8 | 55.4±5.2 | $1.70 | 60.4% |
| lgbm_switch_h3 | 93.3±2.2 | 89.2±4.2 | 78.1±3.6 | $1.41 | 67.2% |
| lgbm_switch_h5 | 91.6±2.5 | 88.1±3.4 | 77.1±2.2 | $1.35 | 68.5% |

#### SWE-bench only

| Policy | StepPass | TrajPass | Exact | Cost(aw) | Savings |
|--------|----------|----------|-------|----------|---------|
| always_high | 100.0 | 100.0 | 49.7±3.6 | $1.37 | 0.0% |
| always_low | 28.3±3.4 | 0.0 | 28.3±3.4 | $0.07 | 94.8% |
| best_single_tier | 100.0 | 100.0 | 49.7±3.6 | $1.37 | 0.0% |
| random | 55.3±7.0 | 2.9±6.4 | 24.8±6.2 | $0.90 | 34.6% |
| workload_only | 100.0 | 100.0 | 49.7±3.6 | $1.37 | 0.0% |
| oracle | 100.0 | 100.0 | 100.0 | $1.06 | 23.2% |
| logistic | 99.7±0.6 | 97.5±5.6 | 49.9±3.8 | $1.36 | 0.4% |
| logistic_shuffled | 99.7±0.6 | 97.5±5.6 | 49.9±3.8 | $1.37 | 0.3% |
| logistic_switch_h3 | 99.7±0.6 | 97.5±5.6 | 49.9±3.8 | $1.36 | 0.4% |
| logistic_switch_h5 | 99.7±0.6 | 97.5±5.6 | 49.9±3.8 | $1.36 | 0.4% |
| lgbm | 89.7±5.8 | 38.0±13.7 | 53.1±3.9 | $1.19 | 13.2% |
| lgbm_shuffled | 84.0±4.4 | 21.2±16.2 | 43.7±1.4 | $1.36 | 0.7% |
| lgbm_switch_h3 | 92.4±4.7 | 54.1±16.9 | 52.9±5.7 | $1.22 | 10.6% |
| lgbm_switch_h5 | 90.0±6.0 | 40.8±12.7 | 53.4±3.8 | $1.17 | 14.3% |

### Switching cost

The switching-aware policy suppresses tier downgrades when the cache-reload
cost exceeds the expected saving over the next *h* steps. The chart below
(generated by `scripts/sweep_switching.py`) shows the break-even horizon
for each tier pair, with reference lines from actual consecutive non-high
run lengths in the dataset (median 1, p90 2, max 8 steps).

![Where routing stops paying off](results/switching_chart.png)

At small context lengths (< 3k tokens, the dataset median), switching pays
off after just 1–2 steps. At larger contexts (> 50k tokens), the break-even
horizon exceeds the longest actual run, so switching never saves money.

### Real model runs

Three 4-bit Qwen2.5-Instruct models answered the same 108 recorded
BFCL tool-calling steps on Kaggle (Tesla T4 x2). Each answer is compared with the
tool call the reference agent made. This measures agreement with one reference, not task
success: a different but valid call counts as wrong.

| Model | Same tool % | Same tool and arguments % | Gap to 14B (points) |
|-------|-------------|---------------------------|---------------------|
| 3B | 52.8 [42.1, 62.0] | 45.4 [34.0, 55.2] | -10.2 [-18.4, -2.9] |
| 7B | 66.7 [54.4, 76.5] | 52.8 [41.5, 64.0] | -2.8 [-12.4, +7.6] |
| 14B | 68.5 [60.0, 75.2] | 55.6 [45.5, 64.7] | — |

Brackets are 95% bootstrap intervals over scenarios. The router chose the `low` tier for
every one of these steps, so here it is identical to always using the smallest model.

**Time cost of a switch.** After a switch the new model must read the full context again.
Slowdown of the next step compared with a warm cache (200 new tokens):

| Context (tokens) | 3B | 7B | 14B |
|---|---|---|---|
| 1,000 | 4.7x | 4.8x | 4.7x |
| 2,000 | 8.3x | 8.6x | 8.4x |
| 4,000 | 14.7x | 15.6x | 15.3x |
| 8,000 | 25.4x | 28.3x | 27.0x |
| 16,000 | 44.3x | 50.3x | 47.3x |

![Extra seconds after a model switch](results/live/live_switch_latency.png)

Absolute times are slow because of the free GPUs; the ratios are the useful part.
10 steps over 16,000 tokens were skipped for all models.
Reproduce with `notebooks/kaggle_live_run.ipynb`, then `python scripts/analyze_live.py`.

## Quick start

```bash
git clone https://github.com/rshambhavipillai/agent-step-router
cd agent-step-router
git clone --depth 1 https://github.com/CommonstackAI/TwinRouterBench
pip install -e ./TwinRouterBench && pip install -e .
python scripts/run_confidence.py      # careful router vs simple rule
python scripts/run_static.py          # all policies, writes this README
python scripts/export_playground.py   # decisions for the demo
python scripts/analyze_race.py        # three Claude models on coding tasks
python scripts/generate_chart.py      # main chart
python scripts/run_live.py --dry-run   # live pipeline (mock tokens)
```

### Demo

Replay saved runs interactively with no API key:

```bash
pip install -e ".[demo]"
streamlit run demo/app.py
```

### Real model runs on Kaggle

Import `notebooks/kaggle_live_run.ipynb` into Kaggle, choose GPU T4 x2, turn
Internet on, then use Save Version > Save & Run All. It took several hours.

## Limitations

- 970 labelled steps from TwinRouterBench; swebench dominates the high tier.
- Static token counts approximated (chars // 4); output is a fixed 500.
- Mid and mid_high tiers share the same 7B model (3 models for 4 tiers).
- The router reads simple clues, not meaning, and only ties with a simple rule.
- Real runs cover only tool-calling steps and score agreement with a reference.
- Evaluated on one dataset; production routing needs domain calibration.

## References

- [AgentRouter](https://arxiv.org/abs/2609.22951)
- [TwinRouterBench](https://arxiv.org/abs/2605.18859)
- [TurnCost (cache-aware cost)](https://arxiv.org/abs/2610.15093)
- [RouteMatrix (shuffled control)](https://arxiv.org/abs/2612.09311)
