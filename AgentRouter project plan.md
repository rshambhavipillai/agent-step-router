# AgentRouter project plan

Dec 24, 2026 · @Shambhavi

Build an open-source router that picks the cheapest AI model able to handle each step of an agent’s task, and that knows when switching models costs more than it saves. Five weeks, €0, ending with a public repo, a live demo and measured results.

## What you will ship

1. **A Python package** that takes an agent step and returns the model tier to use
2. **A benchmark report** comparing the router with simple baselines on public data
3. **A live demo** showing the tier chosen for each step, and the cost with and without cache effects
4. **A short article** explaining the main finding

**What makes it different:** [AgentRouter](https://arxiv.org/pdf/2609.22951) reports large savings from routing each step, but [TurnCost](https://arxiv.org/pdf/2610.15093) argues its cost accounting ignores prompt caching. Your router counts that cost.

## Week 1 (28 Dec – 3 Jan): Data and baselines

- [ ] Create a public GitHub repo with Python, pytest and GitHub Actions
- [ ] Clone [TwinRouterBench](https://github.com/CommonstackAI/TwinRouterBench) and run `pip install -e ./TwinRouterBench`
- [ ] Load its 970 labelled steps from `data/static/question_bank.jsonl`
- [ ] Split by whole trajectory, never by step, to avoid leaking test data
- [ ] Write the cost function: input, cache read, cache write and output prices per tier
- [ ] Add baselines: always-high, always-low, best single tier, random, oracle

**Done when** one command prints the baseline table.

```
agent-step-router/
  src/router/    features.py  models.py  policies.py  cost.py
  src/eval/      baselines.py  metrics.py  bootstrap.py
  scripts/       run_static.py  run_live.py
  demo/app.py    tests/    results/    README.md
```

## Week 2 (4 – 10 Jan): Router

- [ ] Extract five features: task type, reasoning depth, tool-call count, output format, context use
- [ ] Train logistic regression, then LightGBM; keep the simpler one if results are close
- [ ] Penalise choosing too weak a model more than too strong a one, and unit-test the direction
- [ ] Compare with the router’s own choices shuffled across steps, to prove it reads each step
- [ ] Report 95% bootstrap intervals, resampled by trajectory

**Avoid the easy shortcut.** In this dataset, 168 of the 170 “high” labels come from coding tasks, and other tasks are almost all “low”. Add a baseline that only looks at the task source, and always report coding tasks separately.

**Done when** the results table is in the README. This is version 1, already worth showing.

## Week 3 (11 – 17 Jan): Switching-aware router

- [ ] Calculate every policy’s cost twice: ignoring the cache, then counting it
- [ ] Switch models only when the saving over the coming steps exceeds the cost of reloading the context, both ways
- [ ] Vary context length and steps remaining, and chart where routing stops paying off

This example shows why it matters. It uses the [benchmark’s prices](https://arxiv.org/html/2605.18859v1), a 20,000-token context and 500 output tokens per step, and assumes a switch loses the cache:

| Two-step choice | Cost |
| --- | --- |
| Stay on the strongest tier | $0.045 |
| Drop to the cheapest for one step, then return | $0.143 |

**Done when** you have one chart that explains the whole project.

## Week 4 (18 – 24 Jan): Real agent runs

- [ ] Verify a Kaggle account and check the current free GPU quota
- [ ] Load three open models of about 3B, 8B and 14B parameters, compressed to 4-bit
- [ ] Run one multi-step tool-calling task first, to confirm it works without Docker
- [ ] Adjust the router’s thresholds on 20 separate tasks
- [ ] Run 30 tasks with four policies: always-largest, router, switching-aware router, shuffled router
- [ ] Save tokens, time and outcome after every task
- [ ] Multiply tokens by published prices and label the result “estimated cost”

**Done when** you have task success and estimated cost for all four policies. If Kaggle causes trouble, cut to 15 tasks.

## Week 5 (25 – 31 Jan): Publish

- [ ] Build a small Streamlit or Gradio demo that replays saved runs, so it needs no paid API
- [ ] Host the demo on a free service
- [ ] Write the README: problem, main chart, results table, quick start, limitations
- [ ] Tag version 1.0 and pin the repo on your GitHub profile
- [ ] Publish the article and share it on LinkedIn with the main chart and demo link

**Done when** a stranger can understand the result in one minute and run it from the README.

## Rules that make it credible

- Always show quality and cost together.
- Publish the numbers you measure, even if the router loses to a baseline. [RouteMatrix](https://arxiv.org/pdf/2612.09311) found that almost none of 28 routers beat their shuffled copies.
- State the limits: a small dataset, small open models and estimated costs.
- If time runs short, drop week 4 before week 5. An unpublished project has no impact.
