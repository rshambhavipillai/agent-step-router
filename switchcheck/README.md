# switchcheck

**Which Claude model is good enough for your work, and when does switching pay off?**

| Command | Question it answers | Uses your Claude allowance |
|---|---|---|
| `switchcheck` | Did my model switches save or waste money? | No |
| `switchcheck compare` | Does a cheaper model pass my tests too? | **Yes** |
| `switchcheck suggest` | Which model should I use for this task? | No |

## Check past switches

A new model has not cached your conversation, so it must read all of it again. For a short
trip to a cheaper model, that can cost more than it saves. `switchcheck` reads the logs that
Claude Code keeps on your computer and checks each switch.

`switchcheck` has no dependencies and needs no API key. This check sends nothing: it reads model
names, token counts and times, and never shows your messages.

## Install

```bash
pip install "git+https://github.com/rshambhavipillai/agent-step-router#subdirectory=switchcheck"
```

## Use

```bash
switchcheck                 # your newest session
switchcheck --all           # every session that contains a switch
switchcheck path/to/session.jsonl
switchcheck --example       # try it without any logs
```

Example output (made-up session):

```
Example session with made-up token counts

Session example: 28 steps

Model       Steps  Cost
Opus 5.6    17     $1.19
Sonnet 5.6  9      $0.44
Haiku 5.5   2      $0.02

Switch  Models                          Steps  Re-read tokens  Result
1       Opus 5.6 -> Sonnet 5.6 -> back  9      44,388          wasted $0.16
2       Opus 5.6 -> Sonnet 5.6 -> back  14-21  35,542          wasted $0.02
3       Opus 5.6 -> Haiku 5.5 -> back   25-26  91,725          saved $0.04

Moving to a cheaper model wasted $0.14 in total (1 of 3 paid off).

Whole session on one model  Cost
What you used               $1.65
Only Opus 5.6               $1.51
Only Sonnet 5.6             $0.76
Only Haiku 5.5              $0.05

Estimates that assume every model uses the same number of tokens. Models from
Opus 4.7 on can count the same text as about 30% more tokens than older ones.
Prices checked 2026-12-25. Logs can miss some output tokens.
This checks cost only, not whether the answers were good enough.
```

## Compare models on a real task

```bash
switchcheck compare --example                                  # small practice task
switchcheck compare "Fix the date bug" --test "pytest -q"
switchcheck compare "Fix the date bug" --test "pytest -q" --models opus,sonnet,haiku --runs 3
```

First write a test that fails now and should pass when the task is done. Then `compare`:

1. copies your project to a temporary folder, without files that Git ignores, links, or files
   that usually hold secrets (such as `.env` or `*.pem`)
2. checks that the tests fail before the change, so passing means something
3. shows the plan and the highest expected cost, and asks before it starts
4. lets each model edit its own copy, without running commands, searching the web, or using
   your connected apps, plugins and personal instructions
5. puts the original test files and settings such as `pyproject.toml` back, runs your tests, and reports the cost per solved task

Your project is not changed. **Your tests do run code written by the models on your computer**,
with your user rights. Variables that look like secrets are not passed to the tests, but this is
not a sandbox. Use it only on projects and tasks you would give to Claude Code anyway.
It needs Claude Code 2.1.259 or later. Each attempt stops near `--max-cost` (default $0.50),
and one command makes 12 attempts at most.

## Get a suggestion

```bash
switchcheck suggest "Fix the date bug in the login page"
```

It guesses the type of task from your words and looks at your saved `compare` results for that
type. After 5 different tasks, it suggests the model with the lowest cost per solved task among
those that passed at least 80%. Until then it gives a general starting rule and says that it is
not tested. It also warns you when another model would have to read a long conversation again.

Results stay on your computer in `~/.switchcheck/results.jsonl`, including your task text.

## How it judges a switch

- "Whole session on one model" shows what the session would have cost without any switch.
- It compares the real cost with **staying on the previous model** for the same steps and tokens.
- Going to another model and back counts as one trip, including the cost of coming back.
- If the cache had expired anyway, or the conversation was shortened, the switch is not blamed.
- "Wasted" is used only for moves to a cheaper model. Moving to a stronger one shows "extra cost".

## Limits

- Results are estimates. Claude Code logs can record too few output tokens
  ([issue 27361](https://github.com/anthropics/claude-code/issues/27361)).
- The tool assumes every model uses the same number of tokens. Models from Opus 4.7 on can count
  the same text as about 30% more tokens, so comparing them with older models is rough.
- Checking past switches covers cost, not quality. Only `compare` checks the results, and only as
  well as your tests do.
- `compare` is harder than normal use, because the models cannot run your tests while working.
- Tests that need files ignored by Git, links or secrets will fail on the copy. Projects with Git
  submodules are not supported.
- `suggest` knows the type of a task, not how hard it is. It has not yet been tested against simply
  using one model for everything.
- Subagents are not included. Fast mode is priced as standard.
- Subscription plans are not billed per token. There, read the results as relative usage.

Prices are in `switchcheck/prices.json`, copied from the
[official price list](https://platform.claude.com/docs/en/about-claude/pricing). To change them,
edit a copy and use `switchcheck --prices my_prices.json`. A model without a price is shown as
"price unknown".
