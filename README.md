# No Harness Fits All

Code, task generator, configurations and every run transcript for the paper

**No Harness Fits All: Budgeted LLM Agents, Team Structure, and Model-Matched Scaffolding**
Jigyansha Jeevan Rout and Amlan Anurag (XformAI)

The paper is in [`paper/main.pdf`](paper/main.pdf). It asks three questions about LLM agents, each at a fixed
dollar budget per task, on generated document-analysis tasks whose correct answer needs corrections,
handovers, relocations and a currency policy applied (so a shortcut answer is always wrong):

1. Is a single agent or a lead agent with helpers more accurate, and which models should fill each role?
2. How much do common harness settings (search, reading granularity, context clearing, budget visibility,
   parallel tool calls, effort, self-check prompts) change accuracy and cost?
3. Does a harness built from the failures observed in 1 and 2 help on held-out tasks, and for which models?

## Main results

| Finding | Numbers |
|---|---|
| A strong lead with cheap helpers is the most accurate setup at equal budget | Opus lead + Haiku helpers 82%; Opus in every role 28% |
| Most harness settings are neutral; two hurt | context clearing 96% → 62% (Sonnet); one tool call per turn 96% → 50% (Sonnet) |
| The failure-driven harness lifts the cheap model and lowers the strong ones | Haiku 65% → 85% (p = 0.013); Sonnet 90% → 75%; Opus 75% → 62% |
| One budget message ("about N more steps") makes strong models stop reading | Sonnet opens 21 documents per task with it, 44 without |

1,530 graded runs on Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5, $385 in total.

## Setup

Python 3.12. No API key is needed to check the tests, re-run the analysis or rebuild the figures.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m tests.test_offline      # task generator and agent loop, no API calls
python -m tests.test_harness      # all harness settings, no API calls
```

## Reproduce the paper's numbers and figures from the saved runs (free)

```bash
python analyze.py results/exp1_multiagent_v2   # Experiment 1: summary.csv and figures
python analyze_exp2.py                         # Experiment 2: results/exp2_harness/analysis_exp2.txt
python analyze_exp3.py                         # Experiment 3: results/exp3_failure_driven_harness/analysis_exp3.txt
python analyze_exp3b.py                        # Experiment 3b: results/exp3b_no_pacing/analysis_exp3b.txt
python make_figures.py && python make_figures_exp2.py && python make_figures_exp3.py
python make_figures_paper.py && python make_teaser.py
```

These rebuild the analysis files byte for byte from `results/*/runs.jsonl`; all runs are re-graded from the
stored answers.

## Run new experiments (costs money)

Set `ANTHROPIC_API_KEY`, then always start with a dry run, which prints the plan and the worst-case cost.
`--max-spend` is a hard cap for the whole invocation, and `run.py` resumes where it stopped.

```bash
python check_api.py                                                              # < $0.01
python run.py --config experiments/exp3_failure_driven_harness.json --dry-run
python run.py --config experiments/exp3_failure_driven_harness.json --pilot --max-spend 5
python run.py --config experiments/exp3_failure_driven_harness.json --max-spend 90
```

`--only cond1,cond2` limits a run to some conditions. Results go to `results/<name>` (the config's `name`
field), and runs already there are skipped, so the shipped results count as done: to repeat an experiment
from scratch, change `name` in a copy of its config.

| Config | Experiment | Runs | Cost in the paper |
|---|---|---|---|
| `experiments/exp1_multiagent_v2.json` | 1. Single agents vs. teams, 4 budgets | 576 | $156.39 |
| `experiments/exp2_harness.json` | 2. One harness setting at a time | 528 | $96.48 |
| `experiments/exp3_failure_driven_harness.json` | 3. Failure-driven harness, held-out seeds 1000–1011 | 336 | $75.32 |
| `experiments/exp3b_no_pacing.json` | 3b. Same without the pacing message | 91 of 96 | $29.51 |
| `experiments/exp1_multiagent.json` | Early pilot on the first task version | – | (in pilots, $27.34) |

Prices are in `mas/pricing.py` (list prices when the experiments ran, November–December 2026).

## Repository layout

| Path | Contents |
|---|---|
| `mas/tasks_v2.py` | Task generator used in the paper (hard-large: 267 documents, about 46K tokens; hard-xl: 396 documents, about 71K tokens). `mas/tasks.py` is the first version, used only in early pilots. |
| `mas/agent.py` | Agent loop, tools, team delegation, dollar-budget enforcement and all harness options |
| `mas/pricing.py` | Per-model prices and cost accounting |
| `run.py` | Experiment runner (resumable, hard spend cap) |
| `experiments/` | One JSON config per experiment |
| `results/<experiment>/runs.jsonl` | One line per run: answer, correctness, cost split, tokens, delegations, per-call log |
| `results/<experiment>/transcripts/` | Full API responses for every run (gzipped JSON) |
| `results/*_pilot/`, `results/*_log.txt` | Pilot runs and console logs, kept for completeness |
| `paper/` | LaTeX source, bibliography, figures and the compiled PDF |

The Experiment 3 pilot folder also keeps the run made before a wording fix to the submit check
(`runs_before_submitcheck_fix.jsonl`); the paper describes that fix.

## Citation

```bibtex
@misc{rout2026noharness,
  title  = {No Harness Fits All: Budgeted {LLM} Agents, Team Structure, and Model-Matched Scaffolding},
  author = {Rout, Jigyansha Jeevan and Anurag, Amlan},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

MIT, see [`LICENSE`](LICENSE). The page for the paper is at
https://xformai.github.io/no-harness-fits-all/.

## Acknowledgments

We thank Anthropic for their generous support under the Claude startup plan.
