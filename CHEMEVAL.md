# The copied ChemEval code

`src/chemberta4/tasks/chemeval/scoring/` holds the task tables, answer
extractors, metrics and judge prompts of the official ChemEval evaluation
scripts ([USTC-StarTeam/ChemEval](https://github.com/USTC-StarTeam/ChemEval)).
They are ported so that a run here scores answers the way the reference does
and its numbers can be read against the paper (ICLR 2026). What changed is how
the model is called: every prompt goes to a `vllm serve` endpoint (a
`hosted_vllm/...` model id) or, for a closed-source model, to its hosted API
through litellm, and every answer is written to the resumable checkpoint the other tasks in this repo use.

**Source:** `https://github.com/Sauravroy34/Chemberta4_Chemeval`, branch `main`,
commit `791b925` ("Fixes for multigpu inference and chat template normalisation
for deepseek v4"), which is itself a port of the official scripts. Each module
there names the official file it came from in its header, and those headers are
kept.

## What the benchmark is

ChemEval has four levels, each with dimensions and task codes (the paper's
Table 1 for text, Table 9 for multimodal). A *task file* is the unit the
official scripts score: one file, with one metric. Several task files can share
a task code — `MolPC` is BBBP, ClinTox, HIV and SIDER — and the roll-up takes
the unweighted mean over a code's files, as the paper does.

| Level | Dimensions |
| --- | --- |
| Advanced Knowledge Question Answering | ObjQA, SubjQA |
| Literature Understanding | InfoE, InducGen, MNR |
| Molecular Understanding | MNGen, MNTrans, MPP, MolDesc |
| Scientific Knowledge Deduction | ReSyn, RCRec, ROP, RMA |

The dataset is read straight from the Hub (`Ooo1/ChemEval`), one split per
modality, and nothing is copied into the repo:

| Split | Columns | Rows |
| --- | --- | --- |
| `text` | `query`, `target`, `filename` | the text tasks, zero- and three-shot |
| `multimodal` | `query`, `target`, `file_path`, `img_name`, `image` | the image tasks, zero-shot |

`filename` / `file_path` is the name of the official task file, and it is what
decides which metric scores a row. A row whose name is in neither table is
skipped with a message, both when building requests and when scoring, so one
unknown file never fails a run.

## Layout

| Module | What it holds |
| --- | --- |
| `data.py` | the Hub dataset, and one `Request` per row in either modality |
| `images.py` | a dataset image as inline base64 content, split at `<ImageHere>` |
| `run.py` | `generate_one` (the generate half) and `evaluate_run` (the evaluate half) |
| `judge.py` | the LLM judge, with a JSONL reply cache |
| `scoring/names_text.py` | file name -> task code, task name, metrics, shot, level |
| `scoring/names_image.py` | the same for the multimodal split, plus the judge template per file |
| `scoring/parser_text.py` | the reference's `2_Extract.py` extractors |
| `scoring/parser_image.py` | the judge-reply parser and the multimodal extractors that differ |
| `scoring/route.py` | sends one task file's rows to its evaluator |
| `scoring/metrics/` | one module per evaluator folder of the reference repo |
| `scoring/aggregate.py` | the per-file record and the level/dimension roll-up |
| `scoring/judge_prompts.json` | the 27 judge prompt templates |

## Two entry points, one file between them

```sh
python scripts/evaluate.py --task chemeval --modality text \
    --model hosted_vllm/Qwen/Qwen3-8B --stage generate

python scripts/evaluate.py --task chemeval --modality text \
    --model hosted_vllm/Qwen/Qwen3-8B --stage evaluate
```

A closed-source model needs no server, only its provider's key:

```sh
export OPENAI_API_KEY=...        # ANTHROPIC_API_KEY for claude-* ids
python scripts/evaluate.py --task chemeval --modality text --model gpt-4o-2024-08-06
```

Any model id without the `hosted_vllm/` prefix goes to
`evaluation/backends/closed_source.py`, which calls litellm with the same
provider settings DeepRetro uses. A rate limit, timeout or server error is
retried with backoff; a request the provider will never accept (bad key,
unknown model, context too long, content policy) is not, and comes back as an
`api_error` that the next run retries. Missing API keys are reported before
the run starts. Hosted APIs rate-limit, so `--workers` defaults to 16 for a
closed-source model (64 for vLLM), and `--perf` is ignored: there is no
`/metrics` endpoint to scrape. OpenAI reasoning models (o-series, gpt-5) think
on every call and are sent no `temperature`; give them a larger
`--max-output-tokens`. An answer with no text that stopped at the token cap is
recorded as `truncated` even when the provider returns no reasoning trace.

`--stage all` (the default) does both in one command. Both stages take the same
`--model` and `--modality`, because those name the run directory
(`outputs/chemeval/<model>_<modality>[_think_<effort>]/`) and so decide which
run is being generated or scored.

`generate` writes **`results.jsonl`**: one JSON object per answered row, the
same field names in both modalities. It is this run's log, its checkpoint and
the only input `evaluate` has:

| Field | Meaning |
| --- | --- |
| `row`, `custom_id` | the dataset row, and a stable id (`text-r42`) |
| `modality`, `filename`, `img_name`, `shot`, `task_code` | what the row is, and what will score it |
| `query`, `target` | the prompt and the gold answer, copied from the dataset |
| `answer` | the raw model output. ChemEval's scorers call it `answer`, so it is stored under that name |
| `reasoning` | the reasoning trace, where the model produced one |
| `status`, `error` | `ok`, `truncated`, or `api_error` |
| `input_tokens`, `output_tokens`, `reasoning_tokens`, `reasoning_chars` | usage, as the server reported it |
| `run_id`, `model`, `thinking`, `thinking_effort`, `timestamp` | which run produced it |

`evaluate` reads that file, re-runs the copied extractors and metrics over it,
and writes the scores. It sends no generation request, so re-scoring a finished
run is free and a parser fix can be applied to answers that already exist.

## Logging, the same way as the other tasks

A ChemEval run writes what every task in this repo writes, in the same places
(see the README's "Read the results"):

| File | Contents |
| --- | --- |
| `results.jsonl` | every answer; the checkpoint a resume and scoring read |
| `tasks/<group>.jsonl` | the same records, one file per finished scoring group, written as its last answer lands |
| `predictions/<group>.csv` | per row: raw answer, what was extracted, the gold, the judge's reply and the row's scores |
| `per_file_scores.json` | one entry per task file: its metrics, primary score and notes |
| `summary.json` | the final scores, level -> dimension -> task code |
| `metrics.csv` | the same scores as a long table, for W&B and the Hub card |
| `run_config.json` | the run's hyperparameters |
| `judge_cache.jsonl` | the judge's replies, keyed by (judge model, prompt) |
| `perf.json` | server throughput and latency, with `--perf` |

A **group** is what the official scripts score in one go: one task file, in one
shot setting. Two files need more than their name, and both are handled by
`run.group_of`:

- the five Advanced-Knowledge text files hold their zero-shot and three-shot
  rows together, so the shot is part of the group (`简答任务.json [0shot]`);
- the multimodal polarity file holds a classification task and a regression
  task, told apart by the `PC_` / `PR_` prefix of `img_name`
  (`极性_20.json [PC_]`).

Resume, retries and group files work exactly as elsewhere: a row that failed at
the API is not written, so the next run retries it, and a group's
`tasks/<group>.jsonl` appears once every row in it has an answer.

## The judge

ChemEval needs a second model for two things:

- **LLM-rated tasks** (the reference's `Before_rating` folder): the judge rates
  the answer and that rating is the score.
- **Every multimodal row**: the official pipeline sends each raw answer through
  the judge first, which only *extracts* the answer; the rule-based extractor
  and the metric then run on what came back.

`--judge-model` names it. It defaults to the official judge,
`gpt-4o-2024-08-06`, called through the closed-source backend, so scoring needs
`OPENAI_API_KEY` (checked before the run starts, so `--stage all` does not
generate everything and then fail). Any other litellm id works, including a
`hosted_vllm/...` id served by vLLM. The judge samples greedily, never thinks,
is capped at 2048 output tokens and makes `--judge-workers` (default 16) calls
at once. The replies are cached in the run directory, keyed by judge model and
prompt, so re-scoring a run does not call or bill the judge again. With
`--judge-model none`:

- an LLM-rated task is reported as skipped, with a note, and its primary score
  is `null`;
- a multimodal code-scored task is scored by running its extractor on the raw
  answer, with a note saying the numbers are **not comparable with the paper**.

Keep the judge a different model from the one under test: a model that scores
its own answers inflates them. Evaluating `gpt-4o-2024-08-06` itself with the
default judge does exactly that.

## Deliberate differences from the official scripts

These come from the source port and are kept, because each one makes a number
mean what it says. They are listed in the module headers too.

1. **Rows the official scripts drop are kept as "no answer".** Several official
   extractors append a row only inside an `if`, so an unparsable answer
   disappears and the file's denominator shrinks. Here the row stays, which
   lowers the score of a model that answers in an unexpected format instead of
   hiding it. `Valid Output Ratio` reports how often that happened.
2. **`eval()` is not used.** The official extractors call `eval()` on model
   output. `scoring/parser_text._safe_eval` parses literals and plain
   arithmetic with `ast`, which gives the same result where the official code
   succeeded and raises where it would have raised, but never runs model text
   as code.
3. **Reasoning models are handled.** `<think>`/`<answer>` wrappers are stripped
   before extraction, and an answer that is only an unclosed reasoning block
   counts as no answer rather than as its reasoning.
4. **A judge call that fails is not cached** and is reported in the file's
   notes, instead of being scored as a refusal.

Known quirks of the official scripts that are *reproduced*, because the
published numbers depend on them, are documented where they live: the
classification scorer's always-true branch (`metrics/classify.py`), the SELFIES
round-trip and the `break` on an unparsable gold (`metrics/reagent_selection.py`),
and the image `L2` with no empty-prediction guard (`metrics/molecule_design_F.py`).

## Re-syncing

The copies are whole files plus import rewrites, so a re-sync is a diff:

```sh
git -C <Chemberta4_Chemeval checkout> diff 791b925..HEAD -- utils/
```

Then copy the changed files over `scoring/`, keep the import rewrites
(`utils.x` -> `chemberta4.tasks.chemeval.scoring.x`, `individual_metrics` ->
`metrics`, `repo_constants.json` -> `judge_prompts.json`), re-run `pytest`, and
update the commit above.
