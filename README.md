# RESTOCK

**RE**inforcement-learned **S**elective **T**ool-reading **O**ver **C**ached **K**nowledge.

An agent that writes GraphQL queries spends most of its tokens reading the API
schema. Shopify reports about 40 tokens read for every token written by the
GraphQL expert behind Sidekick. A fine-tuned model could answer from memory
instead, but the API ships a new version every quarter and memory goes stale.

RESTOCK treats the model's weights as a cache of the API and uses reinforcement
learning to train the cache-validation policy: answer from memory when the
schema has not moved, re-read the part that has. The target is an expert that
reads far less than an always-read agent on a stable API and stays correct
after a version change without being retrained.

## Approach

1. **Memorise.** Supervised training on one API version, so the model can write
   queries without reading the schema.
2. **RL over simulated versions.** Each episode changes the schema the agent
   sees the way a release can (fields, arguments, input fields, enum values,
   types) and tells it which version it is on. The reward is execution
   correctness, discounted by the schema tokens the agent chose to read.
3. **Test on real releases.** Evaluate on later Saleor releases the model never
   saw, against an always-read agent, a memorised-only model and an
   efficiency-RL model trained on a single version.

[Saleor](https://github.com/saleor/saleor) is the environment: an open-source
commerce API with a public schema for every release, so the version history is
real and queries can be executed.

## What is in this repository

The environment, the task set and the evaluation: the schema history, the
simulated versions, the reward, a local Saleor that serves one store from
several releases, the pipeline that builds (question, query) tasks from that
store, the schema tools an agent uses during an episode, and the scoring of
recorded episodes. The scripts that train the baselines are under `scripts/`.

| Module | What it does |
| --- | --- |
| `restock.schema.fetch` | Downloads the schema of any Saleor release tag |
| `restock.schema.diff` | Structured diff of two schema versions, with reachability from `Query` |
| `restock.schema.mutate` | Simulated versions: rename, remove and retype schema members, rewrite queries back to the real schema |
| `restock.schema.names` | New names for renamed members, in styles used for training and styles held out |
| `restock.reward` | Episode reward and grading of an answer against the reference |
| `restock.agent.tools` | Schema tools (`search_fields`, `read_type`, `check`) with cumulative token counts |
| `restock.agent.signal` | Version signal: release id and query-side breaking changes since training |
| `restock.agent.policies` | Policies: always-read, memorised-only, and an agent that decides when to use the tools |
| `restock.agent.world` | The API of an episode: a real release, or a simulated later version drawn from the release history |
| `restock.agent.tokens` | Counts what was read with the student's tokenizer |
| `restock.agent.scripted` | Oracle reader: reads exactly the types the reference query uses |
| `restock.agent.rules` | Rules that decide by hand when the agent uses its tools |
| `restock.agent.imitate` | Scripted episodes that teach the agent to check, read and repair |
| `restock.agent.training` | The episode as a GRPO trainer drives it |
| `restock.agent.evaluate` | Runs a policy over a task file, several episodes at once |
| `restock.agent.runs` | Keeps every episode of a run: conversation, tool calls, answer, score |
| `restock.agent.report` | Accuracy with bootstrap intervals per task group; paired comparison of two runs |
| `restock.saleor.runtime` | Runs Postgres and Saleor releases with Apptainer |
| `restock.saleor.seed` | Adds products, customers, orders, digital content and app extensions to the sample store |
| `restock.saleor.build` | Builds the store once and upgrades a copy for each later release |
| `restock.saleor.client` | Executes GraphQL operations against a release |
| `restock.tasks` | Builds the task set: focus sampling, teacher prompts, execution checks, verification, porting to later releases and the train/test split |

## How much does the API really change?

This decides whether the problem is worth solving, so it was measured first.
Fields reachable from `Query` and how many of them break between releases:

| From | To | Fields | Broken | Share | Deprecated | Added |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3.14.0 | 3.15.0 | 1918 | 9 | 0.47% | 4 | 26 |
| 3.15.0 | 3.16.0 | 1967 | 0 | 0.00% | 0 | 3 |
| 3.16.0 | 3.17.0 | 1971 | 1 | 0.05% | 3 | 9 |
| 3.17.0 | 3.18.0 | 2075 | 2 | 0.10% | 0 | 7 |
| 3.18.0 | 3.19.0 | 2091 | 0 | 0.00% | 3 | 16 |
| 3.19.0 | 3.20.0 | 2109 | 0 | 0.00% | 1 | 33 |
| 3.20.0 | 3.21.0 | 2142 | 1 | 0.05% | 19 | 26 |
| 3.21.0 | 3.22.0 | 2177 | 0 | 0.00% | 23 | 26 |
| 3.22.0 | 3.23.0 | 2408 | 46 | 1.91% | 9 | 16 |
| 3.14.0 | 3.23.0 | 1918 | 52 | 2.71% | 58 | 138 |

"Added" counts fields added to types that already existed. The number of
breaking changes matches graphql-core's `find_breaking_changes` on all nine
consecutive pairs.

Two things follow:

- Over nine releases 97% of the query side kept working. Re-reading the schema
  on every request pays for a change that almost never happened, which is the
  case for reading selectively.
- Real breaking changes are few and arrive in bursts (3.15 and 3.23). A test set
  of random tasks would barely touch them, so the real-release evaluation has to
  be built from tasks that use changed fields, and reported separately from the
  untouched ones. It also means training has to rely on simulated changes.

## Usage

```bash
uv sync
uv run pytest

uv run restock fetch 3.22.0 3.23.0
uv run restock diff 3.22.0 3.23.0 -v
```

Simulated versions run against an unmodified server:

```python
from random import Random

from graphql import build_ast_schema, parse

from restock.schema.fetch import load_schema
from restock.schema.mutate import apply_mutations, rewrite_query, sample_mutations

document = parse(load_schema("3.23.0"))
mutations = sample_mutations(build_ast_schema(document), Random(0), renames=40, removals=20)
mutated = build_ast_schema(apply_mutations(document, mutations))

# Raises InvalidQuery if the query uses a field the mutated version no longer has.
query_for_saleor = rewrite_query(agent_query, mutated, mutations)
```

## An episode

The agent gets a request and one fact about the API: the version it is talking
to, next to the version its own knowledge is from. It is not told what changed
between the two. It can answer at once or use three tools first:

| Tool | What it returns |
| --- | --- |
| `search_fields(text)` | Fields whose type or field name contains the text |
| `read_type(name)` | The definition of one type on this version |
| `check(query)` | Whether a query is valid on this version, and the validation errors if not |

The episode ends with a query, or with the single word `UNAVAILABLE` when this
version does not offer the data. Every tool result is counted in the tokens of
the student's tokenizer, a fixed number of tokens is added per call for the
extra round trip, and after six calls the tools refuse. The reward is 1 for a
correct answer, less a share that grows with what the tools were charged, and 0
for a wrong one.

The API of an episode is either a release as it is served or a simulated
version of it. A simulated version can rename or remove a field, an argument,
an input field or an enum value, drop a type, replace an enum by a string, or
add a field under a second name. How many of those changes a version carries
follows the nine Saleor releases from 3.15 to 3.23. The tools show the
simulated schema, a query has to be valid on it, and it is translated back
before the store runs it, so the same store answers every version:

```python
from random import Random

from restock.agent.world import TRAINING, Release
from restock.schema.fetch import load_schema

release = Release.from_sdl("3.20.119", load_schema("3.20.119"))
world = TRAINING.sample(release, task, Random(0))
world.touch(task)  # "changed", "removed" or None
world.gold(task)  # the reference query in the names of this version
world.api(client).execute(world.gold(task))  # answered by the real store
```

Training and evaluation run this one episode. `restock.agent.training.Rollout`
presents it to a GRPO trainer, `restock.agent.policies.Agent` plays it against a
served model, and both use the same prompt, tools, store and judge. The prompt
a model sees in training is token for token the prompt it sees in evaluation.

## Local Saleor

Queries are executed against real Saleor releases. They run with
[Apptainer](https://apptainer.org), so neither Docker nor root is needed.

```bash
uv run restock saleor build 3.20 3.21 3.22 3.23   # about ten minutes
uv run restock saleor up 3.20 3.23
uv run restock saleor status
uv run restock saleor down
```

`build` creates the sample store on the first release, adds products, customers,
orders, digital content, customer history and app extensions to it, and then
upgrades a copy of the database for each later release. Every release therefore
serves the same store, and a query gives a different answer on two of them only
when the API itself changed:

```python
from restock.saleor.client import SaleorClient
from restock.saleor.runtime import Runtime, api_url

token = Runtime().token()
query = "{ digitalContents(first: 1) { totalCount } }"

SaleorClient(api_url("3.22"), token).execute(query).ok  # True
SaleorClient(api_url("3.23"), token).execute(query).messages
# ['Cannot query field "digitalContents" on type "Query".']
```

## Task set

A local teacher model writes (question, query) pairs from a slice of the schema
and real values from the store. A pair is kept only when the query validates,
runs without errors and returns non-empty data. Each task is tagged with the
schema coordinates it uses and whether the 3.20 → 3.23 diff touches any of them.
Tasks whose request does not determine their answer are dropped; the rest are
split so that related questions stay on one side, and the test tasks get a
reference answer on 3.23.

The teacher is served with vLLM under Slurm (`scripts/serve_model.sh`), because
this machine kills GPU processes that are not in a Slurm job.

```bash
# Two replicas of the teacher, one GPU each
sbatch scripts/serve_model.sh Qwen/Qwen3.8-27B teacher 8100
sbatch scripts/serve_model.sh Qwen/Qwen3.8-27B teacher 8101

uv run restock saleor up 3.20 3.23
uv run restock tasks generate --requests 3000 \
  --teacher http://127.0.0.1:8100/v1 http://127.0.0.1:8101/v1
uv run restock tasks verify \
  --teacher http://127.0.0.1:8100/v1 http://127.0.0.1:8101/v1
uv run restock tasks split
uv run restock tasks dev --size 500
uv run restock tasks port \
  --teacher http://127.0.0.1:8100/v1 http://127.0.0.1:8101/v1
uv run restock tasks stats
```

`dev` moves whole groups of training tasks to a development set, on which models
are chosen, and leaves the test file as it is. Once a test set exists, `split`
refuses to draw a new one unless it is given `--force`.

## Baselines

Serve the student, then run a policy on a task file:

```bash
sbatch scripts/serve_model.sh Qwen/Qwen3-8B student 8200

uv run restock eval data/tasks/test.jsonl --policy always_read \
  --release 3.20 --student http://127.0.0.1:8200/v1 --limit 50
uv run restock eval data/tasks/test.jsonl --policy memorised \
  --release 3.23 --trained-on 3.20.0 --student http://127.0.0.1:8200/v1
uv run restock eval data/tasks/test.jsonl --policy agent \
  --release 3.23 --trained-on 3.20 --student http://127.0.0.1:8200/v1
```

The `oracle` policy needs no model. It reads the types of the reference query
and answers with that query, which shows what the environment itself reproduces
and what reading costs at the least. The same command evaluates on simulated
versions of the release the tasks were written on:

```bash
uv run restock eval data/tasks/dev.jsonl --policy oracle --release 3.20
uv run restock eval data/tasks/dev.jsonl --policy oracle --release 3.20 --simulate few
```

`--simulate` takes `quiet`, `few` or `burst` for the held-out simulated test,
or `training` for a draw from the versions used in training.

The model of the `agent` policy can also be run with the decision when to use
the tools made by a rule. What to search for, what to read and what to write
stay with the model:

| Policy | When the model uses the tools |
| --- | --- |
| `never_read` | Never. Every answer is from memory |
| `new_version` | On every version other than the one the model knows |
| `retry` | After `check` has rejected the query it wrote from memory. The rule makes that check, and it is charged |
| `touched` | When the version changed or removed something the request needs. The rule is told, which no policy can know in advance |

```bash
uv run restock eval data/tasks/dev.jsonl --policy retry --release 3.20 --trained-on 3.20 \
  --student http://127.0.0.1:8200/v1 --simulate few
```

Where a rule wants an answer from memory, the model gets the same prompt and
tools as in any episode and is kept from writing the token that opens a tool
call. The id of that token is taken from `--tokenizer`.

An answer is correct when the query returns the reference response, or the same
values under other keys. Response keys are chosen by the query and not by the
request: an alias, a field that was renamed in a later release, or a lookup
through a list instead of by ID all change the keys and leave the information
the same. The values of one record have to stay together, and a reference as
small as a count or a flag has to be matched exactly, since many fields could
return it. Both rates are reported, as `correct` and `exact`.

On a later release a task is scored against what `restock tasks port` found
there: the same answer, the answer of a ported query, or, when the release
removed the data, the single word `UNAVAILABLE`. A policy that writes a query
for removed data is wrong, and so is one that answers `UNAVAILABLE` when the
data exists. Tasks are reported in four groups: `changed`, `removed`,
`deprecated` and `untouched`.

Every episode is written to a file under `data/runs/` with the conversation,
the tool calls and their token counts, the answer and its score. Tokens are
counted with the student's tokenizer (`--tokenizer`). Tables are computed from
those files, with a 95% bootstrap interval over tasks, and two runs on the same
tasks are compared task by task:

```bash
uv run restock report data/runs/student_memorised_3.23.jsonl
uv run restock report data/runs/student_memorised_3.23.jsonl \
  --against data/runs/student_always_read_3.23.jsonl
```

Supervised examples for the memorised baseline (no schema in the prompt):

```bash
uv run restock sft data/tasks/train.jsonl --out data/sft/memorised_3.20.jsonl --version 3.20
uv run restock sft data/tasks/train.jsonl --out data/sft/always_read_3.20.jsonl \
  --version 3.20 --with-schema --schema-version 3.20.0

# LoRA SFT under Slurm, then serve the merged weights
sbatch scripts/sft_memorised.sh
sbatch scripts/serve_model.sh data/models/memorised-3.20/merged memorised 8201

# GRPO on the agent episode; Saleor 3.20 must be up. --changed is the share of
# episodes on a simulated later version, 0 trains on the known release only.
sbatch scripts/grpo_agent.sh --model data/models/memorised-3.20/merged \
  --out data/models/agent --changed 0.5
```
