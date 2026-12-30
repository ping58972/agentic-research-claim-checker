# Research Claim Checker

A research agent that searches local pages, checks measurements against claim conditions, and returns a verdict with auditable page citations.

## Measured results

The model returned the correct verdict with valid page citations on 2/4 synthetic research claims.

Verdict accuracy was 2/4 and citation scoring passed on 3/4. The supported and contradicted cases passed. The model treated a conflicting pair as support and incorrectly classified missing applicable evidence as contradiction.

![Benchmark pass rates with case counts](docs/results.png)

| Policy | Cases passed | Artifacts |
| --- | --- | --- |
| Deterministic reference, full suite | 20/20 | [Results and tool traces](docs/reference.json) |
| Qwen3-4B-Instruct-2507 Q4_K_M, json protocol, smoke suite | 2/4 | [Results and tool traces](docs/llm.json) |

The recorded run used Python 3.14.3, macOS 26.7.3, Apple M4, llama.cpp b13842, seed 42, and temperature 0. Median elapsed time was 14.9 seconds per local-model smoke case on this host and includes loopback inference and tools.

## Demo

[Watch the silent walkthrough](docs/demo.mp4) or view the recorded example below.

![Tool calls and result from a recorded example](docs/demo-terminal.png)

### Run it locally

Python 3.10+ and its standard library.

```bash
git clone https://github.com/ping58972/agentic-research-claim-checker.git
cd agentic-research-claim-checker
python3 claim_checker.py demo --case p01
python3 claim_checker.py benchmark --suite full --out /tmp/agent-reference.json
python3 -m unittest discover -s tests -v
```

### Run with a local model

The smoke run used [Qwen3-4B-Instruct-2507 Q4_K_M](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) served by [llama.cpp b13842](https://github.com/ggml-org/llama.cpp/releases/tag/b13842). Start the server with a local GGUF file, then run the benchmark. The adapter expects an OpenAI-compatible Chat Completions endpoint.

```bash
llama-server -m /path/to/model.gguf --alias qwen3-4b-instruct --jinja --host 127.0.0.1 --port 8787 -c 32768 -np 4
python3 claim_checker.py benchmark --backend llm --protocol json --deadline 135 --out /tmp/agent-llm.json
```

For your own pages, provide a JSON array of objects with document, page, title, and text fields. The demo accepts up to six pages, each up to 900 characters of extracted text.

```bash
python3 claim_checker.py demo --backend llm --pages fixtures/custom-pages.json --claim "Atlas median route delay under peak load was below 100 ms."
```

The [custom-input trace](docs/custom-demo.json) records a model run on the example page file. The run emitted an observed page citation. The custom-input check measures whether the citation receipt is valid.

The smoke suite contains p01, p02, p03, p04. Each agent run has a ten-action budget by default. The JSON protocol narrows available actions and evidence IDs using tool results already observed in the run. Saved reports include tool calls, tool results, validated answers, and token counts. Tool dispatch, completion validation, and grading run locally.

## Architecture

![Architecture from job input to verified output](docs/architecture.png)

The claim, retrieved snippets, and page text travel through separate tools. For example, two measurements can disagree against the same bound, while a result for a different load setting can be an irrelevant match. The evaluation reports decision and citation correctness separately. The mixed verdict requires evidence on each side of the threshold in the grader.

## Skills and implementation evidence

| Skill | Implementation | Code or fixture |
| --- | --- | --- |
| Lexical retrieval | BM25 ranks individual pages using term frequency, inverse document frequency, and document-length normalization. Stable page IDs break score ties. | [`claim_checker.py`](claim_checker.py) |
| Conditional evidence | The agent compares the claim's metric, test condition, and threshold. Verdicts cover supported, contradicted, mixed, and insufficient evidence. | [`claim_checker.py`](claim_checker.py) |
| Page-level provenance | The host adds the search receipt. The model cites an exact subset of opened pages and a mixed verdict needs at least two distinct page IDs. | [`claim_checker.py`](claim_checker.py) |
| Adversarial distractors and abstention | Fictional records include plausible results for a different condition or metric. Metrics score exact verdicts and require appropriate citations for supported, contradicted, and mixed cases. | [`fixtures/settings.json`](fixtures/settings.json) |

**Stack** · Python · Agentic AI · BM25 · Information Retrieval · Evidence Grounding · Citation Validation · JSON Schema · llama.cpp · unittest · Git

The [machine-readable evidence index](docs/evidence.json) pairs skills, source locations, and measured artifacts.

## Scope

The recorded benchmark uses fictional page records with controlled numerical statements and ground truth. The same tool loop can inspect your own page-labeled JSON. A successful workflow on a custom corpus validates citation provenance; it does not provide an independently graded verdict.

This is an AI-assisted portfolio prototype. The results are reproducible benchmark observations from the specified fixtures and model.
