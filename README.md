# AuthAgent

**Cost-aware agentic RAG for prior authorization, with a self-trained verifier cascade.**

An AI agent that checks insurer criteria against patient charts, cites evidence for every decision,
flags missing information before submission, and sends only uncertain checks to an expensive LLM.

> All patients and policies are **synthetic** and simplified. The policies are modeled on common
> criteria patterns; they are not any real insurer's policy and not clinical guidance.

---

## How it works

```mermaid
flowchart TD
    A[Insurer policy] --> B[Checklist<br/>criteria as JSON]
    C[Patient chart] --> D[Redact + index<br/>PHI removed, BM25 + dense]
    B --> E[Agent loop<br/>one criterion at a time]
    D --> E
    E --> F[Rule engine<br/>numbers & dates in code]
    E --> G[Verifier cascade<br/>DeBERTa first, LLM if unsure]
    F --> H{met / unmet / missing<br/>with cited chunk ids}
    G --> H
    H -->|all met| I[Draft request]
    H -->|missing| J[Ask clinic for missing info]
    H -->|unmet| K[Likely-denial report]
```

| Piece | What it does | File |
|---|---|---|
| Synthetic world | 45 patients across 3 policies, gold labels by construction, ~35% hard cases | `generator.py`, `domain.py` |
| PHI guard | Identifiers redacted; every LLM call is checked and refused if one leaks | `redact.py`, `llm.py` |
| Hybrid retrieval | BM25 (implemented here) + bge-small embeddings, fused with reciprocal rank fusion | `index.py` |
| Rule engine | Age, ICD-10 codes, lab thresholds and recency, drug-trial duration, all in code | `rules.py` |
| Agent loop | Plain-Python ReAct loop, JSON tool calls, retries on bad JSON, step cap, full trace | `agent.py` |
| Guardrails | Decisions must be backed by a tool result; "missing" needs two different searches; evidence only by real chunk id | `tools.py` |
| Context compaction | Finished criteria are summarized, so tokens per case stay roughly flat | `agent.py` |
| Verifier | DeBERTa-v3-small fine-tuned on generated pairs; temperature-calibrated; tested on an unseen policy | `scripts/train_verifier.py`, `verifier.py`, `calibrate.py` |
| Cascade | Local verifier answers when confidence ≥ τ; otherwise the LLM judges. τ is chosen on validation from the risk–coverage curve | `verifier.py` |
| Evaluation | Accuracy, false approvals, missing detection, citation precision, cost; bootstrap CIs; McNemar tests | `evaluate.py` |
| Serving | Gradio demo and FastAPI endpoint | `app.py`, `api.py` |

### Configurations compared

| Config | What it isolates |
|---|---|
| `single_prompt` | Whole chart + policy in one call. No tools, no agency |
| `fixed_pipeline` | Same tools in a fixed order: one search, one extraction or check. Tools without agency |
| `agent` | Tools + agency; every text check goes to the LLM judge |
| `agent_cascade` | Agent with the self-trained verifier first, LLM only when unsure |
| `agent_no_rules` (ablation) | No rule engine: the LLM judges numbers and dates itself |
| `agent_local_only` (ablation) | Local verifier only, never escalates |

### Metrics

- **Decision accuracy**: approve / pend / deny matches gold.
- **False-approval rate**: share of cases that should not be approved but were. The costly error.
- **Missing detection**: share of truly missing criteria flagged as missing.
- **Hard-criterion accuracy**: values at thresholds, stale labs, evidence only in notes, look-alike text, near-miss drugs.
- **Citation precision**: when a criterion is decided correctly, did it cite the right chart line?
- **Cost**: LLM calls, tokens and LLM latency per case; share of verifier checks sent to the LLM.
- 95% bootstrap confidence intervals; exact McNemar tests between configurations.

---

## Results (qwen2.5-14B-instruct via Ollama, free Colab T4)

Final system (v4) on **fresh test set 2**: 45 patients generated with a new seed and never seen during
development.

| Config | Correct [95% CI] | Wrong | False approvals | Sent to review | Criterion acc. | LLM calls / case | Tokens / case | Checks sent to LLM |
|---|---|---|---|---|---|---|---|---|
| `single_prompt` | 75.6% [62.2–86.7] | 24.4% | 18.5% | 0% | 91.1% | 1.0 | 1.2k | – |
| `fixed_pipeline` | 82.2% [68.9–93.3] | 17.8% | 0% | 0% | 94.7% | 5.4 | 2.4k | 100% |
| **`agent_cascade` (v4)** | **88.9% [80.0–97.8]** | **11.1%** | **0%** | **0%** | **97.8%** | 21.9 | 35k | 24.2% |

* All five errors of the final system are *pends* (it asks for documents): no wrong denials, no false approvals.
* The single prompt approved 5 of 27 patients who should not have been approved.
* With n = 45 the accuracy differences are not statistically significant (McNemar vs the pipeline p = 0.51);
  the safety profile (no false approvals) held in every evaluation run.

### How it got there
Each version was fixed by reading failing traces, then measured on patients it had not seen.

| Version | Test set | Correct | Wrong | Review | LLM checks | Tokens / case |
|---|---|---|---|---|---|---|
| v2 agent | development | 71.1% | 6.7% | 22.2% | 100% | 55k |
| v3 cascade | development | 88.9% | 6.7% | 4.4% | 8.9% | 39k |
| v3 cascade | fresh set 1 | 86.7% | 6.7% | 6.7% | 10.4% | 41k |
| v4 cascade | fresh set 2 | 88.9% | 11.1% | 0% | 24.2% | 35k |

Fixes found in traces: a look-alike drug's dates passed under the accepted drug's name (the rule now checks
the drug name is in the cited text); endless re-searching (search budget per criterion); evidence reused for
the wrong criterion (evidence must come from that criterion's search); the LLM judge doing date arithmetic
(numeric criteria never go to the judge); a model repeating a refused call (errors now state the next step);
the verifier confidently answering "not enough info" on an unseen policy (that label always escalates).

Known limits: synthetic, templated charts; the verifier was trained on similar templates (optimistic on the
two seen policies); 45 patients per set; age exactly at the 18 boundary and some note-only diagnoses still end
as "missing".

---

## Quickstart

### Colab (recommended; identical environment for everyone)
1. Push this folder to your own GitHub repo.
2. Open `notebooks/AuthAgent_colab.ipynb` in Colab, choose a **T4 GPU** runtime, set `REPO_URL`.
3. Run the cells top to bottom. The notebook installs Ollama with `qwen2.5:14b-instruct` (free, no key),
   keeps the cache, results and trained verifier on your Google Drive, trains the verifier, runs the
   development set and two fresh test sets, builds the reports and charts, and starts the demo.

Runs save after every patient and resume after a disconnect. If runs fail with `Connection refused`,
Ollama stopped: rerun the Ollama cell, then the same run cell. Free Colab GPU time is limited per day;
the full evaluation takes about 5 hours of GPU time, so it may span two days.

To replay someone else's runs instantly (no GPU), copy their `authagent_state/cache/llm_cache.jsonl` into
yours and set `AUTHAGENT_OFFLINE=1`: identical code and settings reproduce identical results.

### Local
```bash
uv sync --extra dev            # core + tests, pinned by uv.lock (Python 3.11)
uv sync --extra dev --extra ml --extra app   # + retrieval/verifier models + demo/API
cp .env.example .env           # add your provider, key and model
uv run python run.py selftest
```
Without `uv`: `pip install -r requirements.txt`.

### Commands
```bash
python run.py selftest                         # imports, data, rules, redaction, offline agent
python run.py case P-007 --config agent        # one case: full trace + output document
python run.py run --config all --limit 5       # smoke-test every configuration
python run.py run --config all --per-policy 15 --tag _dev   # full evaluation (resumable)
AUTHAGENT_DATA_DIR=/tmp/fresh python run.py generate --seed 2026   # a fresh, unseen patient set (copy data/policies there first)
python run.py run --config agent_no_rules,agent_local_only
python run.py report                           # results/report.md and report.json
python run.py retrieval                        # recall@k: BM25 vs dense vs hybrid
python scripts/train_verifier.py --compare-nli # GPU: train, calibrate, test on held-out policy
python run.py verifier-eval --verifier llm --limit 200   # LLM judge on the same pairs
python run.py demo --share                     # Gradio
python run.py api                              # FastAPI on :8000 (/docs)
```
Add `--llm mock` to any command to run fully offline with a scripted stand-in. The mock
exists to test the plumbing; its numbers are not results.

### Free LLM options
Any OpenAI-compatible endpoint works through `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`:
a free-tier inference API (Groq, OpenRouter free models) or Ollama running locally or in Colab.
Free tiers have rate and daily limits that change, so run `--limit 5` first and check. Every
response is cached in `cache/llm_cache.jsonl`; commit it and anyone can reproduce your exact
numbers with `AUTHAGENT_OFFLINE=1`, with no key and no network.

---

## Repository layout
```
run.py                      command line (selftest, run, report, demo, api...)
src/authagent/
  common.py domain.py generator.py     synthetic world and gold labels
  redact.py index.py rules.py          PHI guard, retrieval, rule engine
  llm.py mock_llm.py                   LLM client (cache, PHI guard, metering) and offline mock
  tools.py agent.py baselines.py       agent tools + guardrails, agent loop, baselines
  verifier.py calibrate.py             verifiers, cascade, temperature scaling, risk-coverage
  runner.py evaluate.py                experiment runner, metrics, CIs, McNemar, report
  service.py app.py api.py             demo and API
scripts/train_verifier.py   fine-tune + calibrate the verifier
data/policies/              3 policy checklists (JSON)
data/patients/              45 generated charts with gold labels
data/verifier_pairs/        train / val (RA, GLP-1) and test (held-out PCSK9) pairs
notebooks/                  Colab runner
tests/                      42 tests (rules, redaction, gold integrity, guardrails, agent, stats, LLM client)
docs/project_flow.md        design, evaluation plan, timeline, likely panel questions
```

## Design decisions (and the question each one answers)
- **Why an agent, not a pipeline?** Evidence is often in free-text notes under different words
  ("QuantiFERON" for "TB screening"). The agent rephrases and looks again; the fixed pipeline
  cannot. The comparison measures exactly this.
- **Why code for numbers and dates?** LLMs misjudge thresholds and date windows. The LLM reads
  values; `rules.py` decides. `agent_no_rules` measures the difference.
- **Why a cascade?** Most verification checks are easy. A 140M-parameter model answers the ones it
  is confident about; only the rest go to the LLM. τ is set from data, not by hand.
- **Why "missing" instead of a guess?** Submitting with gaps causes denials and delays. The agent
  must search twice before concluding something is absent, and then it asks the clinic.
- **Why synthetic data?** Real charts are protected health information. Synthetic charts with
  known answers make every metric exact; the design transfers to real charts.

## Status
Complete. All 42 tests pass; every number above comes from real runs with `qwen2.5:14b-instruct` on a free
Colab T4, saved per patient with full traces.
