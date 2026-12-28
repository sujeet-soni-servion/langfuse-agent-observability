# langfuse-agent-observability

A small multi-agent workflow that turns a request into a solution design, and records what happens at every step.

A supervisor runs three agents in turn: **Requirement Analysis**, **Knowledge Retrieval** and **Solution Design**.

## Workflow

```mermaid
flowchart TD
    A([Your request]) --> S{Supervisor}
    S -->|no requirements yet| R[Requirement Analysis<br/>LLM]
    S -->|no references, or too few| K[Knowledge Retrieval<br/>search built-in documents]
    S -->|no design yet| D[Solution Design<br/>LLM]
    R --> S
    K --> S
    D --> S
    S -->|all done| F[Finalize]
    F --> O([Solution design])
```

1. **Supervisor** checks what is ready and picks the next step. Every agent reports back to it.
2. **Requirement Analysis** asks the LLM for up to 5 objectives, with tags and constraints.
3. **Knowledge Retrieval** matches those tags against 8 documents stored in `workflow.py`. It does not use the LLM. If fewer than 60% of objectives have a document, it searches once more, more widely.
4. **Solution Design** asks the LLM for one recommendation per objective, based on the documents found.
5. **Finalize** returns the objectives, recommendations, steps and documents used, with a status of `ok` or `degraded`.

### When something fails

Each agent gets 3 attempts, with 120 seconds for each. If all fail, the workflow carries on and is marked `degraded`:

| Agent | What happens instead |
|---|---|
| Requirement Analysis | A minimal spec with one general objective |
| Knowledge Retrieval | Continues with the references it already has |
| Solution Design | A draft template design |

## What is tracked

| Step | What you get |
|---|---|
| 1. Langfuse setup | Sends traces to Langfuse when keys are set |
| 2. Traces | LLM calls, agents and tools |
| 3. Spans | One span for each stage |
| 4. Latency | Time per stage and the slowest one |
| 5. Tokens and cost | Token count and estimated cost |
| 6. Failures | Errors, timeouts, retries and fallbacks |
| 7. Dashboard | A local web page |

## Setup

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\pip install -r requirements.txt
```

## Run

All runs call a local LLM, so you need [Ollama](https://ollama.com) with `llama3.2`. Each run can take several minutes.

Run a request:

```powershell
.venv\Scripts\python workflow.py --req "Create a REST API for orders"
```

Build and open the dashboard:

```powershell
.venv\Scripts\python dashboard.py
```

Traces, logs and `dashboard.html` are saved in an `output` folder next to the project folder.

## Examples

Try different kinds of requests:

```powershell
.venv\Scripts\python workflow.py --req "Create a REST API for orders with authentication and a database."
```

```powershell
.venv\Scripts\python workflow.py --req "Build a notification service with SSO login, monitoring and GDPR compliant storage."
```

Print the full result as JSON:

```powershell
.venv\Scripts\python workflow.py --req "Deploy a payment API on kubernetes" --json
```

Give a slow model more time (seconds per agent attempt):

```powershell
.venv\Scripts\python workflow.py --req "Create a REST API for orders" --timeout 300
```

Estimate the cost on a paid model (the prices are made-up examples):

```powershell
$env:LLM_INPUT_COST_PER_1M = "1"; $env:LLM_OUTPUT_COST_PER_1M = "3"
```

### What the output looks like

This is a shortened, illustrative example. Your text and numbers will differ.

```text
-- routing trace --
  supervisor[1] -> requirements (no spec yet)
  requirements -> 3 objectives
  supervisor[2] -> retrieval (no references yet)
  retrieval round 1 -> 3 refs, coverage 1.0
  supervisor[3] -> design (spec + references ready)
  design -> 3 recommendations
  supervisor[4] -> finalize (all stages complete)
  finalize -> status=ok

-- FINAL: status=ok degraded=[] coverage=1.0
-- latency (total 60000 ms) --
  Requirement Analysis   runs=1   35000.0 ms  58.3%
  Solution Design        runs=1   24990.0 ms  41.7%
  bottleneck: Requirement Analysis
-- usage: llm_calls=2 tokens={'input': 400, 'output': 300, 'total': 700} est_cost=$0.000000
-- failed spans: 0
```

## Settings (optional)

Set these as environment variables.

| Variable | Use |
|---|---|
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Send traces to Langfuse |
| `LANGFUSE_HOST` | Your own Langfuse server |
| `OBS_DIR` | Change where traces are saved |
| `OLLAMA_MODEL`, `OLLAMA_HOST` | Use another model or server |
| `LLM_INPUT_COST_PER_1M`, `LLM_OUTPUT_COST_PER_1M` | Price per 1M tokens, for cost estimates |

## Files

| File | Purpose |
|---|---|
| `workflow.py` | Agents and tracking |
| `llm.py` | Calls the local LLM |
| `tracing.py` | Records traces and spans |
| `dashboard.py` | Builds the dashboard |

## Known limits

- Sending traces to Langfuse has not been tested yet.
- The fix for cut-off replies in requirement analysis (a JSON schema) has not been tested with the real model. If the LLM fails, the workflow continues with a minimal spec and is marked degraded.
