# Autonomous Coding Agent (Docker Sandbox)

A minimal, from-scratch implementation of the core loop behind agentic coding tools: **plain-English task → LLM writes code → runs it in an isolated sandbox → self-corrects on failure → returns a working result.**

Built with LangGraph, a Docker sandbox with real security guardrails, and a free-tier LLM (Groq) — no paid API required to run it.

## Demo

![Demo of the self-correction loop](demo.gif)

The agent's first attempt fails — the script runs but doesn't actually accomplish the task. An LLM-as-judge step (not just an exit-code check) catches this, feeds the reasoning back into a repair step, and the second attempt succeeds.

## Why I built this

Sandboxed autonomous code execution — write code, run it, observe what happened, fix it, repeat — is the core primitive underneath most agentic coding tools. I wanted to understand that loop by building a minimal version of it myself: the LangGraph state machine, the Docker isolation layer, and the harder problem of *evaluation* — how does the agent actually know if it succeeded, versus just didn't crash?

## Architecture

```
generate_code -> execute_code -> evaluate --(fail, attempts left)--> repair -> execute_code
                                      |
                                (success or max attempts)
                                      v
                                  finalize
```

- **generate_code**: Claude writes a complete Python script for the task.
- **execute_code**: the script runs inside an ephemeral, locked-down Docker container.
- **evaluate**: a crash or timeout is an instant fail (no need to spend a model call confirming it). A clean exit (code 0) is **not** automatically treated as success — an LLM judge is shown the task, stdout/stderr, and files produced, and asked whether the task was *actually* accomplished. This catches scripts that silently catch their own errors and exit cleanly without doing anything (e.g. printing "file not found" and giving up).
- **repair**: on failure, Claude is shown either the crash traceback (for real errors) or the judge's reasoning (for scripts that ran but didn't accomplish the task), and asked to fix it.
- **finalize**: stops on success or after `max_attempts` (default 3), and reports why.

## Sandbox guardrails (`sandbox.py`)

| Guardrail | How |
|---|---|
| No host filesystem access | Only a single throwaway temp dir is mounted, deleted after each run |
| No network by default | `network_disabled=True` unless `allow_packages` is set for install |
| Timeout | Hard wall-clock limit per execution (default 30s), container is killed if exceeded |
| Resource limits | `mem_limit` and `cpu_quota` capped per container |
| No privilege escalation | `security_opt=["no-new-privileges"]`, `cap_drop=["ALL"]` |
| Always cleaned up | Container force-removed after every run, success or failure |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY
docker build -t coding-agent-sandbox:latest .   # build the sandbox image once
```

Get a free Groq API key at https://console.groq.com/keys (no credit card required for the free tier; rate-limited but generous for dev/testing).

Docker must be installed and running on your machine (the agent talks to the local Docker daemon via the `docker` SDK). The sandbox runs inside a **pre-built image** (`coding-agent-sandbox:latest`, from the included `Dockerfile`) with matplotlib, numpy, pandas, requests, beautifulsoup4, pillow, and openpyxl already installed — this avoids runtime `pip install` calls, which fail anyway since the sandbox has no network access by default. Add a package to `Dockerfile` and rebuild whenever a task needs something not on that list.

## Usage

```bash
python main.py "Scrape Amazon prices and generate a bar chart"
```

The agent will print each attempt's stdout/stderr, how many tries it took, and the final working code. Any files the script produces (charts, CSVs, etc.) are copied to `./agent_outputs/` before the sandbox's temp workspace is deleted.

## Design notes

**Why an LLM judge instead of just checking exit code?** Exit code 0 only means the script didn't crash — it doesn't mean the task was accomplished. Early versions of this agent would report "success" on scripts that caught their own `FileNotFoundError`, printed a message, and exited cleanly without ever producing the requested output. The `evaluate` node now separates two failure modes:
- **Crash/timeout** → instant fail, no model call needed, the traceback is self-explanatory.
- **Clean exit** → a judge call checks the actual output (stdout, stderr, files written) against the original task before declaring success.

This is a small but important instance of a general pattern in agentic systems: process-level signals (did it crash?) and goal-level signals (did it do the thing?) are different questions, and conflating them produces agents that report false confidence.

## Extending

- **Allow package installs**: pass `allow_packages=["pandas", "matplotlib"]` to `CodingAgent()` — this briefly enables network access during `pip install` inside the container, then the actual script still runs without it unless you keep network enabled.
- **Swap models**: change `MODEL` in `agent.py` to any model on Groq's free tier (see https://console.groq.com/docs/models). `moonshotai/kimi-k2-instruct` tends to be strongest at coding tasks; `llama-3.1-8b-instant` is fastest for quick iteration.
- **Swap providers**: this project currently uses Groq (`groq.Groq()`), which is OpenAI-compatible. To point it at Ollama instead (fully local, no rate limits), swap the client for `openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")` and keep the same `.chat.completions.create(...)` calls — Ollama exposes an OpenAI-compatible endpoint, so `generate_code` and `repair` don't need to change beyond the client init.
- **Swap sandbox backend**: `sandbox.py` exposes a small `run(code) -> ExecutionResult` interface. Implementing the same interface against E2B (or gVisor/Firecracker) lets you swap backends without touching `agent.py`.

## Safety note

This executes LLM-generated code. Even sandboxed, only run this against a Docker daemon you trust on a machine you control — container escapes are rare but not impossible, and the guardrails above reduce blast radius, they don't eliminate it.