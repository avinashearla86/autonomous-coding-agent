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
python main.py "generate a bar chart of the numbers 5, 12, 8, 20, 15"
python main.py "scrape book titles and prices from books.toscrape.com and save to a CSV" --network
python main.py "scrape book prices from books.toscrape.com" --network --currency USD
python main.py "some task" --network --max-attempts 5 --timeout 120
```

| Flag | Default | Purpose |
|---|---|---|
| `--network` | off | Allow network access inside the sandbox (needed for scraping/API tasks) |
| `--max-attempts` | 3 | How many generate/execute/repair cycles before giving up |
| `--timeout` | 30s (90s if `--network`) | Sandbox execution wall-clock limit; bulk scraping needs more time than local compute |
| `--currency` | INR | Auto-converts any scraped/reported prices to this currency (only applies with `--network`, since it needs a live exchange-rate API call) |

Network access is **off by default** (one of the sandbox guardrails). Pass `--network` for any task that genuinely needs to reach the internet (scraping, calling an API). Without it, the script can't resolve DNS at all, so no amount of self-repair can fix a network-dependent task — the agent will correctly keep failing it, by design.

**Note on scraping targets:** sites like Amazon actively block scrapers (bot detection, CAPTCHAs, JS-rendered content) even with network access — a scraping task against Amazon may still fail for reasons unrelated to this project's sandbox. For a reliable demo/test of scraping, use a site built for practice, e.g. `books.toscrape.com` or `quotes.toscrape.com`.

The agent will print each attempt's stdout/stderr, the judge's verdict and reasoning per attempt, how many tries it took, and the final working code. Any files the script produces (charts, CSVs, etc.) are copied to `./agent_outputs/` before the sandbox's temp workspace is deleted.

## Design notes

**Why an LLM judge instead of just checking exit code?** Exit code 0 only means the script didn't crash — it doesn't mean the task was accomplished. Early versions of this agent would report "success" on scripts that caught their own `FileNotFoundError`, printed a message, and exited cleanly without ever producing the requested output. The `evaluate` node now separates two failure modes:
- **Crash/timeout** → instant fail, no model call needed, the traceback is self-explanatory.
- **Clean exit** → a judge call checks the actual output (stdout, stderr, files written) against the original task before declaring success.

This is a small but important instance of a general pattern in agentic systems: process-level signals (did it crash?) and goal-level signals (did it do the thing?) are different questions, and conflating them produces agents that report false confidence.

**The judge itself needed two more rounds of fixing before it was trustworthy:**
1. *Trusting stdout over reality.* The judge originally only saw the script's printed output — so a script that printed "Data saved successfully!" over an empty or truncated CSV was judged PASS. Fixed by feeding the judge the *actual file contents* (exact row counts computed from the full file, not a truncated preview, plus head+tail samples) and explicitly telling it to trust that over the script's own claims.
2. *An overfit completeness heuristic.* After fix #1, I added a rule telling the judge to be suspicious of "suspiciously small/round" row counts, tuned against one site (books.toscrape.com, ~1000 rows expected). That rule then incorrectly failed a *different*, genuinely complete scrape of a 100-item site (quotes.toscrape.com), because 100 looked "suspiciously round" without site-specific context. Fixed by replacing the hardcoded threshold with a more general instruction: lean on the judge's own knowledge of well-known sites, and only flag incompleteness when there's concrete evidence, not just a gut feeling about round numbers.

Both are the same underlying lesson from opposite directions: a judge that's too trusting rubber-stamps failures, and a judge that's too suspicious rejects real successes. Getting the balance right took actual failed runs to find, not just design up front.

**Cross-platform encoding is a real, easy-to-miss failure class.** Two separate bugs showed up from currency/pagination tasks: (1) `requests` guessing the wrong response encoding produced mojibake (`Â£` instead of `£`) when a source site didn't declare its charset cleanly — fixed by explicitly setting `response.encoding = response.apparent_encoding`; (2) writing a generated script containing a `₹` character crashed on Windows, because Python's default file-write encoding there is cp1252, not UTF-8 — fixed by opening the file with `encoding="utf-8"` explicitly on the host side, plus setting `PYTHONIOENCODING=utf-8` inside the container so printed Unicode doesn't hit the same wall at runtime.

## Known limitations

- **Prompt-based steering isn't guaranteed compliance.** Adding a rule like "prefer a single batch API call over N sequential calls" measurably changes behavior, but doesn't guarantee the model follows it — in testing, a CoinGecko task kept making per-item requests despite an explicit batch-API instruction, hit free-tier rate limiting, and correctly exhausted all 3 attempts without faking success. The guardrails (judge, timeout, attempt cap) contained the failure safely; they didn't make the model perfectly obedient.
- **The judge can still be wrong in either direction.** Two concrete false results were found and fixed during testing (see Design notes above), but there's no guarantee a third failure mode doesn't exist for some other task shape. Treat the judge as a meaningfully-better-than-exit-code check, not a proof of correctness.
- **Free-tier LLM inconsistency.** Different runs of the identical task can produce meaningfully different code (different variable naming, different bugs, sometimes zero bugs) since there's no caching/determinism — this is expected behavior for an LLM-driven loop, not a bug in the harness.

## Extending

- **Allow package installs**: pass `allow_packages=["pandas", "matplotlib"]` to `CodingAgent()` — this briefly enables network access during `pip install` inside the container, then the actual script still runs without it unless you keep network enabled.
- **Swap models**: change `MODEL` in `agent.py` to any model on Groq's free tier (see https://console.groq.com/docs/models). `moonshotai/kimi-k2-instruct` tends to be strongest at coding tasks; `llama-3.1-8b-instant` is fastest for quick iteration.
- **Swap providers**: this project currently uses Groq (`groq.Groq()`), which is OpenAI-compatible. To point it at Ollama instead (fully local, no rate limits), swap the client for `openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")` and keep the same `.chat.completions.create(...)` calls — Ollama exposes an OpenAI-compatible endpoint, so `generate_code` and `repair` don't need to change beyond the client init.
- **Swap sandbox backend**: `sandbox.py` exposes a small `run(code) -> ExecutionResult` interface. Implementing the same interface against E2B (or gVisor/Firecracker) lets you swap backends without touching `agent.py`.

## Safety note

This executes LLM-generated code. Even sandboxed, only run this against a Docker daemon you trust on a machine you control — container escapes are rare but not impossible, and the guardrails above reduce blast radius, they don't eliminate it.