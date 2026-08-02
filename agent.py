"""
agent.py
LangGraph implementation of the Generate -> Execute -> Observe -> Repair loop.

    START
      |
      v
  generate_code  <---------------+
      |                          |
      v                          |
  execute_code (sandbox)         |
      |                          |
      v                          |
  evaluate ---(error, attempts left)---> repair --+
   (crash/timeout = instant fail;
    exit 0 = LLM-judged against the
    original task, not just "didn't crash")
      |
      (success OR max attempts reached)
      |
      v
     END
"""

import os
import re
import json
from typing import TypedDict, Optional, List
from groq import Groq
from langgraph.graph import StateGraph, END

from sandbox import DockerSandbox, ExecutionResult


# Free-tier Groq models good at code generation, roughly fastest-to-strongest:
#   "llama-3.1-8b-instant"        - fastest, weakest
#   "llama-3.3-70b-versatile"     - solid general-purpose default
#   "moonshotai/kimi-k2-instruct" - strongest at coding tasks on Groq's free tier
# Check https://console.groq.com/docs/models for the current free-tier lineup
# and rate limits, since Groq periodically adds/retires models.
MODEL = "llama-3.3-70b-versatile"
MAX_ATTEMPTS = 3


class AgentState(TypedDict):
    task: str
    code: str
    execution: Optional[ExecutionResult]
    attempt: int
    max_attempts: int
    history: List[dict]      # [{code, stdout, stderr, exit_code}, ...]
    success: bool
    judge_reason: str
    final_message: str


def _extract_code(text: str) -> str:
    """Pull the first python code block out of the model's response."""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _extract_json(text: str) -> dict:
    """Pull a JSON object out of the model's response, tolerating code fences."""
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    raw = match.group(0) if match else text
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


TEXT_PREVIEW_EXTENSIONS = {".csv", ".txt", ".json", ".md", ".tsv", ".log"}


def _file_preview(path: str, head_lines: int = 8, tail_lines: int = 5) -> str:
    """
    Give the judge something concrete to check a produced file against, instead
    of trusting the script's own stdout claim that it "succeeded". Text-like
    files get the TRUE total row/line count (computed from the whole file, not
    just a truncated snippet) plus a head+tail preview — head alone can't catch
    silent truncation (e.g. pagination stopping after page 1), and neither can
    a line count estimated only from the first N characters. Binary files just
    get a size, which is still enough to catch 0-byte files.
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return f"{path}: could not stat file"

    ext = os.path.splitext(path)[1].lower()
    if ext not in TEXT_PREVIEW_EXTENSIONS:
        return f"{path}: {size} bytes (binary, content not shown)"

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return f"{path}: could not read file ({size} bytes)"

    total_lines = len(lines)
    if ext in (".csv", ".tsv"):
        row_label = f"{max(total_lines - 1, 0)} data rows (excluding header)"
    else:
        row_label = f"{total_lines} lines"

    if total_lines <= head_lines + tail_lines:
        preview = "".join(lines)
    else:
        omitted = total_lines - head_lines - tail_lines
        preview = (
            "".join(lines[:head_lines])
            + f"... [{omitted} more lines omitted] ...\n"
            + "".join(lines[-tail_lines:])
        )
    return (
        f"{path} ({size} bytes, {row_label} — this count is EXACT, computed "
        f"from the full file, not estimated from a snippet):\n{preview}"
    )


class CodingAgent:
    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        allow_packages=None,
        network: bool = False,
        timeout_seconds: int = 30,
        currency: str = "INR",
    ):
        self.client = Groq()  # reads GROQ_API_KEY from env
        self.sandbox = DockerSandbox(
            allow_packages=allow_packages,
            network_disabled=not network,
            timeout_seconds=timeout_seconds,
        )
        self.network = network
        self.max_attempts = max_attempts
        self.currency = currency
        self.graph = self._build_graph()

    # ---------- Nodes ----------

    def generate_code(self, state: AgentState) -> AgentState:
        network_note = (
            "Network access IS available for this task — use requests/urllib as needed."
            if self.network else
            "Network access is DISABLED for this task — do not attempt any HTTP "
            "requests, they will fail with a name resolution error. Work only with "
            "local/generated data."
        )
        currency_note = (
            (
                f"If this task involves scraping, displaying, or reporting monetary prices, "
                f"convert all prices to {self.currency} before saving/displaying them, unless "
                f"the task explicitly asks for a different currency. Use the free, keyless "
                f"exchange rate API at https://api.frankfurter.app/latest?from=XXX&to={self.currency} "
                f"(replace XXX with the source currency code) — fetch the rate ONCE, not per-row, "
                f"then apply it to every price. Label the resulting column clearly (e.g. "
                f"'Price_{self.currency}') and use the correct currency symbol."
            )
            if self.network else
            (
                f"Network is disabled for this task, so currency conversion to {self.currency} "
                f"isn't possible — keep prices in whatever currency the source data uses."
            )
        )
        prompt = (
            f"Write a single, complete, self-contained Python script that accomplishes this task:\n\n"
            f"{state['task']}\n\n"
            f"Rules:\n"
            f"- Output ONLY one ```python code block, nothing else.\n"
            f"- The script must run standalone with `python script.py`.\n"
            f"- Print clear output or save files as needed to prove it worked.\n"
            f"- {network_note}\n"
            f"- {currency_note}\n"
            f"- These libraries are already installed, use them directly: matplotlib, numpy, "
            f"pandas, requests, beautifulsoup4, pillow, openpyxl. Do NOT call pip install or "
            f"attempt to install any package at runtime — it will fail and waste the attempt.\n"
            f"- If matplotlib is used, call plt.savefig(...) to a file. Do not call plt.show() "
            f"since there is no display in the sandbox.\n"
            f"- Do NOT silently catch errors and exit gracefully without completing the task "
            f"(e.g. printing 'file not found' and returning). If a required input file is "
            f"missing, generate reasonable sample/synthetic data instead so the task is still "
            f"genuinely accomplished.\n"
            f"- When using requests to fetch web pages, explicitly set "
            f"`response.encoding = response.apparent_encoding` (or `'utf-8'`) BEFORE reading "
            f"`response.text`. Relying on requests' default guess causes mojibake (garbled "
            f"characters like 'Â£' instead of '£') on pages that don't declare charset cleanly "
            f"in their HTTP headers.\n"
            f"- When following pagination or relative links, use "
            f"`urllib.parse.urljoin(current_page_url, href)` instead of manually concatenating "
            f"strings. Manual concatenation (e.g. `base_url + href`) commonly produces "
            f"duplicated path segments (e.g. '/catalogue/catalogue/page-2.html') that 404 "
            f"silently and cause pagination to stop after the first page. CRITICAL: the base "
            f"argument to urljoin must be the URL of the page the link was found ON — i.e. "
            f"update your 'current page' variable every loop iteration and use THAT as the "
            f"base, never the original starting URL. Relative links are relative to the page "
            f"containing them, not to wherever you started; using a fixed starting URL as the "
            f"base breaks pagination after the second page even though it looks correct.\n"
            f"- Fetch each page URL exactly ONCE. Do not discover the list of pages in one pass "
            f"(e.g. a recursive function that fetches ahead to find all next-page links) and "
            f"then fetch each of those same URLs again in a second pass — that doubles the "
            f"number of HTTP requests and risks hitting the execution timeout on sites with "
            f"many pages. Use a single loop: fetch the current page, extract its data, find its "
            f"next-page link, move to that page, repeat.\n"
        )
        resp = self.client.chat.completions.create(
            model=MODEL,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        code = _extract_code(resp.choices[0].message.content)
        state["code"] = code
        return state

    def execute_code(self, state: AgentState) -> AgentState:
        result = self.sandbox.run(state["code"])
        state["execution"] = result
        state["history"].append({
            "attempt": state["attempt"] + 1,
            "code": state["code"],
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
        })
        state["attempt"] += 1
        return state

    def evaluate(self, state: AgentState) -> AgentState:
        result = state["execution"]

        # Fast path: a crash or timeout is unambiguously a failure, no need
        # to spend a model call confirming it.
        if not result.success:
            state["success"] = False
            state["judge_reason"] = (
                "Timed out." if result.timed_out
                else f"Non-zero exit code ({result.exit_code})."
            )
        else:
            # Exit code 0 doesn't mean the task was actually accomplished — a
            # script can catch its own errors and exit cleanly without doing
            # anything useful. Ask the model to judge intent vs. outcome.
            success, reason = self._judge_success(state["task"], result)
            state["success"] = success
            state["judge_reason"] = reason

        state["history"][-1]["judged_success"] = state["success"]
        state["history"][-1]["judge_reason"] = state["judge_reason"]
        return state

    def _judge_success(self, task: str, result: ExecutionResult) -> tuple:
        if result.files_written:
            previews = "\n\n".join(_file_preview(p) for p in result.files_written)
        else:
            previews = "(no files were written)"

        prompt = (
            f"A script was run to accomplish this task:\n\n{task}\n\n"
            f"It exited with code 0 (no crash). Here is what it produced:\n\n"
            f"STDOUT:\n{result.stdout[:1500] or '(empty)'}\n\n"
            f"STDERR:\n{result.stderr[:1500] or '(empty)'}\n\n"
            f"ACTUAL FILE CONTENTS PRODUCED (this is ground truth — trust this over "
            f"the script's own stdout claims about what it did):\n{previews}\n\n"
            f"Did the script ACTUALLY accomplish the task, not merely exit without crashing "
            f"and not merely print a claim of success? Check the file contents above, not "
            f"just the stdout message. A script that prints 'saved successfully' but whose "
            f"output file is empty, header-only, or missing the requested data has NOT "
            f"accomplished the task. A script that prints an error and gives up has also "
            f"NOT accomplished the task. Also check for mojibake/garbled character encoding "
            f"(e.g. 'Â£' instead of '£', 'Ã©' instead of 'é') in the file contents — this is a "
            f"real data-quality failure, not cosmetic, even though the file otherwise has the "
            f"right shape and the script reported success.\n"
            f"If the task implies bulk/complete data (e.g. 'scrape all pages', 'all products', "
            f"'the full list'), think about whether the row count is actually consistent with "
            f"the source having been fully scraped — but do NOT assume small or round numbers "
            f"are inherently suspicious; some sites genuinely have small datasets. If you "
            f"recognize the target site (e.g. well-known scraping-practice sites like "
            f"books.toscrape.com [~1000 books, 50 pages] or quotes.toscrape.com [100 quotes, "
            f"10 pages]), use your own knowledge of that site's actual size to judge "
            f"completeness. If you don't recognize the site, only flag incompleteness if there "
            f"is concrete evidence in the output (an error message, a stdout claim that "
            f"contradicts the file, or code logic visible in context that looks like it would "
            f"stop early) — not merely because the count seems small to you.\n"
            f"Respond with ONLY a JSON object, nothing else: "
            f'{{"success": true or false, "reason": "one short sentence"}}'
        )
        resp = self.client.chat.completions.create(
            model=MODEL,
            max_tokens=150,
            messages=[{"role": "user", "content": prompt}],
        )
        parsed = _extract_json(resp.choices[0].message.content)
        success = bool(parsed.get("success", False))
        reason = parsed.get("reason", "Judge response could not be parsed; treated as failure.")
        if not parsed:
            success = False
        return success, reason

    def repair(self, state: AgentState) -> AgentState:
        result = state["execution"]

        if result.exit_code != 0 or result.timed_out or result.error:
            # Genuine crash/timeout — the traceback is the useful signal.
            error_context = result.stderr or result.stdout or "Unknown failure"
            if result.timed_out:
                error_context = (
                    f"Execution timed out — the script was still running when the time "
                    f"limit was reached (no crash, just too slow). This is almost always "
                    f"caused by too many sequential network requests. Fix by: (1) making "
                    f"sure each URL is fetched exactly once, not rediscovered-then-refetched "
                    f"in two passes, (2) reusing a single `requests.Session()` across "
                    f"requests instead of creating a new connection each time, (3) reducing "
                    f"per-request timeout/retry overhead. Do NOT simply add sleeps or retries "
                    f"— that makes a slow script slower.\n\n"
                    f"Partial output before timeout:\n{error_context}"
                )
        else:
            # Ran cleanly (exit 0) but the judge determined the task wasn't
            # actually accomplished — the traceback won't help here, the
            # judge's reasoning is the useful signal instead.
            error_context = (
                f"The script ran without crashing (exit code 0) but did NOT actually "
                f"accomplish the task. Assessment: {state.get('judge_reason', 'Task not completed.')}\n\n"
                f"stdout was:\n{result.stdout}\n\n"
                f"Do not silently catch errors or exit gracefully without completing the task — "
                f"fix the underlying issue (e.g. generate sample data if an input file is "
                f"missing) so the script genuinely produces what was asked for."
            )

        prompt = (
            f"The following Python script was run and failed.\n\n"
            f"TASK:\n{state['task']}\n\n"
            f"CODE:\n```python\n{state['code']}\n```\n\n"
            f"ERROR OUTPUT:\n{error_context}\n\n"
            f"Fix the script. Remember: matplotlib, numpy, pandas, requests, beautifulsoup4, "
            f"pillow, and openpyxl are already installed — never add pip install calls or "
            f"subprocess calls to install packages, the sandbox has no network access. If the "
            f"error is a ModuleNotFoundError for a package NOT in that list, rewrite the script "
            f"to avoid needing it. If the issue is garbled/mojibake characters (e.g. 'Â£' "
            f"instead of '£'), set `response.encoding = response.apparent_encoding` before "
            f"reading `response.text`. Output ONLY the corrected, complete ```python code "
            f"block, nothing else."
        )
        resp = self.client.chat.completions.create(
            model=MODEL,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        state["code"] = _extract_code(resp.choices[0].message.content)
        return state

    def finalize(self, state: AgentState) -> AgentState:
        if state["success"]:
            state["final_message"] = (
                f"Success on attempt {state['attempt']}/{state['max_attempts']}."
            )
        else:
            state["final_message"] = (
                f"Stopped after {state['attempt']}/{state['max_attempts']} attempts. "
                f"Reason: {state.get('judge_reason', 'Unknown failure.')}"
            )
        return state

    # ---------- Routing ----------

    def _route_after_evaluate(self, state: AgentState) -> str:
        if state["success"]:
            return "finalize"
        if state["attempt"] >= state["max_attempts"]:
            return "finalize"
        return "repair"

    # ---------- Graph ----------

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("generate_code", self.generate_code)
        g.add_node("execute_code", self.execute_code)
        g.add_node("evaluate", self.evaluate)
        g.add_node("repair", self.repair)
        g.add_node("finalize", self.finalize)

        g.set_entry_point("generate_code")
        g.add_edge("generate_code", "execute_code")
        g.add_edge("execute_code", "evaluate")
        g.add_conditional_edges(
            "evaluate",
            self._route_after_evaluate,
            {"repair": "repair", "finalize": "finalize"},
        )
        g.add_edge("repair", "execute_code")
        g.add_edge("finalize", END)

        return g.compile()

    def run(self, task: str) -> AgentState:
        initial_state: AgentState = {
            "task": task,
            "code": "",
            "execution": None,
            "attempt": 0,
            "max_attempts": self.max_attempts,
            "history": [],
            "success": False,
            "judge_reason": "",
            "final_message": "",
        }
        return self.graph.invoke(initial_state)

    def close(self):
        self.sandbox.close()