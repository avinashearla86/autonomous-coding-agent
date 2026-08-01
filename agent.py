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


class CodingAgent:
    def __init__(self, max_attempts: int = MAX_ATTEMPTS, allow_packages=None):
        self.client = Groq()  # reads GROQ_API_KEY from env
        self.sandbox = DockerSandbox(allow_packages=allow_packages)
        self.max_attempts = max_attempts
        self.graph = self._build_graph()

    # ---------- Nodes ----------

    def generate_code(self, state: AgentState) -> AgentState:
        prompt = (
            f"Write a single, complete, self-contained Python script that accomplishes this task:\n\n"
            f"{state['task']}\n\n"
            f"Rules:\n"
            f"- Output ONLY one ```python code block, nothing else.\n"
            f"- The script must run standalone with `python script.py`.\n"
            f"- Print clear output or save files as needed to prove it worked.\n"
            f"- Do not access the network unless explicitly required by the task.\n"
            f"- These libraries are already installed, use them directly: matplotlib, numpy, "
            f"pandas, requests, beautifulsoup4, pillow, openpyxl. Do NOT call pip install or "
            f"attempt to install any package at runtime — it will fail and waste the attempt.\n"
            f"- If matplotlib is used, call plt.savefig(...) to a file. Do not call plt.show() "
            f"since there is no display in the sandbox.\n"
            f"- Do NOT silently catch errors and exit gracefully without completing the task "
            f"(e.g. printing 'file not found' and returning). If a required input file is "
            f"missing, generate reasonable sample/synthetic data instead so the task is still "
            f"genuinely accomplished.\n"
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
        prompt = (
            f"A script was run to accomplish this task:\n\n{task}\n\n"
            f"It exited with code 0 (no crash). Here is what it produced:\n\n"
            f"STDOUT:\n{result.stdout[:1500] or '(empty)'}\n\n"
            f"STDERR:\n{result.stderr[:1500] or '(empty)'}\n\n"
            f"FILES WRITTEN: {result.files_written or 'none'}\n\n"
            f"Did the script ACTUALLY accomplish the task, not merely exit without crashing? "
            f"A script that prints an error message and gives up (e.g. 'file not found') "
            f"without producing the requested output has NOT accomplished the task.\n"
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
                error_context = f"Execution timed out after the allowed limit.\n{error_context}"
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
            f"to avoid needing it. Output ONLY the corrected, complete ```python code block, "
            f"nothing else."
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