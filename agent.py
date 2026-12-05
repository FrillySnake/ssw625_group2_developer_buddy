"""Bounded controller for Scout's model-selected tools."""
import json
import re
from pathlib import Path

from tools import CASES, TOOL_DESCRIPTIONS, inspect_case, run_checks

PROMPT = Path(__file__).with_name("system_prompt.txt").read_text()
TOOLS = {"inspect_case": inspect_case, "run_checks": run_checks}
MAX_TOOLS = 4
MAX_CALLS = 5


def check_status(result):
    output = result.get("output", "")
    if result.get("exit_code") == 0 and re.search(r"\b\d+ passed\b", output):
        return "Supplied checks passed"
    if result.get("exit_code") == 1 and re.search(r"\b\d+ failed\b", output):
        return "Supplied checks failed"
    if result.get("status") == "timeout":
        return "Test run timed out"
    return "Test run did not establish pass or failure"


def investigate(case_id, task, decide, on_step=lambda step: None):
    if not isinstance(case_id, str) or case_id not in CASES:
        return {"error": "Choose a bundled classroom case.", "trace": []}
    trace = []
    evidence = {}
    feedback = ""
    for call in range(MAX_CALLS):
        try:
            raw = decide(PROMPT, {
                "case_id": case_id, "task": task, "tools": TOOL_DESCRIPTIONS,
                "observations": trace, "feedback": feedback,
                "model_calls_left_after_this": MAX_CALLS - call - 1,
            })
        except ModelUnavailable as exc:
            return {"error": str(exc), "trace": trace}
        try:
            action = json.loads(raw)
        except (ValueError, TypeError):
            action = {}
        if not isinstance(action, dict):
            action = {}
        name = action.get("action")
        if name == "final":
            fields = ("finding", "next_step", "limitation")
            index = action.get("requirement_index")
            if (evidence.keys() == TOOLS.keys()
                    and type(index) is int
                    and 1 <= index <= len(evidence["inspect_case"]["requirements"])
                    and all(isinstance(action.get(key), str)
                            and 0 < len(action[key].strip()) <= 800 for key in fields)):
                return {"case_id": case_id, "task": task, "trace": trace,
                        "requirement": evidence["inspect_case"]["requirements"][index - 1],
                        "checks": evidence["run_checks"],
                        "report": {key: action[key].strip() for key in fields}}
            feedback = "Read both tool results and return all required final fields."
            continue
        reason = action.get("reason")
        if (not isinstance(name, str) or name not in TOOLS
                or action.get("case_id") != case_id
                or not isinstance(reason, str) or not reason.strip()
                or len(reason) > 240):
            feedback = "Invalid action. Use a listed tool, the selected case ID, and a brief reason."
            continue
        if name in evidence or len(trace) >= MAX_TOOLS or call == MAX_CALLS - 1:
            feedback = "Use only missing tools and reserve a model call for the final report."
            continue
        try:
            result = TOOLS[name](case_id)
        except OSError:
            if name == "inspect_case":
                return {"error": "The bundled files could not be read.", "trace": trace}
            result = {"case_id": case_id, "status": "runner_error",
                      "output": "The test process could not start."}
        if name == "run_checks":
            result = {**result, "observed_status": check_status(result)}
        evidence[name] = result
        step = {"action": name, "reason": reason.strip(), "result": result}
        trace.append(step)
        on_step(step)
        feedback = ""
    return {"error": "Scout ran out of steps before producing a valid report. Try a fresh run.",
            "trace": trace}


class ModelUnavailable(Exception):
    """A visitor-safe description of a model connection problem."""


def gemini_decider(api_key, model):
    from google import genai
    from google.genai import errors, types
    import httpx

    def decide(prompt, state):
        if not api_key:
            raise ModelUnavailable("Live model access is unconfigured. You can replay a saved run below.")
        try:
            with genai.Client(api_key=api_key, http_options=types.HttpOptions(
                timeout=15000, retry_options=types.HttpRetryOptions(attempts=1)
            )) as client:
                response = client.models.generate_content(
                    model=model, contents=json.dumps(state),
                    config=types.GenerateContentConfig(
                        system_instruction=prompt, response_mime_type="application/json",
                        max_output_tokens=768,
                        thinking_config=types.ThinkingConfig(thinking_level="low"),
                    ),
                )
            return response.text
        except errors.APIError as exc:
            if exc.code == 429:
                raise ModelUnavailable("The model quota was reached. Try later or open the saved replay.") from None
            raise ModelUnavailable(f"The model service rejected the request or is unavailable. Try the saved replay. Error: {exc.code}, message: {exc.message}") from exc
        except (httpx.TransportError, TimeoutError):
            raise ModelUnavailable("The model service could not be reached or timed out. Try the saved replay.") from None

    return decide
