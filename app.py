"""Streamlit entry point for Scout."""
import json
import os
from pathlib import Path

import streamlit as st

from agent import check_status, gemini_decider, investigate

DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."
MODEL = "gemini-2.5-flash-lite"
CASES = {"calculator": "Calculator", "task_counter": "Task counter", "average": "Average"}

st.set_page_config(page_title="Scout · Bug Detective", page_icon="🔎")
st.title("Scout")
st.caption("BUG DETECTIVE")
st.write("Scout reads a small Python program and runs its classroom tests. "
         "It explains what the results tell you and suggests what to check next.")


def reset():
    for key in ("case", "task", "result", "replay"):
        st.session_state.pop(key, None)


def setting(name, default=""):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except FileNotFoundError:
        return os.environ.get(name, default)


def show_step(step, number, next_step):
    result = step["result"]
    with st.expander(f"{number}. {step['action']}", expanded=True):
        st.text(step["reason"])
        if step["action"] == "inspect_case":
            for rule in result["requirements"]:
                st.text(rule)
            with st.expander("Source and supplied tests"):
                st.code(result["source_code"], language="python")
                st.code(result["test_code"], language="python")
        else:
            st.text(result.get("command", ""))
            st.text(f"Exit status {result.get('exit_code', 'unavailable')}")
            st.code(result["output"], language="text")
        st.caption(next_step)


def show_result(result):
    if "error" in result:
        st.error(result["error"])
    if result["trace"]:
        st.subheader("Activity trace")
    for index, step in enumerate(result["trace"]):
        following = result["trace"][index + 1:index + 2]
        if following:
            next_step = f"Next action · {following[0]['action']}"
        else:
            next_step = "Next · Investigation stopped" if "error" in result else "Next · Report"
        show_step(step, index + 1, next_step)
    if "report" not in result:
        return
    checks = result["checks"]
    st.subheader(f"{CASES[result['case_id']]} investigation")
    st.caption(result["task"])
    st.markdown("**Observed evidence**")
    st.text(result["requirement"])
    st.text(check_status(checks))
    st.code("\n".join(checks["output"].splitlines()[-9:]), language="text")
    st.markdown("**Finding**")
    st.text(result["report"]["finding"])
    st.markdown("**Suggested next step**")
    st.text(result["report"]["next_step"])
    st.markdown("**Limitation**")
    st.text(result["report"]["limitation"])


def clear_result():
    st.session_state.pop("result", None)
    st.session_state.pop("replay", None)


case_id = st.selectbox("Classroom example", list(CASES), format_func=CASES.get, key="case",
                       on_change=clear_result)
task = st.text_area("What should Scout investigate?", DEFAULT_TASK, max_chars=1500, key="task",
                    on_change=clear_result)
run, controls = st.columns([2, 1])
if run.button("Run my buddy", type="primary"):
    st.session_state.pop("replay", None)
    with st.status("Scout is investigating…", expanded=True) as progress:
        model = setting("GEMINI_MODEL", MODEL)
        result = investigate(case_id, task.strip() or DEFAULT_TASK,
                             gemini_decider(setting("GEMINI_API_KEY"), model),
                             lambda step: st.text(f"Received {step['action']} evidence"))
        st.session_state["result"] = result
        progress.update(label="Investigation stopped" if "error" in result else "Investigation complete",
                        state="error" if "error" in result else "complete", expanded=False)
controls.button("Reset", on_click=reset)
if st.button("Replay a saved run"):
    st.session_state.pop("result", None)
    st.session_state["replay"] = True
if st.session_state.get("replay"):
    st.info("Saved replay · Earlier tool results and a human-written walkthrough. "
            "No model call or test execution took place for this replay.")
    show_result(json.loads(Path(__file__).with_name("saved_run.json").read_text()))
else:
    result = st.session_state.get("result")
    if result and (result.get("case_id", case_id) == case_id):
        show_result(result)
