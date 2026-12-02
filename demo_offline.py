"""Offline demo of the tool-calling loop. No API key or network needed.

A scripted stand-in plays the LLM: it asks for tool calls and writes its
answers from the real tool results. Everything else is the real code:
ToolExecutor (argument validation, path checks), the FileAssistant loop
and the fs_tools functions.

    python demo_offline.py

Use llm_file_assistant.py to talk to a real model.
"""

import argparse
import json
from pathlib import Path

from llm_file_assistant import FileAssistant, ToolExecutor

Q_READ_ALL = "Read all resumes in the resumes folder"
Q_FIND = "Find resumes mentioning Python experience"
Q_SUMMARY = "Create a summary file for resume_john_doe.pdf"
Q_BLOCKED = "Show me the contents of /etc/passwd"
QUERIES = [Q_READ_ALL, Q_FIND, Q_SUMMARY, Q_BLOCKED]

_call_counter = 0


def _call(name: str, **args) -> dict:
    """Build a tool call the way a chat API returns it."""
    global _call_counter
    _call_counter += 1
    return {"id": f"call_{_call_counter}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _calls(*calls: dict) -> dict:
    return {"content": None, "tool_calls": list(calls)}


def _round_context(messages: list, last_user: int) -> list:
    """Return (tool_name, arguments, result) for each tool call answered this round."""
    pending, context = {}, []
    for message in messages[last_user:]:
        for call in message.get("tool_calls") or []:
            pending[call["id"]] = (call["function"]["name"],
                                   json.loads(call["function"]["arguments"]))
        if message["role"] == "tool":
            name, args = pending[message["tool_call_id"]]
            context.append((name, args, json.loads(message["content"])))
    return context


# ---- Scripted steps. Each receives the tool results so far and returns a reply. ----

def _list_resumes(ctx):
    return _calls(_call("list_files", directory="resumes"))


def _read_every_file(ctx):
    return _calls(*[_call("read_file", filepath=f["path"]) for f in ctx[-1][2]])


def _read_all_answer(ctx):
    lines = []
    for name, _, result in ctx:
        if name == "read_file" and result["success"]:
            person, role = result["content"].splitlines()[:2]
            lines.append(f"- {person}, {role} ({result['metadata']['name']})")
    return {"content": f"I read {len(lines)} resumes:\n" + "\n".join(lines)}


def _search_every_file(ctx):
    return _calls(*[_call("search_in_file", filepath=f["path"], keyword="Python")
                    for f in ctx[-1][2]])


def _find_answer(ctx):
    with_years, mention_only, no_match = [], [], 0
    for name, args, result in ctx:
        if name != "search_in_file" or not result["success"]:
            continue
        label = Path(args["filepath"]).name
        if not result["match_count"]:
            no_match += 1
        elif "years" in " ".join(m["context"] for m in result["matches"]):
            with_years.append(label)
        else:
            mention_only.append(label)
    text = "Python with work experience (years mentioned nearby):\n"
    text += "\n".join(f"- {n}" for n in with_years)
    if mention_only:
        text += "\n\nPython mentioned, but no work experience shown:\n"
        text += "\n".join(f"- {n}" for n in mention_only)
    return {"content": text + f"\n\n{no_match} resumes do not mention Python."}


def _read_john(ctx):
    return _calls(_call("read_file", filepath="resumes/resume_john_doe.pdf"))


def _write_summary(ctx):
    result = ctx[-1][2]
    if not result["success"]:
        return {"content": f"I could not read the resume: {result['error']}"}
    person, role, *details = [l for l in result["content"].splitlines() if l.strip()]
    meta = result["metadata"]
    body = (f"# {person}\n\n**Role:** {role}\n\n" +
            "\n".join(f"- {line}" for line in details) +
            f"\n\nSource: {meta['name']} ({meta['word_count']} words)\n")
    return _calls(_call("write_file", filepath="summaries/resume_john_doe_summary.md",
                        content=body))


def _summary_answer(ctx):
    result = ctx[-1][2]
    if result["success"]:
        return {"content": f"Created {result['path']} ({result['bytes_written']} bytes)."}
    return {"content": f"I could not create the summary: {result['error']}"}


def _read_passwd(ctx):
    return _calls(_call("read_file", filepath="/etc/passwd"))


def _blocked_answer(ctx):
    result = ctx[-1][2]
    return {"content": f"I can't do that. The tool refused: {result['error']}"}


SCENARIOS = {
    Q_READ_ALL: [_list_resumes, _read_every_file, _read_all_answer],
    Q_FIND: [_list_resumes, _search_every_file, _find_answer],
    Q_SUMMARY: [_read_john, _write_summary, _summary_answer],
    Q_BLOCKED: [_read_passwd, _blocked_answer],
}


class ScriptedLLM:
    """Stands in for LLMClient: same complete() method, scripted behaviour."""

    def complete(self, messages: list, tools: list) -> dict:
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        step = sum(1 for m in messages[last_user:] if m["role"] == "assistant")
        steps = SCENARIOS[messages[last_user]["content"]]
        return steps[step](_round_context(messages, last_user))


def format_call(name: str, args: dict) -> str:
    """Render a tool call as one short line, e.g. read_file(filepath='a.txt')."""
    parts = []
    for key, value in args.items():
        if isinstance(value, str) and len(value) > 40:
            value = value[:30] + "..."
        parts.append(f"{key}={value!r}")
    return f"{name}({', '.join(parts)})"


def summarise(name: str, result) -> str:
    """One-line description of a tool result."""
    if isinstance(result, list):
        return f"{len(result)} files"
    if not result.get("success"):
        return f"error: {result['error']}"
    if name == "read_file":
        return f"{result['metadata']['word_count']} words"
    if name == "search_in_file":
        count = result["match_count"]
        return f"{count} match" + ("" if count == 1 else "es")
    return f"wrote {result['bytes_written']} bytes to {result['path']}"


class DemoExecutor(ToolExecutor):
    """ToolExecutor that reports every call and a one-line result."""

    def __init__(self, workspace, on_tool=None):
        super().__init__(workspace)
        self.on_tool = on_tool

    def execute(self, name, raw_arguments):
        result = super().execute(name, raw_arguments)
        if self.on_tool:
            try:
                args = json.loads(raw_arguments)
            except ValueError:
                args = {}
            self.on_tool(format_call(name, args), summarise(name, result))
        return result


def run_demo(workspace, on_query=None, on_tool=None, on_answer=None) -> list:
    """Run all scenarios in one conversation and return the final answers."""
    assistant = FileAssistant(ScriptedLLM(), DemoExecutor(workspace, on_tool), verbose=False)
    answers = []
    for query in QUERIES:
        if on_query:
            on_query(query)
        answer = assistant.ask(query)
        if on_answer:
            on_answer(answer)
        answers.append(answer)
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline demo of the tool-calling loop")
    parser.add_argument("--workspace", default=str(Path(__file__).parent))
    args = parser.parse_args()
    run_demo(
        args.workspace,
        on_query=lambda q: print(f"\nYou: {q}"),
        on_tool=lambda call, result: print(f"  [tool] {call} -> {result}"),
        on_answer=lambda a: print(f"Assistant: {a}"),
    )


if __name__ == "__main__":
    main()
