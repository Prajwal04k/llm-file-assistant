"""Tests the tool-calling loop against a local fake API, so no key is needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_file_assistant import FileAssistant, LLMClient, ToolExecutor


def call(name, call_id="c1", **args):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def fake_api():
    replies, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, message = replies.pop(0)
            body = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(status)
            self.send_header("retry-after", "0")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = LLMClient("test", f"http://127.0.0.1:{server.server_port}/v1", "fake")
    yield client, replies, requests
    server.shutdown()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def test_full_tool_loop(tmp_path, fake_api):
    client, replies, requests = fake_api
    (tmp_path / "resumes").mkdir()
    (tmp_path / "resumes" / "a.txt").write_text("Python developer")
    replies.extend([
        (429, {}),  # rate limited once, then retried
        (200, {"content": None, "tool_calls": [call("list_files", directory="resumes")]}),
        (200, {"content": None, "tool_calls": [
            call("search_in_file", "c2", filepath="resumes/a.txt", keyword="python"),
            call("write_file", "c3", filepath="summaries/a.md", content="Summary")]}),
        (200, {"content": "Done"}),
    ])
    assistant = FileAssistant(client, ToolExecutor(tmp_path), verbose=False)
    assert assistant.ask("Summarise") == "Done"
    assert (tmp_path / "summaries" / "a.md").read_text() == "Summary"
    results = [m for m in requests[-1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["c1", "c2", "c3"]
    assert json.loads(results[1]["content"])["match_count"] == 1


def test_api_error_keeps_history_clean(tmp_path, fake_api):
    client, replies, _ = fake_api
    replies.append((401, {}))
    assistant = FileAssistant(client, ToolExecutor(tmp_path), verbose=False)
    with pytest.raises(RuntimeError, match="401"):
        assistant.ask("hi")
    assert len(assistant.messages) == 1


@pytest.mark.parametrize("name,arguments", [
    ("read_file", '{"filepath": "../secret.txt"}'),
    ("read_file", '{"filepath": "/etc/passwd"}'),
    ("write_file", '{"filepath": "resumes/a.txt", "content": "x"}'),
    ("write_file", '{"filepath": "summaries/../x.txt", "content": "x"}'),
    ("read_file", "not json"),
    ("read_file", "{}"),
    ("read_file", '{"filepath": 5}'),
    ("delete_file", "{}"),
])
def test_unsafe_or_invalid_calls_rejected(tmp_path, name, arguments):
    assert ToolExecutor(tmp_path).execute(name, arguments)["success"] is False


def test_long_content_is_paged(tmp_path):
    (tmp_path / "long.txt").write_text("a" * 7000)
    executor = ToolExecutor(tmp_path)
    first = executor.execute("read_file", '{"filepath": "long.txt"}')
    assert first["next_offset"] == 6000
    rest = executor.execute("read_file", '{"filepath": "long.txt", "offset": 6000}')
    assert len(rest["content"]) == 1000 and "truncated" not in rest
