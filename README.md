# LLM File Assistant

An assistant that uses LLM tool calling to read, list, search and summarise resume files
(PDF, DOCX and TXT). The model decides which tool to call; the Python code validates the
request, runs the tool and sends the result back.

**Demo video:** `demo/demo_video.mp4` (2 min 23 s). It was recorded from `demo_offline.py`,
which replaces the LLM with scripted replies but runs the real tools, safety checks and
tool-calling loop. See [Recording a demo with a real model](#recording-a-demo-with-a-real-model).

## Project structure

| File | Purpose |
|---|---|
| `fs_tools.py` | Part A: `read_file`, `list_files`, `write_file`, `search_in_file` |
| `llm_file_assistant.py` | Part B: tool schemas, argument checks, tool-calling loop, command line |
| `demo_offline.py` | Runs the whole flow without an API key (scripted model, real tools) |
| `make_sample_resumes.py` | Regenerates the 10 fictional resumes in `resumes/` |
| `resumes/` | Sample data: 3 PDF, 3 DOCX, 4 TXT files |
| `tests/` | 28 tests; none need an API key |
| `demo/demo_video.mp4` | Demo video |

## Setup

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Put your key in `.env` as `LLM_API_KEY=...`. The default provider is Groq
(create a key at https://console.groq.com). Any OpenAI-compatible API that supports
tool calling works: set `LLM_BASE_URL` and `LLM_MODEL` in `.env`. For OpenAI, use
`https://api.openai.com/v1` and a current model name. If you get a model error, check the
provider's current model list, because model names change.

## Usage

```bash
python llm_file_assistant.py "Read all resumes in the resumes folder"
python llm_file_assistant.py "Find resumes mentioning Python experience"
python llm_file_assistant.py "Create a summary file for resume_john_doe.pdf"
python llm_file_assistant.py            # interactive mode, type 'exit' to quit
```

Each tool call is printed to the terminal; add `--quiet` to hide them. Summaries are saved
in `summaries/`.

No API key yet? Run `python demo_offline.py` to see the same flow with a scripted model.

## The four tools (`fs_tools.py`)

| Function | Returns |
|---|---|
| `read_file(filepath)` | `{"success", "content", "metadata"}`; metadata has name, size, modified date, word count, and page count (PDF) |
| `list_files(directory, extension=None)` | List of `{"name", "path", "size", "modified_date", ...}`; `extension` may be `.pdf`, `pdf` or `PDF` |
| `write_file(filepath, content)` | `{"success", "path", "bytes_written", "overwritten"}`; creates missing folders |
| `search_in_file(filepath, keyword)` | `{"success", "match_count", "matches": [{"line_number", "matched_text", "context"}]}`; case-insensitive |

Failures come back as `{"success": False, "error": "..."}` instead of exceptions. Handled
cases include a missing file, an unsupported type, a corrupt or password-protected PDF, a
binary file named `.txt`, an empty keyword, and writing to `.pdf` or `.docx` (which would
create a corrupt file).

## How tool calling works

1. The question and the JSON schemas of the four tools are sent to the model.
2. The model replies with the tool calls it wants (names and JSON arguments).
3. `ToolExecutor` checks the arguments against the schema and the path rules, then runs
   the matching function from `fs_tools.py`.
4. The results are sent back as `tool` messages.
5. Steps 2-4 repeat (up to 10 rounds) until the model answers in plain text.

## Design decisions

- The model can only reach files inside the project folder and can only write inside
  `summaries/`, so it cannot overwrite resumes or code. Hidden files such as `.env` are
  not listed.
- Resume text is treated as data. The system prompt tells the model to ignore any
  instructions written inside files.
- `read_file` sends text in blocks of 6000 characters and `search_in_file` returns at most
  10 matches per file (the true count is still reported), to limit token use.
- API calls retry on rate limits and server errors, and failed requests do not leave a
  broken conversation history.

## Sample data

All people and employers are fictional. The set is designed for the three example queries.

| File | Role | Mentions Python? |
|---|---|---|
| `resume_john_doe.pdf` | Backend Developer | Yes, 3 years |
| `resume_priya_sharma.pdf` | Data Scientist | Yes, 3 years |
| `resume_chen_wei.pdf` | Machine Learning Engineer | Yes, 4 years |
| `resume_ravi_kumar.docx` | Data Analyst | Yes, 2 years (written as PYTHON, and in a table) |
| `resume_tom_becker.docx` | Junior Developer | Projects only, no work experience |
| `resume_maria_garcia.docx` | Java Developer | No |
| `resume_alex_johnson.txt` | DevOps Engineer | Yes, scripting, 5 years |
| `resume_fatima_khan.txt` | QA Engineer | Yes, test automation, 4 years |
| `resume_jane_smith.txt` | Frontend Developer | No |
| `resume_sara_lee.txt` | Product Manager | No |

## Tests

```bash
pytest
```

The tests cover all four tools (all three formats, bad files, edge cases), the tool-calling
loop against a local fake API (including a retry after a rate limit), path-escape attempts,
and the offline demo.

## Recording a demo with a real model

For a recording that uses a live model, set `LLM_API_KEY`, start screen recording, and run
the three example queries in interactive mode (`python llm_file_assistant.py`). Suggested
2-3 minute outline:

1. Show `resumes/` and the four functions in `fs_tools.py` (30 s).
2. "Read all resumes in the resumes folder": point out the `[tool]` lines (30 s).
3. "Find resumes mentioning Python experience": explain that the model chose
   `search_in_file` itself (40 s).
4. "Create a summary file for resume_john_doe.pdf": open `summaries/` to show the file (30 s).
5. Ask for `/etc/passwd` to show the path check refusing it (20 s).

## Limitations

- Scanned (image-only) PDFs need OCR, which is not included.
- Search matches keywords only, not meaning.
- `list_files` is not recursive.
- Resume text is sent to the LLM provider. Do not use real personal data without consent.
