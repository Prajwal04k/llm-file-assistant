import pytest
from docx import Document

import fs_tools
import make_sample_resumes


@pytest.fixture
def resumes(tmp_path, monkeypatch):
    folder = tmp_path / "resumes"
    monkeypatch.setattr(make_sample_resumes, "FOLDER", folder)
    make_sample_resumes.main()
    return folder


@pytest.mark.parametrize("name,expected", [
    ("resume_john_doe.pdf", "John Doe"),
    ("resume_jane_smith.txt", "Jane Smith"),
    ("resume_ravi_kumar.docx", "SQL, Python, Excel"),  # table text
])
def test_read_formats(resumes, name, expected):
    result = fs_tools.read_file(str(resumes / name))
    assert result["success"]
    assert expected in result["content"]
    assert result["metadata"]["size"] > 0


@pytest.mark.parametrize("name,data", [
    ("bad.pdf", b"not a pdf"), ("bad.docx", b"not a docx"),
    ("bad.txt", b"\x00\x01"), ("image.png", b"png"),
])
def test_read_bad_files(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    result = fs_tools.read_file(str(tmp_path / name))
    assert result["success"] is False and result["error"]


def test_read_missing_and_directory(tmp_path):
    assert not fs_tools.read_file(str(tmp_path / "none.txt"))["success"]
    assert not fs_tools.read_file(str(tmp_path))["success"]


def test_read_empty_docx_warns(tmp_path):
    Document().save(str(tmp_path / "empty.docx"))
    assert "warning" in fs_tools.read_file(str(tmp_path / "empty.docx"))


def test_list_files_and_filter(resumes):
    assert len(fs_tools.list_files(str(resumes))) == 10
    for extension in (".pdf", "PDF", "*.pdf"):
        files = fs_tools.list_files(str(resumes), extension)
        assert [f["name"] for f in files] == ["resume_chen_wei.pdf", "resume_john_doe.pdf", "resume_priya_sharma.pdf"]
        assert {"name", "size", "modified_date"} <= files[0].keys()
    assert fs_tools.list_files(str(resumes / "missing")) == []


def test_write_creates_directories(tmp_path):
    target = tmp_path / "a" / "b" / "out.txt"
    result = fs_tools.write_file(str(target), "hello")
    assert result["success"] and not result["overwritten"]
    assert target.read_text() == "hello"
    assert fs_tools.write_file(str(target), "again")["overwritten"]


def test_write_failures(tmp_path):
    assert not fs_tools.write_file(str(tmp_path), "x")["success"]
    assert not fs_tools.write_file(str(tmp_path / "a.pdf"), "x")["success"]


def test_search_case_insensitive(resumes):
    result = fs_tools.search_in_file(str(resumes / "resume_ravi_kumar.docx"), "python")
    assert result["match_count"] == 2
    assert result["matches"][0]["matched_text"] == "PYTHON"
    assert "SQL" in result["matches"][0]["context"]


def test_search_edge_cases(tmp_path):
    path = tmp_path / "r.txt"
    path.write_text("C++ developer\nmachine\nlearning")
    assert fs_tools.search_in_file(str(path), "c++")["match_count"] == 1
    assert fs_tools.search_in_file(str(path), "machine learning")["matches"][0]["line_number"] == 2
    assert fs_tools.search_in_file(str(path), "java")["match_count"] == 0
    assert not fs_tools.search_in_file(str(path), "  ")["success"]


def test_every_sample_resume_is_readable(resumes):
    for entry in fs_tools.list_files(str(resumes)):
        result = fs_tools.read_file(entry["path"])
        assert result["success"], entry["name"]
        first_line = result["content"].splitlines()[0]
        assert first_line.lower().replace(" ", "_") in entry["name"]


def test_python_search_across_samples(resumes):
    hits = [f["name"] for f in fs_tools.list_files(str(resumes))
            if fs_tools.search_in_file(f["path"], "python")["match_count"]]
    assert len(hits) == 7
    assert "resume_jane_smith.txt" not in hits
