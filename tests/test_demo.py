"""Runs the offline demo end to end against the real tools and sample resumes."""

import pytest

import demo_offline
import make_sample_resumes


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(make_sample_resumes, "FOLDER", tmp_path / "resumes")
    make_sample_resumes.main()
    return tmp_path


def test_demo_scenarios(workspace):
    read_all, find, summary, blocked = demo_offline.run_demo(workspace)

    assert "I read 10 resumes" in read_all
    assert "John Doe, Backend Developer (resume_john_doe.pdf)" in read_all

    with_experience, mention_only = find.split("Python mentioned, but")
    assert "resume_john_doe.pdf" in with_experience
    assert "resume_ravi_kumar.docx" in with_experience  # matches "PYTHON"
    assert "resume_tom_becker.docx" in mention_only
    assert "resume_jane_smith.txt" not in find
    assert "3 resumes do not mention Python" in find

    saved = workspace / "summaries" / "resume_john_doe_summary.md"
    assert "Backend Developer" in saved.read_text()
    assert "Created summaries/resume_john_doe_summary.md" in summary

    assert "Access denied" in blocked
