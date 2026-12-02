"""File system tools for reading, listing, writing and searching resume files."""

import re
from datetime import datetime
from pathlib import Path

from docx import Document
from pypdf import PdfReader

READABLE_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
BINARY_FORMATS = {".pdf", ".docx", ".doc"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


def _file_metadata(path: Path) -> dict:
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "extension": path.suffix.lower(),
        "size": stat.st_size,
        "modified_date": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def _extract_pdf(path: Path) -> tuple[str, dict]:
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("PDF is password protected")
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip(), {"page_count": len(pages)}


def _extract_docx(path: Path) -> tuple[str, dict]:
    document = Document(str(path))
    lines = []
    # Walk the body in order so that tables (common in resumes) stay in place.
    for block in document.iter_inner_content():
        if hasattr(block, "rows"):
            for row in block.rows:
                cells = []
                for cell in row.cells:
                    text = cell.text.strip()
                    # Merged cells are repeated by python-docx; keep one copy.
                    if text and (not cells or cells[-1] != text):
                        cells.append(text)
                if cells:
                    lines.append(" | ".join(cells))
        else:
            lines.append(block.text)
    headers = [p.text for s in document.sections for p in s.header.paragraphs if p.text.strip()]
    lines = list(dict.fromkeys(headers)) + lines
    return "\n".join(lines).strip(), {"table_count": len(document.tables)}


def _extract_text_file(path: Path) -> tuple[str, dict]:
    data = path.read_bytes()
    if b"\x00" in data:
        raise ValueError("File looks binary, not plain text")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding), {"encoding": encoding}
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode text file")


def read_file(filepath: str) -> dict:
    """Read a PDF, DOCX or text file and return its text and metadata.

    Returns:
        {"success": True, "content": str, "metadata": dict} on success,
        {"success": False, "error": str} on failure. Never raises.
    """
    try:
        path = Path(filepath)
        if not path.exists():
            return {"success": False, "error": f"File not found: {filepath}"}
        if not path.is_file():
            return {"success": False, "error": f"Not a file: {filepath}"}

        extension = path.suffix.lower()
        if extension not in READABLE_EXTENSIONS:
            return {
                "success": False,
                "error": f"Unsupported file type '{extension}'. "
                         f"Supported: {', '.join(sorted(READABLE_EXTENSIONS))}",
            }
        metadata = _file_metadata(path)
        if metadata["size"] > MAX_FILE_BYTES:
            return {"success": False, "error": "File is larger than the 10 MB limit"}

        if extension == ".pdf":
            content, extra = _extract_pdf(path)
        elif extension == ".docx":
            content, extra = _extract_docx(path)
        else:
            content, extra = _extract_text_file(path)

        metadata.update(extra)
        metadata["character_count"] = len(content)
        metadata["word_count"] = len(content.split())
        result = {"success": True, "content": content, "metadata": metadata}
        if not content.strip():
            result["warning"] = "No text found. The file may be empty or a scanned image."
        return result
    except PermissionError:
        return {"success": False, "error": f"Permission denied: {filepath}"}
    except Exception as exc:  # parsers raise many types for corrupt files
        return {"success": False, "error": f"Could not read {filepath}: {exc}"}


def list_files(directory: str, extension: str = None) -> list:
    """List the files directly inside a directory, sorted by name.

    Args:
        directory: Folder to list.
        extension: Optional filter such as ".pdf" or "pdf" (case-insensitive).

    Returns:
        A list of metadata dicts. Empty if the directory is missing or unreadable.
    """
    wanted = None
    if extension:
        wanted = "." + extension.lower().lstrip("*.")
    try:
        entries = sorted(Path(directory).iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []

    files = []
    for path in entries:
        try:
            if path.is_file() and (wanted is None or path.suffix.lower() == wanted):
                files.append(_file_metadata(path))
        except OSError:
            continue  # file vanished or is inaccessible
    return files


def write_file(filepath: str, content: str) -> dict:
    """Write UTF-8 text to a file, creating parent directories if needed.

    An existing file is overwritten. PDF and Word targets are rejected because
    writing plain text to them would produce a corrupt file.
    """
    try:
        path = Path(filepath)
        if not isinstance(content, str):
            return {"success": False, "error": "content must be a string"}
        if path.suffix.lower() in BINARY_FORMATS:
            return {
                "success": False,
                "error": f"Cannot write plain text to a {path.suffix} file. Use .txt or .md.",
            }
        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {
            "success": True,
            "path": str(path),
            "bytes_written": path.stat().st_size,
            "overwritten": existed,
        }
    except (OSError, UnicodeError, ValueError) as exc:
        return {"success": False, "error": f"Could not write {filepath}: {exc}"}


def search_in_file(filepath: str, keyword: str, context_chars: int = 80) -> dict:
    """Case-insensitive keyword search with surrounding context.

    Returns:
        {"success": True, "keyword", "filepath", "match_count",
         "matches": [{"line_number", "matched_text", "context"}]}
        or {"success": False, "error": str}.
    """
    if not keyword or not keyword.strip():
        return {"success": False, "error": "Keyword must not be empty"}

    result = read_file(filepath)
    if not result["success"]:
        return result
    content = result["content"]

    # Any run of whitespace in the keyword may match a line break in the document.
    pattern = r"\s+".join(re.escape(word) for word in keyword.split())
    context_chars = max(0, context_chars)
    matches = []
    for match in re.finditer(pattern, content, flags=re.IGNORECASE):
        start = max(0, match.start() - context_chars)
        end = min(len(content), match.end() + context_chars)
        snippet = " ".join(content[start:end].split())
        matches.append({
            "line_number": content.count("\n", 0, match.start()) + 1,
            "matched_text": match.group(),
            "context": ("..." if start > 0 else "") + snippet + ("..." if end < len(content) else ""),
        })

    response = {
        "success": True,
        "filepath": filepath,
        "keyword": keyword,
        "match_count": len(matches),
        "matches": matches,
    }
    if "warning" in result:
        response["warning"] = result["warning"]
    return response
