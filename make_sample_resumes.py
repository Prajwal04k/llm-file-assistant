"""Generate ten fictional sample resumes in PDF, DOCX and TXT formats.

All people and employers are invented. Run `python make_sample_resumes.py` to
(re)create the files in the resumes/ folder.
"""

from pathlib import Path

from docx import Document
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

FOLDER = Path(__file__).parent / "resumes"

# file name -> (text lines, optional table rows; the table is used for DOCX only)
RESUMES = {
    "resume_john_doe.pdf": ([
        "John Doe", "Backend Developer",
        "Experience: 3 years building REST APIs with Python and Flask at Example Corp.",
        "Skills: Python, Flask, MySQL, Git, pytest",
        "Education: B.Tech in Computer Science"], None),
    "resume_jane_smith.txt": ([
        "Jane Smith", "Frontend Developer",
        "Experience: 4 years building web interfaces with React and TypeScript at Sample Labs.",
        "Skills: JavaScript, TypeScript, React, CSS",
        "Education: B.Sc in Information Technology"], None),
    "resume_ravi_kumar.docx": ([
        "Ravi Kumar", "Data Analyst",
        "Experience: 2 years creating reports using SQL and PYTHON (pandas) at Demo Analytics.",
        "Education: B.E. in Electronics"], [("Skills", "SQL, Python, Excel")]),
    "resume_priya_sharma.pdf": ([
        "Priya Sharma", "Data Scientist",
        "Experience: 3 years building machine learning models in Python with pandas and "
        "scikit-learn at Insight Analytics.",
        "Skills: Python, pandas, scikit-learn, SQL, Tableau",
        "Education: M.Sc in Statistics"], None),
    "resume_alex_johnson.txt": ([
        "Alex Johnson", "DevOps Engineer",
        "Experience: 5 years automating deployments with Python scripting, Kubernetes and "
        "AWS at Cloudware Ltd.",
        "Skills: Docker, Kubernetes, AWS, Terraform, Bash",
        "Education: B.Sc in Computer Networks"], None),
    "resume_maria_garcia.docx": ([
        "Maria Garcia", "Java Developer",
        "Experience: 6 years developing enterprise services with Java and Spring Boot at "
        "Northwind Systems.",
        "Education: B.Eng in Software Engineering"], [("Skills", "Java, Spring Boot, Oracle, Maven")]),
    "resume_chen_wei.pdf": ([
        "Chen Wei", "Machine Learning Engineer",
        "Experience: 4 years training and deploying NLP models with Python and PyTorch at "
        "Example AI.",
        "Skills: Python, PyTorch, Hugging Face, Docker",
        "Education: M.S. in Computer Science"], None),
    "resume_fatima_khan.txt": ([
        "Fatima Khan", "QA Engineer",
        "Experience: 4 years writing automated tests with Selenium and Python at Testify Inc.",
        "Skills: Selenium, pytest, Python, Jenkins",
        "Education: B.Tech in Information Technology"], None),
    "resume_tom_becker.docx": ([
        "Tom Becker", "Junior Developer",
        "Experience: none yet (final-year graduate).",
        "Projects: Built a library management app in Python and a weather dashboard with "
        "HTML and CSS.",
        "Education: B.Sc in Computer Science, 2026"], [("Skills", "Python, C, HTML, Git")]),
    "resume_sara_lee.txt": ([
        "Sara Lee", "Product Manager",
        "Experience: 5 years leading product teams and writing requirements at Brightpath.",
        "Skills: Roadmapping, SQL, Jira, Stakeholder management",
        "Education: MBA"], None),
}


def _write_pdf(path: Path, lines: list, table) -> None:
    styles = getSampleStyleSheet()
    SimpleDocTemplate(str(path)).build([Paragraph(line, styles["Normal"]) for line in lines])


def _write_docx(path: Path, lines: list, table) -> None:
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    if table:
        grid = document.add_table(rows=len(table), cols=2)
        for row, values in zip(grid.rows, table):
            row.cells[0].text, row.cells[1].text = values
    document.save(str(path))


def _write_txt(path: Path, lines: list, table) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


WRITERS = {".pdf": _write_pdf, ".docx": _write_docx, ".txt": _write_txt}


def main() -> None:
    FOLDER.mkdir(exist_ok=True)
    for name, (lines, table) in RESUMES.items():
        WRITERS[Path(name).suffix](FOLDER / name, lines, table)
    print(f"{len(RESUMES)} sample resumes written to {FOLDER}")


if __name__ == "__main__":
    main()
