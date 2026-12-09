"""
md2docx.py - Export the PBL2 report (รายงาน_PBL2.md) to a .docx file.

Handles the markdown features used in the report:
  # / ## / ### headings
  paragraphs with **bold** / *italic* / `inline code`
  - and 1. bullet / numbered lists
  | pipe tables |
  ``` fenced code blocks ```
  image references like `output/eval_baseline.png` are embedded as
  actual pictures in the document.

Run:
    python src/md2docx.py            # from project/ dir
"""
import re
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parents[1]
MD_FILE = ROOT.parent / "รายงาน_PBL2.md"
OUT_FILE = ROOT.parent / "รายงาน_PBL2.docx"

# image ref patterns: `output/x.png` or output/x.png
IMG_RE = re.compile(r"(?:`)?(output/[\w\.\-]+\.(?:png|jpg|jpeg))(?:`)?")

INLINE_RE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)")


def add_runs(par, text, base_bold=False):
    """Add inline-styled runs (bold / italic / code) to a paragraph."""
    for piece in INLINE_RE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            r = par.add_run(piece[2:-2])
            r.bold = True
        elif piece.startswith("`") and piece.endswith("`"):
            r = par.add_run(piece[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            r = par.add_run(piece[1:-1])
            r.italic = True
        else:
            r = par.add_run(piece)
            if base_bold:
                r.bold = True
    return par


def embed_images(par, text):
    """Find image refs in a paragraph and append pictures inline."""
    refs = IMG_RE.findall(text)
    for ref in refs:
        p = ROOT / ref
        if p.exists():
            par.add_run().add_picture(str(p), width=Inches(5.5))
    return [r for r in IMG_RE.split(text) if not IMG_RE.fullmatch(r or "")]


def is_table_line(line: str) -> bool:
    return line.strip().startswith("|") and line.strip().endswith("|")


def table_rows(lines):
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    # drop the |---|---| separator row
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    return rows


def main():
    text = MD_FILE.read_text(encoding="utf-8")
    lines = text.splitlines()
    doc = Document()

    # base font: a Thai-capable font that ships with Windows
    THAI_FONT = "Leelawadee UI"
    style = doc.styles["Normal"]
    style.font.name = THAI_FONT
    style.font.size = Pt(11)
    # set complex-script (Thai) font too so Thai glyphs render properly
    from docx.oxml.ns import qn
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), THAI_FONT)
    rfonts.set(qn("w:hAnsi"), THAI_FONT)
    rfonts.set(qn("w:cs"), THAI_FONT)

    i = 0
    while i < len(lines):
        line = lines[i]

        # fenced code block
        if line.strip().startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            r = p.add_run("\n".join(code))
            r.font.name = "Consolas"
            r.font.size = Pt(9)
            continue

        # table
        if is_table_line(line):
            tbl = []
            while i < len(lines) and is_table_line(lines[i]):
                tbl.append(lines[i])
                i += 1
            rows = table_rows(tbl)
            if rows:
                ncols = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=ncols)
                table.style = "Table Grid"
                for ri, row in enumerate(rows):
                    tcells = table.rows[ri].cells
                    for ci in range(ncols):
                        tc = tcells[ci]
                        val = row[ci] if ci < len(row) else ""
                        tc.text = ""
                        add_runs(tc.paragraphs[0], val)
                        if ri == 0:
                            for rr in tc.paragraphs[0].runs:
                                rr.bold = True
            continue

        # headings
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            h = doc.add_heading(level=level)
            add_runs(h, m.group(2))
            i += 1
            continue

        # horizontal rule
        if line.strip() == "---":
            i += 1
            continue

        # bullet / numbered list
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if m:
            indent, _marker, content = m.group(1), m.group(2), m.group(3)
            style_name = "List Bullet" if _marker in "-*" else "List Number"
            p = doc.add_paragraph(style=style_name)
            p.paragraph_format.left_indent = Inches(0.25 + 0.25 * len(indent) / 4)
            clean = IMG_RE.sub("", content).strip()
            if clean:
                add_runs(p, clean)
            for ref in IMG_RE.findall(content):
                pic = ROOT / ref
                if pic.exists():
                    p.add_run().add_picture(str(pic), width=Inches(5.5))
            i += 1
            continue

        # blank line
        if not line.strip():
            i += 1
            continue

        # normal paragraph (may contain image refs)
        p = doc.add_paragraph()
        clean = IMG_RE.sub("", line).strip()
        if clean:
            add_runs(p, clean)
        refs = IMG_RE.findall(line)
        for ref in refs:
            pic = ROOT / ref
            if pic.exists():
                p.add_run().add_picture(str(pic), width=Inches(5.5))
        i += 1

    doc.save(str(OUT_FILE))
    print(f"saved -> {OUT_FILE.parent.name}/report_PBL2.docx ({OUT_FILE.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
