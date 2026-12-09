"""Apply final guide-compliance corrections to the formatted PBL2 report."""
from copy import deepcopy
from pathlib import Path
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
REPORT = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else next(p for p in ROOT.glob("*PBL2.docx") if ".backup" not in p.name)
)
FONT = "TH Sarabun New"


def set_run_font(run, size=16, bold=None):
    run.font.name = FONT
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.get_or_add_rFonts()
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{key}"), FONT)
    if bold is not None:
        run.bold = bold


def set_style_font(style, size=16, bold=None):
    style.font.name = FONT
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.get_or_add_rFonts()
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{key}"), FONT)


def add_field(paragraph, instruction, text="1"):
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    value = OxmlElement("w:t")
    value.text = text
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run = paragraph.add_run()
    run._r.extend((begin, instr, separate, value, end))
    set_run_font(run)


def set_page_start(section, number=1):
    node = section._sectPr.find(qn("w:pgNumType"))
    if node is None:
        node = OxmlElement("w:pgNumType")
        section._sectPr.append(node)
    node.set(qn("w:start"), str(number))


def configure_numbered_header(section, brackets=False):
    section.different_first_page_header_footer = True
    section.header.is_linked_to_previous = False
    section.first_page_header.is_linked_to_previous = False
    p = section.header.paragraphs[0]
    p.clear()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if brackets:
        r = p.add_run("(")
        set_run_font(r)
    add_field(p, " PAGE ", "1")
    if brackets:
        r = p.add_run(")")
        set_run_font(r)


def detach_header_references(section):
    """Remove copied header links before giving a section its own header."""
    for ref in list(section._sectPr.findall(qn("w:headerReference"))):
        section._sectPr.remove(ref)


def add_preface_section_break(doc):
    """Separate cover/title pages from prefatory pages for page numbering."""
    if len(doc.sections) != 2:
        return
    preface_index = next(i for i, p in enumerate(doc.paragraphs) if p.text == "คำนำ")
    year_page = doc.paragraphs[preface_index - 1]
    break_p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    sect_pr = deepcopy(doc.sections[0]._sectPr)
    type_node = sect_pr.find(qn("w:type"))
    if type_node is None:
        type_node = OxmlElement("w:type")
        sect_pr.append(type_node)
    type_node.set(qn("w:val"), "nextPage")
    ppr.append(sect_pr)
    break_p.append(ppr)
    year_page._p.addnext(break_p)
    # The section break itself starts the next page, so the former explicit
    # page break would otherwise insert one blank page before the preface.
    doc.paragraphs[preface_index].paragraph_format.page_break_before = False


def main():
    doc = Document(REPORT)
    add_preface_section_break(doc)
    doc.save(REPORT)
    doc = Document(REPORT)

    # Section 0: cover/blank/title page; section 1: preface, TOC and lists;
    # section 2: main body.  The guide uses parenthesised Arabic numerals for
    # the second section and plain Arabic numerals for the body.
    cover, prelim, body = doc.sections
    detach_header_references(prelim)
    prelim.header.is_linked_to_previous = False
    configure_numbered_header(prelim, brackets=True)
    set_page_start(prelim, 1)
    configure_numbered_header(body, brackets=False)
    set_page_start(body, 1)
    # Detach this after the later sections have created their own headers;
    # otherwise python-docx may make the cover inherit the preliminary header.
    cover.header.is_linked_to_previous = False
    cover.header.paragraphs[0].clear()

    for section in doc.sections:
        section.top_margin = Inches(1.5)
        section.left_margin = Inches(1.5)
        section.right_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.header_distance = Inches(1.0)

    # The guide specifies 16 pt for report text; bring captions and tables up
    # to the same size as ordinary content.
    set_style_font(doc.styles["Normal"], 16, False)
    set_style_font(doc.styles["Heading 1"], 18, True)
    set_style_font(doc.styles["Heading 2"], 16, True)
    set_style_font(doc.styles["Heading 3"], 16, True)
    set_style_font(doc.styles["Caption"], 16, False)
    formal_front_titles = {
        "การจำแนกประเภทดอกไม้ด้วยโมเดล Deep Learning",
        "คำนำ",
        "สารบัญ",
        "รายการตาราง",
        "รายการภาพประกอบ",
    }
    for paragraph in doc.paragraphs:
        is_front_title = paragraph.text in formal_front_titles
        size = 18 if paragraph.style.name == "Heading 1" or is_front_title else 16
        for run in paragraph.runs:
            set_run_font(run, size, True if is_front_title else None)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        set_run_font(run, 16)

    doc.save(REPORT)
    print("Applied final layout corrections.")


if __name__ == "__main__":
    main()
