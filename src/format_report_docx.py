"""Format the existing PBL2 report to the supplied academic-report guide.

The source document carries the report's text, tables, and figures.  This
script preserves those assets while applying the required page geometry,
typography, captions, front matter, TOC fields, and page numbering.
"""
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[2]
SOURCE = next(p for p in ROOT.glob("*PBL2.docx") if ".backup" not in p.name)
BACKUP = SOURCE.with_name(SOURCE.stem + ".backup-original.docx")

FONT = "TH Sarabun New"
BODY_PT = 16


def set_run_font(run, size=BODY_PT, bold=None):
    run.font.name = FONT
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    run._element.rPr.rFonts.set(qn("w:cs"), FONT)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_style_font(style, size=BODY_PT, bold=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.get_or_add_rFonts()
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{key}"), FONT)


def shade(cell, fill="D9EAF7"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_field(paragraph, instruction, placeholder=""):
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run = paragraph.add_run()
    run._r.extend((begin, instr, separate, text, end))
    set_run_font(run)


def insert_before(target, text="", style=None):
    para = target.insert_paragraph_before(text, style=style)
    return para


def centered(target, text, size=BODY_PT, bold=False, before=0, after=0):
    p = insert_before(target)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text)
    set_run_font(r, size, bold)
    return p


def body_para(target, text="", indent=True):
    p = insert_before(target)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.5) if indent else None
    p.paragraph_format.line_spacing = 1.0
    p.add_run(text)
    for r in p.runs:
        set_run_font(r)
    return p


def page_break_before(paragraph):
    paragraph.paragraph_format.page_break_before = True


def add_caption_before(table, label, title):
    p = OxmlElement("w:p")
    table._tbl.addprevious(p)
    para = Paragraph(p, table._parent)
    para.style = "Caption"
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = para.add_run(label + " ")
    set_run_font(r, 14, True)
    add_field(para, f" SEQ {label} \\* ARABIC ", "1")
    r = para.add_run("  " + title)
    set_run_font(r, 14)


def add_caption_after(paragraph, label, title):
    p = OxmlElement("w:p")
    paragraph._p.addnext(p)
    para = Paragraph(p, paragraph._parent)
    para.style = "Caption"
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = para.add_run(label + " ")
    set_run_font(r, 14, True)
    add_field(para, f" SEQ {label} \\* ARABIC ", "1")
    r = para.add_run("  " + title)
    set_run_font(r, 14)


def set_page_number_start(section, start=1):
    sect_pr = section._sectPr
    node = sect_pr.find(qn("w:pgNumType"))
    if node is None:
        node = OxmlElement("w:pgNumType")
        sect_pr.append(node)
    node.set(qn("w:start"), str(start))


def add_page_number(header):
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.space_after = Pt(0)
    add_field(p, " PAGE ", "1")


def configure_section(section):
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(1.5)
    section.left_margin = Inches(1.5)
    section.right_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.header_distance = Inches(1.0)
    section.footer_distance = Inches(0.5)


def main():
    if not BACKUP.exists():
        BACKUP.write_bytes(SOURCE.read_bytes())
    doc = Document(SOURCE)

    # Drop only the old title metadata; it is replaced by proper cover pages.
    for index in (4, 3, 2, 1):
        element = doc.paragraphs[index]._element
        element.getparent().remove(element)

    # The report title remains the first paragraph of the main text.
    first = doc.paragraphs[0]

    # Base styles and paragraph treatment prescribed in the guide.
    normal = doc.styles["Normal"]
    set_style_font(normal)
    normal.paragraph_format.line_spacing = 1.0
    normal.paragraph_format.first_line_indent = Inches(0.5)
    normal.paragraph_format.space_after = Pt(0)
    set_style_font(doc.styles["Heading 1"], 18, True)
    set_style_font(doc.styles["Heading 2"], 16, True)
    set_style_font(doc.styles["Heading 3"], 16, True)
    set_style_font(doc.styles["Caption"], 14, False)
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        st = doc.styles[name]
        st.paragraph_format.line_spacing = 1.0
        st.paragraph_format.space_before = Pt(12)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.keep_with_next = True
    doc.styles["Heading 1"].paragraph_format.first_line_indent = None
    doc.styles["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.styles["Heading 2"].paragraph_format.first_line_indent = None
    doc.styles["Heading 2"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.styles["Heading 3"].paragraph_format.first_line_indent = Inches(0.5)
    doc.styles["Heading 3"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    for para in doc.paragraphs:
        if para.style.name == "Normal":
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in para.runs:
            # Keep code readable but still make every body run Thai-compatible.
            set_run_font(run, 12 if "class " in para.text or "def " in para.text else BODY_PT)
    for table in doc.tables:
        table.style = "Table Grid"
        for row_index, row in enumerate(table.rows):
            for cell in row.cells:
                if row_index == 0:
                    shade(cell)
                for para in cell.paragraphs:
                    para.paragraph_format.space_after = Pt(0)
                    para.alignment = WD_ALIGN_PARAGRAPH.CENTER if row_index == 0 else WD_ALIGN_PARAGRAPH.LEFT
                    for run in para.runs:
                        set_run_font(run, 14, row_index == 0)

    # Captions give tables and figures the formal labels required by the guide,
    # and make the automatically updatable lists in the front matter work.
    table_titles = [
        "ขอบเขตของโครงงาน",
        "รายละเอียดชุดข้อมูลที่ใช้ในการทดลอง",
        "เครื่องมือและสภาพแวดล้อมการพัฒนา",
        "ค่าตั้งต้นสำหรับการฝึกโมเดล",
        "ผลการเปรียบเทียบตัวชี้วัดของโมเดล",
        "ผลการประเมินรายคลาสบนชุดทดสอบ",
        "สรุปผลการประเมินโมเดลบนชุดทดสอบ",
        "ตัวอย่างคู่คลาสที่โมเดลสับสน",
        "โครงสร้างไฟล์ซอร์สโค้ด",
    ]
    for table, title in zip(doc.tables, table_titles):
        add_caption_before(table, "ตาราง", title)
    figure_titles = [
        "กราฟการฝึก Baseline CNN",
        "กราฟการฝึก MobileNetV2",
        "ผลการประเมินรายคลาสของ Baseline CNN",
        "Confusion Matrix ของ Baseline CNN",
        "Confusion Matrix ของ MobileNetV2",
    ]
    image_paras = [p for p in list(doc.paragraphs) if p._p.xpath(".//w:drawing")]
    for para, title in zip(image_paras, figure_titles):
        add_caption_after(para, "ภาพประกอบ", title)

    # Add a new body section, then relocate its section-break paragraph to the
    # point immediately before the report title.  The front matter therefore
    # has no number and the body starts a fresh, numbered sequence.
    doc.add_section(WD_SECTION.NEW_PAGE)
    break_para = doc.paragraphs[-1]
    first._p.addprevious(break_para._p)
    front_section, body_section = doc.sections[0], doc.sections[1]
    configure_section(front_section)
    configure_section(body_section)
    body_section.different_first_page_header_footer = True
    body_section.header.is_linked_to_previous = False
    body_section.first_page_header.is_linked_to_previous = False
    add_page_number(body_section.header)
    set_page_number_start(body_section, 1)

    # Front matter: cover, blank leaf, inner title page, preface, TOC, lists.
    title_th = "การจำแนกประเภทดอกไม้ด้วยโมเดล Deep Learning"
    title_en = "Flower Classification Using Deep Learning Models"
    course = "รายงานโครงงานรายบุคคล รายวิชา AI Model and Application Development\nสถานศึกษา: (ระบุสาขาวิชา/คณะ/มหาวิทยาลัย)"
    author = "ผู้จัดทำ: (ใส่ชื่อ-นามสกุล และรหัสนักศึกษา)"
    year = "ภาคการศึกษาที่ 2 ปีการศึกษา 2569"

    cover = centered(first, title_th, 18, True, before=150, after=8)
    centered(first, title_en, 16, True, after=105)
    centered(first, author, 16, False, after=115)
    centered(first, course, 16, False, after=4)
    centered(first, year, 16, False)

    blank = insert_before(first, "")
    page_break_before(blank)

    inner = centered(first, title_th, 18, True, before=150, after=8)
    page_break_before(inner)
    centered(first, title_en, 16, True, after=105)
    centered(first, author, 16, False, after=115)
    centered(first, course, 16, False, after=4)
    centered(first, year, 16, False)

    preface = centered(first, "คำนำ", 18, True, before=0, after=18)
    page_break_before(preface)
    body_para(first, "รายงานโครงงานฉบับนี้จัดทำขึ้นเป็นส่วนหนึ่งของรายวิชา AI Model and Application Development โดยนำเสนอการพัฒนาระบบจำแนกประเภทดอกไม้ด้วยเทคนิค Deep Learning ตั้งแต่การเตรียมข้อมูล การพัฒนาและเปรียบเทียบโมเดล การประเมินผล ไปจนถึงการพัฒนาแอปพลิเคชันสำหรับใช้งานจริง")
    body_para(first, "ผู้จัดทำขอขอบคุณอาจารย์ผู้สอนและผู้ที่เกี่ยวข้องสำหรับคำแนะนำในการดำเนินโครงงาน และหวังเป็นอย่างยิ่งว่ารายงานฉบับนี้จะเป็นประโยชน์ต่อผู้อ่านที่สนใจการประยุกต์ใช้ปัญญาประดิษฐ์ด้านการประมวลผลภาพ")
    sign = insert_before(first)
    sign.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    sign.paragraph_format.space_before = Pt(18)
    r = sign.add_run("ผู้จัดทำ\n10 ธันวาคม 2569")
    set_run_font(r)

    toc = centered(first, "สารบัญ", 18, True, after=12)
    page_break_before(toc)
    toc_note = insert_before(first)
    toc_note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = toc_note.add_run("หัวข้อ\tหน้า")
    set_run_font(r, 16, True)
    toc_field = insert_before(first)
    add_field(toc_field, ' TOC \\o "2-3" \\h \\z \\u ', "คลิกขวาแล้วเลือก Update Field เพื่อปรับเลขหน้า")

    lot = centered(first, "รายการตาราง", 18, True, after=12)
    page_break_before(lot)
    lot_field = insert_before(first)
    add_field(lot_field, ' TOC \\h \\z \\c "ตาราง" ', "คลิกขวาแล้วเลือก Update Field เพื่อปรับรายการตาราง")

    lof = centered(first, "รายการภาพประกอบ", 18, True, after=12)
    page_break_before(lof)
    lof_field = insert_before(first)
    add_field(lof_field, ' TOC \\h \\z \\c "ภาพประกอบ" ', "คลิกขวาแล้วเลือก Update Field เพื่อปรับรายการภาพประกอบ")

    # ``insert_paragraph_before(first)`` places the front matter after the
    # initially moved break.  Move that break once more so it sits between the
    # final front-matter paragraph and the report title.
    first._p.addprevious(break_para._p)

    # Make the academic text begin on a new page after front matter.
    first.paragraph_format.page_break_before = False

    # Ask Word to refresh dynamic fields when the user opens the document.
    settings = doc.settings.element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        update = OxmlElement("w:updateFields")
        settings.append(update)
    update.set(qn("w:val"), "true")

    doc.save(SOURCE)
    print("Formatted report document successfully.")
    print("Original backup retained successfully.")


if __name__ == "__main__":
    main()
