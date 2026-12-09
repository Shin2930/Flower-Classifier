"""Repair Unicode placeholders added after the report was formatted."""
from pathlib import Path

from docx import Document
from docx.shared import Pt


root = Path(__file__).resolve().parents[2]
report = next(p for p in root.glob("*PBL2.docx") if ".backup" not in p.name)
doc = Document(report)
course_line = (
    "รายงานโครงงานรายบุคคล รายวิชา AI Model and Application Development\n"
    "สถานศึกษา: (ระบุสาขาวิชา/คณะ/มหาวิทยาลัย)"
)
for paragraph in doc.paragraphs:
    if paragraph.text.startswith("รายงานโครงงานรายบุคคล รายวิชา AI Model"):
        paragraph.clear()
        run = paragraph.add_run(course_line)
        run.font.name = "TH Sarabun New"
        run.font.size = Pt(16)

# Word's automatic Table-of-Figures field correctly finds Thai captions but
# occasionally caches every SEQ result as 1.  Keep the required lists stable
# with the verified page numbers from this report.
table_entries = [
    "ตาราง 1  ขอบเขตของโครงงาน\t2",
    "ตาราง 2  รายละเอียดชุดข้อมูลที่ใช้ในการทดลอง\t2",
    "ตาราง 3  เครื่องมือและสภาพแวดล้อมการพัฒนา\t3",
    "ตาราง 4  ค่าตั้งต้นสำหรับการฝึกโมเดล\t6",
    "ตาราง 5  ผลการเปรียบเทียบตัวชี้วัดของโมเดล\t8",
    "ตาราง 6  ผลการประเมินรายคลาสบนชุดทดสอบ\t9",
    "ตาราง 7  สรุปผลการประเมินโมเดลบนชุดทดสอบ\t10",
    "ตาราง 8  ตัวอย่างคู่คลาสที่โมเดลสับสน\t12",
    "ตาราง 9  โครงสร้างไฟล์ซอร์สโค้ด\t17",
]
figure_entries = [
    "ภาพประกอบ 1  กราฟการฝึก Baseline CNN\t7",
    "ภาพประกอบ 2  กราฟการฝึก MobileNetV2\t8",
    "ภาพประกอบ 3  ผลการประเมินรายคลาสของ Baseline CNN\t9",
    "ภาพประกอบ 4  Confusion Matrix ของ Baseline CNN\t11",
    "ภาพประกอบ 5  Confusion Matrix ของ MobileNetV2\t12",
]
entries = iter(table_entries + figure_entries)
for paragraph in doc.paragraphs:
    if paragraph.style.name == "table of figures":
        paragraph.clear()
        run = paragraph.add_run(next(entries))
        run.font.name = "TH Sarabun New"
        run.font.size = Pt(16)
doc.save(report)
print("Repaired report labels.")
