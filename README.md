# Flower Classifier

โปรเจกต์ Deep Learning สำหรับจำแนกภาพดอกไม้ 10 ชนิดจากชุดข้อมูล Oxford Flowers 102
เปรียบเทียบโมเดล CNN ที่สร้างขึ้นเองกับ MobileNetV2 ที่นำโมเดลซึ่งฝึกบน ImageNet
มา fine-tune และมีเว็บแอป Streamlit สำหรับทดลองทำนายภาพ

## โปรเจกต์ทำงานอย่างไร

1. ดาวน์โหลดชุดข้อมูลและเตรียมภาพดอกไม้ 10 คลาส
2. ปรับขนาดและ normalize ภาพ พร้อมเพิ่มความหลากหลายให้ภาพชุดฝึก
3. ฝึกโมเดล Baseline CNN และ MobileNetV2
4. วัดผลบนชุดทดสอบที่แยกไว้ และสร้างรายงาน/กราฟ
5. เปิดเว็บแอปเพื่ออัปโหลดภาพและดูผลทำนาย

## ชุดข้อมูล

ใช้ Oxford Flowers 102 ซึ่งมีภาพดอกไม้ 102 ชนิด โปรเจกต์นี้เลือก 10 ชนิด ได้แก่
pink primrose, globe thistle, yellow iris, balloon flower, sweet william,
lenten rose, common dandelion, pink-yellow dahlia, tree poppy และ blackberry lily

ภาพที่เลือกมีทั้งหมด 646 ภาพ แบ่งแบบ stratified โดยใช้ seed `42`:

| ชุดข้อมูล | จำนวนภาพ | สัดส่วน |
|---|---:|---:|
| Train | 450 | 70% |
| Validation | 96 | 15% |
| Test | 100 | 15% |

ไฟล์ข้อมูลภาพไม่ได้เก็บไว้ใน GitHub เนื่องจากมีขนาดใหญ่ สคริปต์ดาวน์โหลดจะดึง
archive ภาพมาให้ ส่วน `imagelabels.mat` และ `cat_to_name.json` เป็นไฟล์ metadata
ที่ต้องมีใน `data/` ก่อนเตรียมชุดข้อมูล

## เริ่มต้นใช้งาน

### 1. เตรียม Python และติดตั้งไลบรารี

ใช้ Python ที่รองรับ PyTorch และ pip จากโฟลเดอร์ `project` สร้าง virtual
environment แล้วติดตั้ง dependencies:

```bash
python -m venv .venv
```

เปิดใช้งาน virtual environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

ติดตั้งแพ็กเกจ:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

หากต้องการใช้ GPU ให้ติดตั้ง PyTorch รุ่นที่รองรับ CUDA และอุปกรณ์ของเครื่อง
ตามคำแนะนำบนเว็บไซต์ PyTorch; หากไม่มี GPU โปรแกรมจะใช้ CPU

### 2. ดาวน์โหลดและเตรียมไฟล์ข้อมูล

ดาวน์โหลด archive ภาพ Oxford Flowers 102 ด้วยสคริปต์:

```bash
python src/download.py
```

สคริปต์ตรวจสอบ archive และบันทึกไว้ที่ `data/102flowers.tgz` โดยต้องมี `curl`
ใช้งานได้ด้วย สคริปต์นี้ดาวน์โหลดเฉพาะ archive ภาพ ไม่ได้ดาวน์โหลด metadata
ต่อไปนี้:

- `data/imagelabels.mat` — ป้ายกำกับของภาพจากหน้า
  [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)
- `data/cat_to_name.json` — mapping จากหมายเลขคลาสไปเป็นชื่อดอกไม้ภาษาอังกฤษ

ดาวน์โหลด `imagelabels.mat` จากหน้า Oxford แล้วบันทึกไว้ใน `data/`
สำหรับ `cat_to_name.json` ใช้ mapping ของ 10 คลาสที่โปรเจกต์เลือก โดยบันทึก
JSON นี้เป็น `data/cat_to_name.json`:

```json
{
  "1": "pink primrose",
  "10": "globe thistle",
  "15": "yellow iris",
  "19": "balloon flower",
  "30": "sweet william",
  "40": "lenten rose",
  "50": "common dandelion",
  "60": "pink-yellow dahlia",
  "70": "tree poppy",
  "102": "blackberry lily"
}
```

ไฟล์ `imagelabels.mat` และ `cat_to_name.json` ต้องอยู่ใน `data/` ก่อนทำขั้นตอน
ถัดไป โฟลเดอร์ `data/` และไฟล์ภายในไม่ได้รวมอยู่ใน repository

จากนั้นแตก archive คัดเลือก 10 คลาส และแบ่งข้อมูล:

```bash
python src/data_prep.py
```

สคริปต์สร้าง `data/prepared/{train,val,test}/` รวมถึง
`data/class_names.json` และ `data/dataset_meta.json` โดยภาพต้นฉบับจะยังคงอยู่

### 3. ฝึกโมเดล

ฝึก Baseline CNN:

```bash
python src/train.py --model baseline
```

ฝึก MobileNetV2:

```bash
python src/train.py --model mobilenet
```

ทั้งสองคำสั่งฝึก 40 epochs โดยค่าเริ่มต้น ใช้ batch size 32 และเลือก checkpoint
ที่มี validation accuracy ดีที่สุด MobileNetV2 จะดาวน์โหลด pretrained weights
จาก torchvision ในการใช้งานครั้งแรก สามารถปรับจำนวน epochs, batch size และ
learning rate ได้ เช่น:

```bash
python src/train.py --model baseline --epochs 20 --batch-size 16 --lr 0.001
```

ไฟล์โมเดลจะถูกบันทึกใน `models/` และประวัติการฝึก/กราฟใน `output/`

### 4. ประเมินผล

ประเมินแต่ละโมเดลบน test set:

```bash
python src/evaluate.py --model baseline
python src/evaluate.py --model mobilenet
```

ผลลัพธ์ประกอบด้วย accuracy, macro F1, classification report, confusion matrix
และ CSV ของภาพที่ทำนายผิด ตารางเปรียบเทียบจะอยู่ที่ `output/compare.csv`

ผลจากการทดลองที่บันทึกไว้ใน repository:

| โมเดล | Test accuracy | Best validation accuracy |
|---|---:|---:|
| Baseline CNN | 45.00% | 42.71% |
| MobileNetV2 | 84.00% | 73.96% |

ผลนี้มาจาก test set จำนวน 100 ภาพของการทดลองหนึ่งครั้ง ไม่ใช่การรับประกัน
ความแม่นยำกับภาพอื่น

### 5. เปิดเว็บแอป

เมื่อมี checkpoint ใน `models/` แล้ว เปิดแอปด้วย:

```bash
streamlit run app/app.py
```

เลือกโมเดล อัปโหลดภาพ JPG/PNG เพื่อดูคลาสที่ทำนายและ confidence พร้อมผล
Top 3 และสามารถเลือกภาพหลายภาพเพื่อเปรียบเทียบได้ แอปต้องมีไฟล์
`app/class_names.json` เพื่ออ่านชื่อคลาส และไฟล์โมเดลใน `models/`
จึงไม่จำเป็นต้องมีชุดข้อมูลใน `data/` เพื่อเปิดแอป

## แนวทางของโมเดล

### การเตรียมภาพ

- ปรับภาพเป็นขนาด `224 × 224`
- Normalize ด้วยค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของ ImageNet
- ใช้ random horizontal flip, rotation และ color jitter เฉพาะชุด Train
- ใช้การแบ่งแบบ stratified เพื่อคงสัดส่วนของแต่ละคลาสใน Train, Validation
  และ Test

### Baseline CNN

สร้าง CNN ขึ้นเอง มี convolution 4 blocks (32, 64, 128 และ 256 channels)
ตามด้วย Batch Normalization, ReLU และ Max Pooling ใช้ Global Average Pooling
และ fully connected layers พร้อม dropout ก่อนจำแนกเป็น 10 คลาส

### MobileNetV2

ใช้ MobileNetV2 ที่ pretrained บน ImageNet เปลี่ยน classifier ให้จำแนก 10 คลาส
และ fine-tune ทุกชั้นของโมเดลด้วยข้อมูลดอกไม้

## โครงสร้างโปรเจกต์

```text
project/
├── app/
│   ├── app.py                 # เว็บแอป Streamlit
│   └── class_names.json       # ชื่อคลาสตามลำดับของโมเดล
├── data/                      # ชุดข้อมูลและไฟล์ที่สร้างระหว่างเตรียมข้อมูล
├── models/                    # checkpoint ของโมเดล
├── output/                    # กราฟ รายงาน และผลเปรียบเทียบ
├── src/
│   ├── config.py              # paths, คลาส และค่าตั้งต้น
│   ├── download.py            # ดาวน์โหลด archive ภาพ
│   ├── data_prep.py           # แตกไฟล์ คัดคลาส และแบ่งชุดข้อมูล
│   ├── models.py              # Baseline CNN และ MobileNetV2
│   ├── train.py               # ฝึกโมเดล
│   └── evaluate.py            # ประเมินผล
├── requirements.txt
└── README.md
```

## ข้อจำกัด

- มีภาพสำหรับฝึกและทดสอบเพียง 10 คลาสจาก Oxford Flowers 102
- ภาพที่มีแสงน้อย มุมมองแปลก หรือดอกไม้มีขนาดเล็กในภาพ อาจทำให้ผลทำนายลดลง
- ผลลัพธ์ขึ้นอยู่กับภาพและการตั้งค่าการฝึก โมเดลไม่จำเป็นต้องทำนายได้ถูกต้อง
  ทุกครั้ง
