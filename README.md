# Pneumonia Chest X-ray Screening

**CS461 Final Project: AI for Business Solutions** · Track 1.3 Medical Image Anomaly Detector

ระบบคัดกรองภาพ X-ray ทรวงอกด้วย Deep Learning โดยจำแนกภาพเป็น `NORMAL` หรือ `PNEUMONIA` และแสดง Grad-CAM ว่าโมเดลใช้บริเวณใดของภาพในการตัดสินใจ มี Web App (FastAPI) ให้อัปโหลดภาพและดูผลได้ทันที

> ⚠️ ต้นแบบเพื่อการศึกษา ใช้คัดกรองเบื้องต้นเท่านั้น ไม่ใช้แทนการวินิจฉัยของแพทย์

## ปัญหาทางธุรกิจ

โรงพยาบาลหลายแห่ง โดยเฉพาะต่างจังหวัด มีรังสีแพทย์ไม่พอเมื่อเทียบกับจำนวนฟิล์ม X-ray ผู้ป่วยจึงต้องรอผลนาน ระบบนี้ทำหน้าที่ **triage** คือจัดให้ฟิล์มที่สงสัยปอดอักเสบได้รับการอ่านก่อน ผลที่คาดหวังคือ

- ผู้ป่วยที่มีความเสี่ยงได้รับการรักษาเร็วขึ้น
- ลดภาระงานของรังสีแพทย์ เพราะฟิล์มที่โมเดลมั่นใจว่าปกติสามารถอ่านตามคิวปกติได้
- ตั้ง threshold ให้ **Recall ≥ 95%** เพราะการพลาดผู้ป่วยมีต้นทุนสูงกว่าการเตือนผิด

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) จาก Kaggle (Kermany et al., 2018) เป็นภาพ X-ray เด็กอายุ 1–5 ปีจาก Guangzhou Women and Children's Medical Center

| Split | NORMAL | PNEUMONIA | รวม |
|---|---:|---:|---:|
| train (เดิม) | 1,341 | 3,875 | 5,216 |
| val (เดิม) | 8 | 8 | 16 |
| test | 234 | 390 | 624 |

โฟลเดอร์ `val` เดิมมีเพียง 16 ภาพ จึงแบ่ง **15% ของ train** มาใช้เป็น validation แทน ส่วน test ใช้วัดผลครั้งสุดท้ายเท่านั้น

## วิธีการ

1. **Preprocessing:** ปรับภาพเป็น 224×224 RGB และใช้ `preprocess_input` ของ ResNet50 คำนวณ class weight เพื่อแก้ปัญหาข้อมูลไม่สมดุล และทำ data augmentation (rotation, zoom, translation) โดยไม่ flip เพราะจะทำให้ตำแหน่งหัวใจกลับด้าน
2. **Baseline:** ResNet50 (ImageNet, ตรึงน้ำหนัก) ต่อด้วย GlobalAveragePooling และ Dense(1, sigmoid) ใช้ Adam lr=1e-3
3. **Model Tuning & Optimization:** 7 การทดลอง (A–G) ทุกการทดลองใช้ Early Stopping

| ID | การตั้งค่า |
|---|---|
| A | Baseline: Adam lr=1e-3 |
| B | SGD + Momentum 0.9, lr=1e-2 |
| C | Adam lr=1e-4 |
| D | Adam + Exponential LR Decay |
| E | D + Class Weight + Dropout 0.3 + L2 1e-4 + Augmentation |
| F | E + Fine-tune 30 ชั้นท้ายของ ResNet50 (lr=1e-5) |
| G | CNN 4 บล็อกที่ออกแบบและเทรนเองทั้งหมด |

4. **เลือกโมเดล** ด้วย validation AUC และ **เลือก threshold** จาก validation set ให้ Recall ≥ 0.95
5. **อธิบายผล** ด้วย Grad-CAM

## ผลลัพธ์

ผลจากการรันบน Colab (GPU T4) บน test set 624 ภาพ ตารางเต็มอยู่ที่ [`results/results_table.md`](results/results_table.md) และกราฟทั้งหมดอยู่ใน [`results/figures/`](results/figures/)

| ID | การตั้งค่า | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---:|---:|---:|---:|---:|
| A | Adam 1e-3 (baseline) | 0.787 | 0.747 | **0.997** | 0.854 | 0.941 |
| B | SGD + Momentum | 0.790 | 0.751 | 0.995 | 0.856 | 0.906 |
| C | Adam 1e-4 | 0.790 | 0.755 | 0.982 | 0.854 | 0.947 |
| D | Adam + LR decay | 0.795 | 0.757 | 0.990 | 0.858 | **0.948** |
| E | + Class weight, Dropout, L2, Augmentation | **0.841** | **0.813** | 0.969 | **0.884** | 0.946 |
| F | E + Fine-tune 30 ชั้นท้าย | 0.837 | 0.795 | 0.995 | **0.884** | 0.943 |
| G | CNN ที่เทรนจากศูนย์ | 0.625 | 0.625 | 1.000 | 0.769 | 0.505 |

- โมเดลที่ deploy คือ **A** (เลือกด้วย validation AUC) ที่ threshold 0.51: พลาดผู้ป่วยเพียง 1 จาก 390 ราย (Recall 99.7%, AUC 0.958 จาก scikit-learn) แต่ส่งภาพปกติเข้าคิวด่วน 132 จาก 234 ภาพ
- validation AUC ของทุก ResNet อยู่ที่ 0.99+ จนแยกไม่ออก ขณะที่บน test set โมเดล **E/F** ให้ accuracy และ precision ดีกว่าชัดเจน (รายละเอียดใน [docs/Final_Report.md](docs/Final_Report.md))

![Grad-CAM](results/figures/08_gradcam.png)
![Web App](results/figures/09_webapp_demo.jpg)

## โครงสร้าง repo

```
├── notebooks/CS461_Pneumonia_ResNet50.ipynb   # เตรียมข้อมูล, เทรน, tuning, ประเมินผล, Grad-CAM
├── app/
│   ├── main.py          # FastAPI: GET /, GET /api/health, POST /api/predict
│   ├── predictor.py     # โหลดโมเดล + ทำนาย + Grad-CAM
│   ├── imaging.py       # decode ภาพ / ซ้อน heatmap (ไม่ต้องใช้ TensorFlow)
│   └── static/index.html
├── models/              # ใส่ best_model.keras + model_config.json ที่นี่
├── tests/test_app.py    # ทดสอบ API ด้วยโมเดลจำลอง
├── results/             # ผลจาก Colab: ตารางผล, histories, model_config และกราฟ
├── scripts/fill_report.py
└── docs/                # รายงาน, สไลด์ (.pptx) และ template รายงาน (.docx)
```

## วิธีรัน

### 1. เทรนโมเดล (Google Colab)

1. อัปโหลด `dataset.zip` ไปที่ `MyDrive/CS461_DATASET/`
2. เปิด `notebooks/CS461_Pneumonia_ResNet50.ipynb` ใน Colab แล้วเปลี่ยน Runtime → **T4 GPU**
3. Runtime → Run all
4. ผลลัพธ์จะถูกบันทึกไว้ที่ `MyDrive/CS461_DATASET/outputs/` ได้แก่ `best_model.keras`, `model_config.json`, `results.csv`, `results_table.md` และ `figures/`

หลังจากดาวน์โหลดโฟลเดอร์ `outputs/` มาแล้ว ให้เติมตัวเลขในรายงานและ README อัตโนมัติด้วยคำสั่ง

```bash
python scripts/fill_report.py path/to/outputs
```

### 2. Web App

ต้องใช้ **Python 3.10–3.12** (TensorFlow ยังไม่รองรับ Python เวอร์ชันใหม่กว่านี้)

ไฟล์โมเดล (`best_model.keras` ขนาดประมาณ 95 MB) ใหญ่เกินกว่าจะเก็บใน git ให้ดาวน์โหลดจาก [Google Drive](https://drive.google.com/drive/folders/1_6RubN9wHtovWb8lWj6tCmRBoc9bUgKL?usp=sharing) แล้วนำไปวางใน `models/` คู่กับ `model_config.json`

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

จากนั้นเปิด http://127.0.0.1:8000 แล้วอัปโหลดภาพ X-ray (หน้าเอกสาร API อยู่ที่ http://127.0.0.1:8000/docs)

### 3. Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## ข้อจำกัด

- ข้อมูลเป็นภาพเด็กจากโรงพยาบาลเดียว จึงอาจใช้กับผู้ใหญ่หรือเครื่อง X-ray รุ่นอื่นได้ไม่ดี
- จำแนกได้แค่ 2 คลาส ยังแยกปอดอักเสบจากเชื้อแบคทีเรียกับไวรัสไม่ได้
- ต้องทดสอบกับข้อมูลจริงของโรงพยาบาล และให้แพทย์ประเมินร่วมก่อนนำไปใช้งานจริง
