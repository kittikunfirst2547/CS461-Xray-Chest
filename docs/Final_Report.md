# Pneumonia Chest X-ray Screening with Deep Learning

**CS461 Final Project: AI for Business Solutions** · Track 1.3 Medical Image Anomaly Detector
**สมาชิก:** ⟨ชื่อ–รหัส⟩ · **GitHub:** https://github.com/kittikunfirst2547/CS461-Xray-Chest · **Demo:** ⟨ลิงก์วิดีโอ/แอป⟩

> **วิธีใช้ไฟล์นี้:** ช่อง ⟨…⟩ คือค่าที่ต้องเติมจากผลรัน notebook (`outputs/results_table.md`, `model_config.json`, `figures/`) ประโยคใน *[ตัวเอียงในวงเล็บเหลี่ยม]* เป็นแนวทางการเขียน ให้แก้ตามผลจริงแล้วลบออกก่อนส่ง เมื่อใส่รูปขนาดกลางประมาณ 4–5 รูป รายงานจะยาวประมาณ 4–5 หน้า A4

---

## 1. ปัญหาและมูลค่าทางธุรกิจ

ปอดอักเสบเป็นสาเหตุการเสียชีวิตอันดับต้นของเด็กอายุต่ำกว่า 5 ปี การวินิจฉัยจากภาพ X-ray ต้องใช้รังสีแพทย์ ซึ่งหลายโรงพยาบาลมีไม่พอ ฟิล์มจึงถูกอ่านตามลำดับเวลาที่ส่ง ไม่ได้เรียงตามความเร่งด่วน ผู้ป่วยที่อาการหนักจึงอาจต้องรอนานเกินจำเป็น

**โซลูชัน:** โมเดล CNN คัดกรองฟิล์มทันทีที่ถ่ายเสร็จ ฟิล์มที่สงสัยปอดอักเสบจะถูกดันขึ้นไปต้นคิวให้แพทย์อ่านก่อน พร้อมแสดง Grad-CAM ชี้บริเวณที่ผิดปกติ ระบบนี้**ไม่ได้ตัดสินแทนแพทย์**

**มูลค่าทางธุรกิจ**
- **ลดเวลารอผลของผู้ป่วยกลุ่มเสี่ยง** ส่งผลให้ได้รับการรักษาเร็วขึ้นและลดภาวะแทรกซ้อนกับค่าใช้จ่ายจากการนอนโรงพยาบาลนาน
- **ใช้เวลาแพทย์อย่างคุ้มค่า** เพราะฟิล์มที่โมเดลมั่นใจว่าปกติสามารถอ่านตามคิวปกติได้
- **วัดผลทางธุรกิจ** ด้วย (1) Recall ของคลาส PNEUMONIA ซึ่งหมายถึงสัดส่วนผู้ป่วยที่ไม่ถูกพลาด และ (2) สัดส่วนฟิล์มที่ถูก flag ซึ่งแทนภาระงานที่ส่งให้แพทย์อ่านด่วน

## 2. ข้อมูลและการเตรียมข้อมูล

ชุดข้อมูล Chest X-Ray Images (Pneumonia) จาก Kaggle มีภาพ X-ray เด็ก 5,856 ภาพ แบ่งเป็น 2 คลาส

| Split | NORMAL | PNEUMONIA | หมายเหตุ |
|---|---:|---:|---|
| train | 1,341 | 3,875 | แบ่ง 85% ไว้ฝึก และ 15% ไว้เป็น validation |
| val (เดิม) | 8 | 8 | ไม่ใช้ เพราะมีน้อยเกินไป |
| test | 234 | 390 | ใช้วัดผลครั้งสุดท้ายเท่านั้น |

**ขั้นตอนการเตรียมข้อมูล**
1. ปรับภาพเป็น 224×224 พิกเซล 3 ช่องสี เพื่อให้ตรงกับ input ของ ResNet50
2. ใช้ `preprocess_input` ของ ResNet50 ซึ่งสลับ RGB เป็น BGR และลบค่าเฉลี่ยของแต่ละช่องสี ให้ข้อมูลอยู่ในรูปแบบเดียวกับตอน pre-train บน ImageNet
3. **Data augmentation** (เฉพาะตอนฝึก): หมุน ±5%, ซูม ±10%, เลื่อน ±5% ไม่ใช้การ flip แนวนอน เพราะจะทำให้หัวใจไปอยู่ผิดด้าน
4. **Class imbalance:** PNEUMONIA มีมากกว่า NORMAL ประมาณ 2.9 เท่า จึงใช้ class weight (NORMAL ≈ ⟨…⟩, PNEUMONIA ≈ ⟨…⟩) ให้ loss ของคลาสที่น้อยกว่ามีน้ำหนักมากขึ้น

## 3. สถาปัตยกรรมโมเดล

- **Transfer Learning:** ใช้ ResNet50 ที่ pre-train บน ImageNet เป็น feature extractor (23.6M พารามิเตอร์) แล้วต่อด้วย GlobalAveragePooling2D, Dropout และ Dense(1, sigmoid) เหตุผลที่เลือกคือข้อมูลฝึกมีเพียงประมาณ 4,400 ภาพ ซึ่งน้อยเกินไปสำหรับการเทรน CNN ลึกจากศูนย์ ขณะที่ feature ระดับต่ำ เช่น ขอบและพื้นผิว ที่ได้จาก ImageNet ยังใช้กับภาพ X-ray ได้
- **Fine-tuning:** ปลดล็อก 30 ชั้นท้ายของ ResNet50 ให้เรียนรู้ลักษณะเฉพาะของภาพ X-ray โดยยังตรึงชั้น BatchNorm ไว้
- **Custom CNN (เทรนเองทั้งหมด):** มี 4 บล็อก Conv–BN–ReLU–MaxPool (32→256 filters) ใช้เทียบว่า Transfer Learning คุ้มค่ากว่าการเทรนจากศูนย์หรือไม่
- **Loss:** Binary Crossentropy · **Metrics:** Accuracy, Precision, Recall, F1, AUC

## 4. Model Tuning & Optimization

### 4.1 Baseline และปัญหาที่พบ

Baseline รอบแรก (ResNet50 ตรึงน้ำหนัก, Adam lr=1e-3, 5 epoch, รันบน CPU) ได้ train accuracy 0.979 แต่ val_accuracy แกว่งระหว่าง 0.69, 0.88, 0.75, 0.75 และ 0.94 และ val_recall = 1.00 ทุก epoch โดย val_precision อยู่ที่ 0.62–0.89 ปัญหาที่พบมี 3 ข้อ

1. **Validation set มีเพียง 16 ภาพ** ทายผิดแค่ 1 ภาพ accuracy ก็เปลี่ยนไป 6.25% จึงใช้เลือกโมเดลหรือทำ Early Stopping ไม่ได้ → แก้โดยแบ่ง 15% ของ train มาเป็น validation
2. **โมเดลเอียงไปทาย PNEUMONIA** (recall สูง แต่ precision ต่ำ) เพราะข้อมูลไม่สมดุล → แก้ด้วย class weight และการเลือก threshold
3. **ฝึกช้า** (ประมาณ 11 นาทีต่อ epoch บน CPU) → ย้ายไปใช้ GPU T4 เหลือ ⟨…⟩ วินาทีต่อ epoch

### 4.2 การออกแบบการทดลอง

ทุกการทดลองใช้ seed เดียวกัน, batch size 32, สูงสุด 15 epoch และ **Early Stopping** (ติดตาม `val_loss`, patience 3, คืนน้ำหนักที่ดีที่สุด) โดยเปลี่ยนทีละปัจจัยเพื่อให้เห็นผลของแต่ละอย่าง

| ID | Optimizer / LR | Regularization | คำถามที่ต้องการตอบ |
|---|---|---|---|
| A | Adam 1e-3 (คงที่) | – | Baseline |
| B | SGD + Momentum 0.9, 1e-2 | – | SGD vs Adam |
| C | Adam 1e-4 | – | ผลของ learning rate |
| D | Adam 1e-3 + Exponential Decay (×0.8 ต่อ epoch) | – | LR schedule vs LR คงที่ |
| E | เหมือน D | Class weight, Dropout 0.3, L2 1e-4, Augmentation | ผลของ regularization |
| F | Adam 1e-5, fine-tune 30 ชั้นท้าย | เหมือน E | ผลของ fine-tuning |
| G | Adam 1e-3, CNN ที่สร้างเอง | Class weight, Dropout, BN, Augmentation | Transfer vs from scratch |

### 4.3 ผลการทดลอง (test set, threshold 0.5)

| ID | Epochs | val AUC | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| B | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| C | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| D | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| E | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| F | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| G | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

*รูปที่ 1: Validation loss และ AUC ของทุกการทดลอง (`figures/03_val_comparison.png`)*
*รูปที่ 2: Train vs validation curves (`figures/02_train_val_curves.png`)*

### 4.4 วิเคราะห์ผล

- **Optimizer (A vs B):** *[เทียบความเร็วในการลู่เข้าและค่า val_loss สุดท้าย โดยปกติ Adam จะลู่เข้าเร็วกว่าในช่วงแรก เพราะปรับ learning rate ของแต่ละพารามิเตอร์เอง ส่วน SGD+Momentum อาจได้ผลใกล้เคียงหรือ generalize ดีกว่าแต่ต้องใช้ epoch มากกว่า เขียนตามที่เห็นในกราฟ]*
- **Learning rate (A vs C):** *[lr=1e-4 มักทำให้ curve เรียบขึ้นแต่ลู่เข้าช้ากว่า ดูว่า Early Stopping หยุดที่ epoch ไหนและได้ AUC ต่างกันเท่าไร]*
- **LR schedule (A vs D):** *[การลด LR ทีละ epoch ช่วยลดการแกว่งของ val_loss ช่วงท้ายหรือไม่]*
- **Regularization (D vs E):** *[ช่องว่างระหว่าง train กับ val loss แคบลงหรือไม่ Precision ของคลาส NORMAL ดีขึ้นจาก class weight หรือไม่]*
- **Fine-tuning (E vs F):** *[AUC เพิ่มขึ้นเท่าไร แลกกับเวลาฝึกที่เพิ่มขึ้นเท่าไร]*
- **Transfer vs scratch (best ResNet vs G):** *[CNN ที่สร้างเองมีพารามิเตอร์น้อยกว่ามากและเร็วกว่า แต่ AUC ต่ำกว่า/ใกล้เคียง สะท้อนว่า pre-trained features ช่วยเมื่อข้อมูลมีจำกัด]*

### 4.5 Setup สุดท้าย

เลือก **⟨ID: ชื่อการทดลอง⟩** ด้วย validation AUC สูงสุด (⟨…⟩) เกณฑ์การเลือกใช้ validation เท่านั้น เพื่อไม่ให้ผล test ลำเอียง

**ผลก่อนและหลัง Tuning บน test set**

| | Baseline A (th 0.5) | Final (th ⟨…⟩) | เปลี่ยนแปลง |
|---|---:|---:|---:|
| Accuracy | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| Precision | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| Recall | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| F1 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| AUC | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

*รูปที่ 3: Confusion matrix ก่อนและหลัง tuning (`figures/05_confusion_before_after.png`)*

## 5. ผลลัพธ์ในมุมธุรกิจ

**การเลือก threshold:** ค่า 0.5 ไม่ได้เหมาะกับงานคัดกรองเสมอไป จึงเลือก threshold จาก validation set ให้ Recall ≥ 0.95 และได้ F1 สูงสุดภายใต้เงื่อนไขนั้น ได้ค่า **⟨…⟩**

บน test set 624 ภาพ ที่ threshold นี้
- **พลาดผู้ป่วย (FN) ⟨…⟩ จาก 390 ราย** คิดเป็น Recall ⟨…⟩%
- **เตือนผิด (FP) ⟨…⟩ จาก 234 ราย** หมายถึงฟิล์มปกติที่ถูกส่งให้แพทย์อ่านด่วนโดยไม่จำเป็น
- ฟิล์มที่ถูก flag คิดเป็น ⟨(TP+FP)/624⟩% ของทั้งหมด *[อธิบายว่าในโรงพยาบาลที่มีผู้ป่วยปอดอักเสบน้อยกว่าในชุดข้อมูลนี้ สัดส่วนนี้จะต่ำลง และแพทย์จะประหยัดเวลาได้มากขึ้น]*

**Grad-CAM** (รูปที่ 4, `figures/08_gradcam.png`): *[บรรยายว่า heatmap อยู่ที่เนื้อปอดหรือไม่ ถ้ามีภาพที่โมเดลมองไปที่ขอบภาพหรือตัวอักษร ให้กล่าวถึงในส่วนข้อจำกัด]*

## 6. Deployment (Proof of Concept)

Web App สร้างด้วย **FastAPI** ผู้ใช้ลากภาพ X-ray มาวาง แล้วระบบจะแสดงผล NORMAL/PNEUMONIA, ความน่าจะเป็นเทียบกับ threshold และภาพ Grad-CAM คู่กับภาพต้นฉบับ
- `POST /api/predict` รับไฟล์ JPG/PNG (≤10 MB) แล้วคืน JSON (label, probability, threshold, heatmap)
- โมเดลและ threshold โหลดจาก `best_model.keras` และ `model_config.json` ที่ notebook สร้าง ทำให้เปลี่ยนโมเดลได้โดยไม่ต้องแก้โค้ด
- มี automated tests 10 ข้อ ใช้โมเดลจำลองตรวจ API และการจัดการไฟล์ผิดประเภท

*รูปที่ 5: หน้าจอ Web App (ภาพหน้าจอ)*

## 7. ข้อจำกัดและแนวทางพัฒนาต่อ

- ข้อมูลเป็นภาพเด็กจากโรงพยาบาลเดียว ต้องทดสอบกับข้อมูลจากโรงพยาบาลอื่นและเครื่อง X-ray รุ่นอื่นก่อนใช้งานจริง (domain shift)
- Test set มีสัดส่วน PNEUMONIA 62.5% ซึ่งสูงกว่าสถานการณ์จริง ค่า Precision ในการใช้งานจริงจึงจะต่ำกว่านี้
- แนวทางต่อไป: แยกปอดอักเสบจากแบคทีเรียกับไวรัส, ทำ calibration ของความน่าจะเป็น, เพิ่มระบบ monitoring เมื่อข้อมูลเปลี่ยนไป (MLOps) และให้รังสีแพทย์ประเมิน Grad-CAM

## 8. สรุป

*[2–3 ประโยค: ปัญหา → โมเดลสุดท้าย → ผลที่ได้ (Recall/AUC) → คุณค่าทางธุรกิจ]*

**อ้างอิง:** Kermany, D. et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell, 172(5). · He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR. · Selvaraju, R. et al. (2017). *Grad-CAM.* ICCV.
