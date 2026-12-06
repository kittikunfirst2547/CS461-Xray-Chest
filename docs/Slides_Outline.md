# โครงสไลด์นำเสนอ (ประมาณ 12 สไลด์ / 10–12 นาที)

ตัวเลข ⟨…⟩ ให้เติมจาก `outputs/results_table.md` และ `model_config.json` ส่วนรูปอยู่ใน `outputs/figures/`

| # | หัวข้อ | เนื้อหาบนสไลด์ | สิ่งที่พูด (speaker notes) |
|---|---|---|---|
| 1 | Title | ชื่อโปรเจกต์, Track 1.3, ชื่อสมาชิก | แนะนำทีมและบทบาท (ML Engineer / Data Scientist / MLOps) |
| 2 | ปัญหา | รังสีแพทย์ไม่พอ → ผู้ป่วยรอผลนาน, ปอดอักเสบเป็นสาเหตุการเสียชีวิตต้น ๆ ของเด็ก | ฟิล์มถูกอ่านตามลำดับเวลา ไม่ได้เรียงตามความเร่งด่วน |
| 3 | โซลูชัน & Business Value | AI triage: flag ฟิล์มเสี่ยงให้แพทย์อ่านก่อน + Grad-CAM | เน้นว่าช่วยแพทย์ ไม่ได้แทนแพทย์ และวัดผลด้วย Recall กับสัดส่วนฟิล์มที่ flag |
| 4 | Dataset | ตาราง train/val/test + ภาพตัวอย่าง (`01_samples.png`) | ชี้ปัญหา class imbalance และ val มีแค่ 16 ภาพ |
| 5 | Preprocessing | 224×224, preprocess_input, augmentation (ไม่ flip), แบ่ง val ใหม่ 15%, class weight | อธิบายว่าทำไมไม่ flip ภาพ X-ray |
| 6 | Architecture | แผนภาพ ResNet50 → GAP → Dropout → Dense(sigmoid) + Custom CNN | เหตุผลที่เลือก Transfer Learning |
| 7 | Baseline & Challenges | ผลรอบแรก: val_acc แกว่ง 0.69–0.94, recall 1.0 แต่ precision ต่ำ, CPU ช้า | ปัญหาที่เจอ → วิธีแก้ |
| 8 | Tuning: Optimizer & LR | กราฟ `03_val_comparison.png` (A, B, C, D) | SGD vs Adam, lr 1e-3 vs 1e-4, LR decay |
| 9 | Tuning: Regularization & Fine-tune | ตารางผล A–G (ย่อ) + `04_test_metrics.png` | E, F, G ให้ผลต่างกันอย่างไร และเลือก setup สุดท้ายเพราะอะไร |
| 10 | ก่อนและหลัง Tuning | `05_confusion_before_after.png` + ROC (`06_roc.png`) | Recall/AUC เพิ่มจาก ⟨…⟩ เป็น ⟨…⟩ |
| 11 | Business threshold & Grad-CAM | `07_confusion_business_threshold.png`, `08_gradcam.png` | ที่ threshold ⟨…⟩ พลาดผู้ป่วย ⟨…⟩ ราย, flag ⟨…⟩% ของฟิล์ม |
| 12 | Live Demo | เปิด Web App แล้วอัปโหลดภาพ NORMAL 1 ภาพ และ PNEUMONIA 1 ภาพ | เตรียมภาพจาก test set ไว้ล่วงหน้า และมีวิดีโอสำรองกรณีเน็ตหรือเครื่องมีปัญหา |
| 13 | ข้อจำกัด & Next steps | domain shift, ข้อมูลเด็กจากโรงพยาบาลเดียว, calibration, MLOps monitoring | ปิดด้วยสรุป 1 ประโยค |

## คำถามที่อาจารย์น่าจะถาม (เตรียมคำตอบไว้)

- ทำไมเลือก ResNet50 ไม่เลือกโมเดลอื่น? → ข้อมูลน้อย ใช้ residual connection และมี pre-trained weight ที่พิสูจน์แล้ว และได้เทียบกับ CNN ที่สร้างเองแล้ว (G)
- เทรนโมเดลเองตรงไหน? → ชั้นจำแนก, fine-tune 30 ชั้นท้าย และ CNN จากศูนย์ (G)
- ทำไมไม่ใช้ accuracy อย่างเดียว? → ข้อมูลไม่สมดุล และต้นทุนของ FN กับ FP ไม่เท่ากัน
- เลือก threshold อย่างไร? ทำไมไม่ใช้ test set เลือก? → เลือกจาก validation เพื่อไม่ให้ผล test ลำเอียง
- ถ้าเอาไปใช้ในโรงพยาบาลจริงต้องทำอะไรเพิ่ม? → ทดสอบกับข้อมูลภายนอก, ให้แพทย์ประเมิน, ทำ monitoring และขออนุมัติตามกฎหมาย/ข้อกำหนดด้านเครื่องมือแพทย์
