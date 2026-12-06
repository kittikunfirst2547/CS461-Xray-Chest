# models/

วางไฟล์ 2 ไฟล์ที่ notebook สร้างไว้ใน `MyDrive/CS461_DATASET/outputs/` ลงในโฟลเดอร์นี้

- `best_model.keras` (โมเดลที่ดีที่สุด มีขนาดประมาณ 95 MB จึงไม่ได้เก็บไว้ใน git)
- `model_config.json` (threshold, ขนาดภาพ, วิธี preprocessing)

ถ้าไม่มี `model_config.json` แอปจะใช้ค่าเริ่มต้น คือ ResNet50 preprocessing และ threshold 0.5
