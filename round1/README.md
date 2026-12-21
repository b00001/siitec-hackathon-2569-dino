# รอบ 1 · คัดเลือก

ตรวจจับจุดเสียบนชิ้นงาน MVTec AD (ขวด เฮเซลนัท น็อต 11 แบบ) ด้วย OWLv2 + คำค้น + ตัวกรอง `my_filter` (Python / NumPy / OpenCV ไม่เทรนโมเดล)
ตัวที่ใช้ส่ง: **DINO-VI** ([round1/dino_vi/](dino_vi/)) · ชุดฝึก 0.123 → 0.874 · ภาพหมุน/กลับด้าน 0.843 · Colab GPU ≈ 0.857 · รายละเอียดทุกการทดลอง: [round1/ALL_DATA.md](ALL_DATA.md)
ตัวล่าสุด: **DINO-VII** ([round1/dino_vii/](dino_vii/)) · ทุกกรอบที่ส่งคืนเป็นกรอบของ OWLv2 ตามพิกัดเดิม · ชุดฝึก 0.875 · ภาพหมุน/กลับด้าน 0.855 · CV 0.777 (CPU float32) · Colab GPU ยังไม่ได้วัด

## เดินโค้ด DINO-VII ทีละบรรทัด

[![เดินโค้ด DINO-VI: บรรทัดที่กำลังทำงาน ตัวแปร และกรอบบนภาพ](../docs/media/walkthrough.gif)](https://b00001.github.io/siitec-hackathon-2569-dino/)

**[เปิดหน้าเดินโค้ด →](https://b00001.github.io/siitec-hackathon-2569-dino/)** · [แท็บการแปลงภาพทั้งหมด →](https://b00001.github.io/siitec-hackathon-2569-dino/#transforms)

ภาพเคลื่อนไหวด้านบนอัดจากหน้าเว็บตอนยังเดินโค้ด DINO-VI: `my_filter` ของ [DINO-VI](dino_vi/script.py) รันจริงกับภาพน็อตขางอ (train_0028)
แถบสีส้มคือบรรทัดที่กำลังทำงาน ขวามือคือกรอบบนภาพและตัวแปรหลังบรรทัดนั้นทำงานเสร็จ

ในหน้าเว็บ
- **เดินโค้ด:** ทั้ง 49 ฟังก์ชันใน `round1/dino_vii/script.py` เล่น/หยุด/ทีละขั้นได้ กับภาพตัวอย่าง 9 ภาพ พร้อมคำอธิบายรายบรรทัดภาษาไทย (DINO-VII เพิ่มภาพเฮเซลนัทรูเจาะ train_0089 และน็อตรอยขีดสองเส้น train_0144 ที่กฎใหม่ทำงาน)
- **การแปลงภาพทั้งหมด:** 44 แบบ (แปลงสี, ปรับขนาด, เบลอ, ตัดเกณฑ์, morphology, หมุน/คลี่, แผนที่ความไม่สมมาตร ฯลฯ) พร้อมภาพจริงก่อน/หลังและบอกว่าผลถูกใช้ต่อที่ไหน

[![แท็บการแปลงภาพทั้งหมด](../docs/media/transforms.png)](https://b00001.github.io/siitec-hackathon-2569-dino/#transforms)

<details>
<summary>เปิดในเครื่องตัวเอง (ไม่ใช้ GitHub Pages)</summary>

```bash
cd docs
python -m http.server 8000
# แล้วเปิด http://localhost:8000
```
ต้องเปิดผ่าน http server เพราะหน้าเว็บโหลด `trace.json` และ `transforms.json` · ไฟล์ต้นฉบับและสคริปต์สร้างข้อมูลอยู่ที่ [round1/v7/explain/](v7/explain/) (ชื่อโฟลเดอร์เดิม ตอนนี้สร้างจาก DINO-VII)
</details>

## ไฟล์หลัก
| | |
|---|---|
| [round1/dino_vii/](dino_vii/) | **DINO-VII**: DINO-VI ที่ทุกกรอบเป็นกรอบของ OWLv2 + เลือกกรอบที่คลุมกว่า, จุดมืดรูเจาะ, กรอบรอยขีดที่ครอบกรอบย่อย (ชุดฝึก 0.875 · ชุดหมุน 0.855 · CV 0.777 · กรอบนอก OWLv2 0 กรอบ, DINO-VI มี 85) |
| [round1/dino_vi_explain/](dino_vi_explain/) | DINO-VI ที่ภาพตรวจผิดบอกค่าที่ใช้ตัดสิน (ผลเท่า DINO-VI) + เซลล์ส่งออกค่าจาก Colab |
| [round1/dino_vi/](dino_vi/) | **DINO-VI**: DINO-V + กฎใหม่ 3 ข้อ สูงสุดทุกชุด (ชุดฝึก 0.874 · ชุดหมุน 0.843 · CV 0.772) + `.json` สำหรับ Colab |
| [round1/dino_v/](dino_v/) | **DINO-V**: โค้ดแบบ v7_clean · ทนภาพหมุนกว่า v5/v7 (ชุดฝึก 0.865 · ชุดหมุน 0.829 · CV 0.757) + `.json` สำหรับ Colab |
| [round1/v7_clean/](v7_clean/) | v7 ที่เคลียร์ technical debt (ผลเท่า v7 · ชุดฝึกสูงสุด 0.871) + ไฟล์ `.json` สำหรับกด "เปิด" ใน Colab |
| [round1/v5/](v5/) … [round1/v7/](v7/) | เวอร์ชันก่อนหน้า พร้อมบันทึกการทดลอง |
| [round1/ALL_DATA.md](ALL_DATA.md) | ตัวเลขทุกการทดลอง รวมทุกครั้งที่คะแนนตก |

## License
ดู [LICENSE](../LICENSE) · ภาพจาก MVTec AD © MVTec Software GmbH, CC BY-NC-SA 4.0
